"""Tensor parallel kiểu Megatron cho Qwen2, MÔ PHỎNG bằng N tiến trình CPU (fp32).

Cách chia (mỗi rank giữ 1/N trọng số):
- Attention: q/k/v_proj **chia cột** theo head (rank r giữ head [r·h/N, (r+1)·h/N) của Q và
  tương ứng của KV — GQA giữ nguyên nhóm vì nh/N và nkv/N cùng chia hết). Attention của mỗi head
  hoàn toàn cục bộ. o_proj **chia hàng** (theo chiều vào) → mỗi rank ra tổng riêng phần
  [T, hidden] → **all-reduce #1**. Bias của o_proj (Qwen2 không có) sẽ phải cộng một lần.
- MLP: gate/up **chia cột** (chiều intermediate), SiLU(g)·u cục bộ (phép theo phần tử), down
  **chia hàng** → **all-reduce #2**.
- lm_head chia theo vocab → logits cục bộ → **all-gather**.
- Embedding, RMSNorm: nhân bản (rẻ, không cần giao tiếp).
⇒ 2 all-reduce/layer, mỗi cái T·hidden phần tử — đúng như Megatron-LM (Shoeybi et al. 2019, §3).

Kiểm: `run_tp(world=2)` ra logits khớp `run_tp(world=1)` và khớp `engine.model.Qwen2.forward`.
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from dist import comm as C
from engine.model import rms_norm, rope


def shard_weights(w: dict[str, torch.Tensor], cfg, rank: int, world: int
                  ) -> dict[str, torch.Tensor]:
    nh, nkv, hd, inter = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.intermediate_size
    if nh % world or nkv % world or inter % world or cfg.vocab_size % world:
        raise ValueError(f"không chia đều cho world={world}: heads {nh}/{nkv}, inter {inter}")
    qh, kh, ih, vh = nh // world, nkv // world, inter // world, cfg.vocab_size // world
    q_rows = slice(rank * qh * hd, (rank + 1) * qh * hd)
    kv_rows = slice(rank * kh * hd, (rank + 1) * kh * hd)
    i_rows = slice(rank * ih, (rank + 1) * ih)
    out = {"embed_tokens.weight": w["embed_tokens.weight"], "norm.weight": w["norm.weight"],
           "lm_head.weight": w["lm_head.weight"][rank * vh:(rank + 1) * vh].contiguous()}
    for i in range(cfg.num_layers):
        p = f"layers.{i}."
        for n in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            out[p + n] = w[p + n]
        a = p + "self_attn."
        out[a + "q_proj.weight"] = w[a + "q_proj.weight"][q_rows].contiguous()
        out[a + "q_proj.bias"] = w[a + "q_proj.bias"][q_rows].contiguous()
        for n in ("k", "v"):
            out[a + f"{n}_proj.weight"] = w[a + f"{n}_proj.weight"][kv_rows].contiguous()
            out[a + f"{n}_proj.bias"] = w[a + f"{n}_proj.bias"][kv_rows].contiguous()
        out[a + "o_proj.weight"] = w[a + "o_proj.weight"][:, q_rows].contiguous()  # chia hàng
        m = p + "mlp."
        out[m + "gate_proj.weight"] = w[m + "gate_proj.weight"][i_rows].contiguous()
        out[m + "up_proj.weight"] = w[m + "up_proj.weight"][i_rows].contiguous()
        out[m + "down_proj.weight"] = w[m + "down_proj.weight"][:, i_rows].contiguous()
    return out


def forward_shard(w: dict[str, torch.Tensor], cfg, ids: list[int], world: int, all_reduce,
                  all_gather) -> torch.Tensor:
    """Forward cả chuỗi (causal), trả logits fp32 [T, vocab] của mọi vị trí."""
    hd = cfg.head_dim
    qh, kh = cfg.num_heads // world, cfg.num_kv_heads // world
    T = len(ids)
    x = w["embed_tokens.weight"][torch.tensor(ids)]
    pos = torch.arange(T, dtype=torch.float32)
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    fr = pos[:, None] * inv
    emb = torch.cat((fr, fr), -1)
    cos, sin = emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)

    def ar(t: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(all_reduce(t.numpy()))

    for i in range(cfg.num_layers):
        p = f"layers.{i}."
        a = p + "self_attn."
        h = rms_norm(x, w[p + "input_layernorm.weight"], cfg.rms_norm_eps)
        q = F.linear(h, w[a + "q_proj.weight"], w[a + "q_proj.bias"]).view(T, qh, hd)
        k = F.linear(h, w[a + "k_proj.weight"], w[a + "k_proj.bias"]).view(T, kh, hd)
        v = F.linear(h, w[a + "v_proj.weight"], w[a + "v_proj.bias"]).view(T, kh, hd)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        rep = qh // kh
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1),
                                           v.transpose(0, 1), is_causal=True)
        o = o.transpose(0, 1).reshape(T, qh * hd)
        x = x + ar(F.linear(o, w[a + "o_proj.weight"]))           # all-reduce #1
        m = p + "mlp."
        h = rms_norm(x, w[p + "post_attention_layernorm.weight"], cfg.rms_norm_eps)
        g = F.linear(h, w[m + "gate_proj.weight"])
        u = F.linear(h, w[m + "up_proj.weight"])
        x = x + ar(F.linear(F.silu(g) * u, w[m + "down_proj.weight"]))  # all-reduce #2
    x = rms_norm(x, w["norm.weight"], cfg.rms_norm_eps)
    local = F.linear(x, w["lm_head.weight"]).float()
    return torch.from_numpy(all_gather(local.numpy(), -1))


def _worker(path: str, rank: int, world: int, spec, barrier, ids, algo, q) -> None:
    torch.set_num_threads(max(1, torch.get_num_threads() // world))
    from engine.model import Qwen2

    m = Qwen2.load(Path(path), "cpu", torch.float32)
    w = shard_weights(m.w, m.cfg, rank, world)
    del m
    cm = C.Comm(spec, rank, barrier)
    try:
        out = forward_shard(w, Qwen2_cfg(path), ids, world,
                            lambda a: cm.all_reduce(a, algo), cm.all_gather)
        q.put((rank, out.numpy(), cm.steps))
    finally:
        cm.close()


def Qwen2_cfg(path: str):
    from engine.config import ModelConfig
    return ModelConfig.from_dir(Path(path))


def run_tp(path: str | Path, ids: list[int], world: int, algo: str = "ring"
           ) -> tuple[np.ndarray, list[int]]:
    """Chạy `world` tiến trình; trả logits [T, vocab] của rank 0 và số bước đồng bộ mỗi rank.
    Kiểm thêm: mọi rank ra logits giống hệt nhau (sau all-reduce mọi rank có cùng x)."""
    cfg = Qwen2_cfg(str(path))
    n_max = max(len(ids) * cfg.hidden_size, len(ids) * cfg.vocab_size // world)
    ctx = mp.get_context("spawn")
    shm, spec = C.create(world, n_max)
    try:
        barrier, q = ctx.Barrier(world), ctx.Queue()
        ps = [ctx.Process(target=_worker, args=(str(path), r, world, spec, barrier, ids, algo, q))
              for r in range(world)]
        for p in ps:
            p.start()
        res = dict()
        steps = {}
        for _ in range(world):
            r, out, st = q.get(timeout=600)
            res[r], steps[r] = out, st
        for p in ps:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"tiến trình lỗi, exitcode {p.exitcode}")
    finally:
        shm.close()
        shm.unlink()
    for r in range(1, world):
        if not np.array_equal(res[r], res[0]):
            raise AssertionError(f"rank {r} ra logits khác rank 0")
    return res[0], [steps[r] for r in range(world)]
