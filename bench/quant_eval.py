"""Chất lượng / tốc độ / VRAM của model lượng tử (khối 14).

uv run python -m bench.quant_eval --model Qwen/Qwen2.5-0.5B-Instruct --variants fp16,int8,int4
    → results/quant-<model>.json (gộp vào results/quant.json bằng --merge)

Perplexity: wikitext-2-raw-v1 split test, nối bằng "\\n\\n", token hoá một lần, cắt khúc
CTX = 1024 token KHÔNG chồng nhau, lấy N_CHUNKS khúc đầu — mọi biến thể cùng đúng các khúc này
(bẫy weeks/Q3.md: so perplexity với độ dài ngữ cảnh khác nhau là vô nghĩa).
ppl = exp(trung bình NLL của token 2..CTX trong mỗi khúc).
Ngoài ppl: KL(fp16 ‖ biến thể) trung bình theo token và tỷ lệ top-1 trùng với fp16 (khi bản fp16
chạy được trên GPU), tính trên cùng các khúc.
Tốc độ: thời gian một bước decode B=1 (ctx 200, CUDA Graph) qua LLMEngine; VRAM: byte trọng số
và đỉnh cấp phát.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench.env import env_info, gpu_snapshot
from engine.config import model_dir
from engine.kv_cache import KVCache
from engine.model import AttnMeta, Qwen2

CTX = 1024
N_CHUNKS = 40


def wikitext_ids(tok, split: str = "test") -> list[int]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return tok.encode("\n\n".join(ds["text"]))


def load_variant(path: Path, v: str, awq: dict | None = None) -> Qwen2:
    if v == "fp16":
        m = Qwen2.load(path, "cuda", torch.float16)
    else:
        bits = 8 if v.startswith("int8") else 4
        m = Qwen2.load_quantized(path, bits, awq_scales=awq if "awq" in v else None,
                                 quant_lm_head="fp16head" not in v,
                                 head_bits=8 if "head8" in v else None)
    m.use_custom_kernels()
    return m


TOPK = 32  # chuẩn KL lưu top-32 của bản tham chiếu (lưu cả phân phối: 12 GB cho 40 khúc)


@torch.inference_mode()
def chunk_logprobs(model: Qwen2, chunk: torch.Tensor, kv: KVCache):
    """Sinh log_softmax [≤256, vocab] fp32 từng khúc 256 hàng cho token dự đoán 1..CTX-1 (không
    ghép cả khúc: 1023 × 151936 fp32 = 594 MiB — OOM với 3B)."""
    n = chunk.numel()
    meta = AttnMeta.build_paged([(n, n, list(range(n // kv.block_size)))], kv.block_size,
                                chunk.device)
    h = model.forward(chunk, torch.arange(n, device=chunk.device), meta, kv.k, kv.v,
                      return_hidden=True)[:-1]
    for i in range(0, h.shape[0], 256):
        yield i, F.log_softmax(model.logits(h[i:i + 256]), -1)


def coarse_kl(ref_v: torch.Tensor, ref_i: torch.Tensor, lp: torch.Tensor) -> torch.Tensor:
    """KL(ref ‖ q) trên phân hoạch {top-32 của ref, phần còn lại} — CẬN DƯỚI của KL đầy đủ
    (gộp sự kiện không làm tăng KL), chính xác khi ref tập trung vào top-32."""
    pr = ref_v.exp()
    lq = lp.gather(1, ref_i)
    kl = (pr * (ref_v - lq)).sum(1)
    rest_p = (1 - pr.sum(1)).clamp_min(1e-12)
    rest_q = (1 - lq.exp().sum(1)).clamp_min(1e-12)
    return kl + rest_p * (rest_p.log() - rest_q.log())


def evaluate(model: Qwen2, chunks: list[torch.Tensor], ref_dir: Path | None, save_ref: bool):
    kv = KVCache(model.cfg, CTX // 16, 16, model.device, torch.float16)
    nll, n, kl, agree = 0.0, 0, 0.0, 0
    for ci, c in enumerate(chunks):
        tgt_all = c[1:]
        for i, lp in chunk_logprobs(model, c, kv):
            tgt = tgt_all[i:i + lp.shape[0]]
            nll -= lp.gather(1, tgt[:, None]).sum().item()
            n += tgt.numel()
            if ref_dir is None:
                continue
            f = ref_dir / f"{ci}-{i}.pt"
            if save_ref:
                v, idx = lp.topk(TOPK, dim=-1)
                torch.save({"v": v.cpu(), "i": idx.int().cpu()}, f)
            else:
                r = torch.load(f, weights_only=True)
                rv, ri = r["v"].cuda(), r["i"].cuda().long()
                kl += coarse_kl(rv, ri, lp).sum().item()
                agree += (ri[:, 0] == lp.argmax(-1)).sum().item()
    out = {"ppl": round(math.exp(nll / n), 4), "tokens": n}
    if ref_dir is not None and not save_ref:
        out["kl_vs_ref_top32"] = round(kl / n, 5)
        out["top1_agree_ref"] = round(agree / n, 4)
    return out


def decode_ms(model: Qwen2, name: str) -> dict:
    from bench.step_time import decode_case
    from engine.engine import EngineConfig, LLMEngine
    from engine.sampling import SamplingParams

    eng = LLMEngine(EngineConfig(model=name, max_batch=8, num_blocks=512), model=model)
    t = time.perf_counter()
    while time.perf_counter() - t < 1.5:
        eng.generate([eng.tokenizer.encode("warm up")], SamplingParams(max_tokens=16))
    r = {f"B{b}": decode_case(eng, b, 200) for b in (1, 8)}
    del eng
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--variants", default="fp16,int8,int4")
    ap.add_argument("--chunks", type=int, default=N_CHUNKS)
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--awq", default="", help="file .pt scale AWQ (quant/awq.py)")
    ap.add_argument("--ref", default="fp16", help="biến thể làm chuẩn KL (3B: int8 — fp16 không vừa)")
    a = ap.parse_args()
    path = model_dir(a.model)
    from engine.tokenizer import ChatTokenizer

    ids = wikitext_ids(ChatTokenizer(path))
    chunks = [torch.tensor(ids[i * CTX:(i + 1) * CTX], device="cuda") for i in range(a.chunks)]
    short = a.model.split("/")[-1]
    ref_dir = Path("results/raw/ref-" + short)
    ref_dir.mkdir(parents=True, exist_ok=True)
    have_ref = (ref_dir / f"{a.chunks - 1}-768.pt").exists()
    awq = torch.load(a.awq, weights_only=True) if a.awq else None
    out_f = Path(f"results/quant-{short}.json")
    res = json.loads(out_f.read_text()) if out_f.exists() else {}
    res.update({"model": a.model, "ctx": CTX, "chunks": N_CHUNKS, "dataset":
                "wikitext-2-raw-v1 test", "env": env_info()})
    res.setdefault("variants", {})
    for v in a.variants.split(","):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model = load_variant(path, v, awq)
        load_s = time.perf_counter() - t0
        save_ref = v == a.ref
        r = evaluate(model, chunks, ref_dir if (save_ref or have_ref) else None, save_ref)
        have_ref = have_ref or save_ref
        r["weights_MiB"] = round(model.weight_nbytes() / 2**20, 1)
        r["load_s"] = round(load_s, 1)
        if not a.no_speed:
            r["decode"] = decode_ms(model, a.model)
        r["kl_ref"] = a.ref
        r["peak_alloc_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        r["gpu"] = gpu_snapshot()
        res["variants"][v if a.chunks == N_CHUNKS else f"{v}@{a.chunks}chunks"] = r
        print(v, {k: r[k] for k in r if k != "gpu"}, flush=True)
        del model
        out_f.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    base = res["variants"].get("fp16") or res["variants"].get(a.ref)
    for v, r in res["variants"].items():
        if base and "@" not in v:
            r["ppl_delta_pct"] = round(100 * (r["ppl"] / base["ppl"] - 1), 2)
    out_f.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
