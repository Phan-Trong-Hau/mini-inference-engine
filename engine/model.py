"""Qwen2 viết tay bằng PyTorch thuần.

Một lần forward nhận một "batch phẳng": token của nhiều chuỗi nối liền nhau. Mỗi chuỗi có
`n_new` token mới (prefill: cả prompt; decode: 1 token) và `ctx_len` token ngữ cảnh đã/đang
nằm trong KV cache phân trang. Nhờ đó prefill và decode chạy chung một lần gọi.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from engine.config import ModelConfig


@dataclass
class AttnMeta:
    """Thông tin attention cho một batch phẳng, dùng chung cho mọi layer."""

    slot_mapping: torch.Tensor  # [T] vị trí ghi K/V của từng token mới trong pool
    q_index: torch.Tensor  # [B, maxq] chỉ số token trong batch phẳng (đệm = 0)
    kv_slots: torch.Tensor  # [B, maxctx] slot trong pool cần đọc (đệm = 0)
    mask: torch.Tensor  # [B, 1, maxq, maxctx] True = được nhìn
    q_valid: torch.Tensor  # [B, maxq] True = token thật
    last_index: torch.Tensor  # [B] chỉ số token cuối của mỗi chuỗi trong batch phẳng
    # Khối 9: mọi chuỗi decode đúng 1 token (graph). Nhánh attention không dùng boolean-mask
    # indexing (shape động + đồng bộ ngầm → không ghi graph được).
    decode_only: bool = False
    block_size: int = 16
    block_tables: torch.Tensor | None = None  # [B, max_blocks] int32 (kernel paged, khối 10–11)
    ctx_lens: torch.Tensor | None = None  # [B] int32
    # [T] chỉ số của từng token thật trong [B·maxq] (thay cho boolean indexing bằng q_valid:
    # `x[mask]` cần nonzero → cub::DeviceSelect + cudaStreamSynchronize, 24 lần mỗi bước — thấy
    # trong Nsight Systems khối 9)
    out_index: torch.Tensor | None = None

    @classmethod
    def build(cls, seqs: list[tuple[int, int, list[int]]], block_size: int,
              device: torch.device) -> AttnMeta:
        """seqs: (n_new, ctx_len, block_table) theo thứ tự trong batch phẳng.

        ctx_len đã tính cả n_new token mới; token mới nằm ở vị trí ctx_len-n_new..ctx_len-1.
        """
        b = len(seqs)
        maxq = max(n for n, _, _ in seqs)
        maxc = max(c for _, c, _ in seqs)
        slot_mapping, q_index, kv_slots, last = [], [], [], []
        q_valid = torch.zeros(b, maxq, dtype=torch.bool)
        mask = torch.zeros(b, 1, maxq, maxc, dtype=torch.bool)
        off = 0
        for i, (n, c, table) in enumerate(seqs):
            slots = [table[p // block_size] * block_size + p % block_size for p in range(c)]
            slot_mapping += slots[c - n:]
            kv_slots.append(slots + [0] * (maxc - c))
            q_index.append(list(range(off, off + n)) + [off] * (maxq - n))
            q_valid[i, :n] = True
            # token mới thứ j ở vị trí c-n+j, nhìn được key 0..c-n+j (causal)
            pos = torch.arange(c - n, c).unsqueeze(1)
            mask[i, 0, :n, :c] = torch.arange(c).unsqueeze(0) <= pos
            mask[i, 0, n:, 0] = True  # hàng đệm: tránh softmax toàn -inf → NaN
            off += n
            last.append(off - 1)
        t = lambda x: torch.tensor(x, dtype=torch.long, device=device)
        out_index = [i * maxq + j for i, (n, _, _) in enumerate(seqs) for j in range(n)]
        return cls(t(slot_mapping), t(q_index), t(kv_slots), mask.to(device),
                   q_valid.to(device), t(last), block_size=block_size, out_index=t(out_index))


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [T, H, D]; cos/sin: [T, 1, D]. Kiểu rotate_half của HF."""
    h = x.shape[-1] // 2
    rot = torch.cat((-x[..., h:], x[..., :h]), dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


class Qwen2:
    def __init__(self, cfg: ModelConfig, weights: dict[str, torch.Tensor]):
        self.cfg = cfg
        self.w = weights
        d = cfg.head_dim
        self.inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        self.custom_rmsnorm = False  # bật bằng use_custom_kernels(): RMSNorm CUDA tự viết (khối 4)
        self.custom_gemv = False  # GEMV fp16 tự viết cho M nhỏ (khối 6, cắm ở tuần cổng 13)
        self.custom_gemm = False  # GEMM fp16 tự viết cho M > GEMV_MAX_M (khối 8, cắm ở khối 9)
        self.gemm_version = 5  # 5 = HFMA2 (nhanh nhất), 3 = tích luỹ fp32 (xem ADR-0005)
        self.nvtx = False  # đánh dấu NVTX từng layer cho Nsight Systems
        self._inv_freq_dev: torch.Tensor | None = None

    # GEMV dùng khi số hàng M ≤ GEMV_MAX_M; M > 8 chia thành từng nhóm 8 (mỗi nhóm đọc W một
    # lần). M lớn hơn → GEMM tự viết (khối 8). Điểm chuyển đo ở khối 9 (results/gemm_crossover.json):
    # một layer M = 24: GEMV 984 µs vs GEMM v5 1 293; M = 32: 1 305 vs 1 302; M = 48: 1 949 vs 1 352.
    GEMV_MAX_M = 32

    def use_custom_kernels(self, rmsnorm: bool = True, gemv: bool = True, gemm: bool = True
                           ) -> None:
        """Bật kernel CUDA tự viết (chỉ khi model ở GPU fp16 và extension biên dịch được)."""
        ok = self.device.type == "cuda"
        if ok:
            from engine import ops

            ok = ops.available()
        self.custom_rmsnorm = ok and rmsnorm
        self.custom_gemv = ok and gemv and self.dtype == torch.float16
        self.custom_gemm = ok and gemm and self.dtype == torch.float16

    def _linear(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None
                ) -> torch.Tensor:
        m = x.shape[0]
        if self.custom_gemv and m <= self.GEMV_MAX_M:
            from engine import ops

            if m <= 8:
                return ops.gemv(x, w, b)
            return torch.cat([ops.gemv(x[i:i + 8], w, b) for i in range(0, m, 8)])
        if self.custom_gemm and m > self.GEMV_MAX_M:
            from engine import ops

            return ops.gemm(x, w, b, self.gemm_version)
        return F.linear(x, w, b)

    def _norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.custom_rmsnorm:
            from engine import ops

            return ops.rmsnorm(x, w, self.cfg.rms_norm_eps)
        return rms_norm(x, w, self.cfg.rms_norm_eps)

    @classmethod
    def load(cls, path: Path, device: str | torch.device = "cuda",
             dtype: torch.dtype = torch.float16) -> Qwen2:
        cfg = ModelConfig.from_dir(path)
        raw: dict[str, torch.Tensor] = {}
        for f in sorted(path.glob("*.safetensors")):
            raw.update(load_file(f))
        w = {k.removeprefix("model."): v.to(device=device, dtype=dtype) for k, v in raw.items()}
        if "lm_head.weight" not in w:
            w["lm_head.weight"] = w["embed_tokens.weight"]
        return cls(cfg, w)

    @property
    def device(self) -> torch.device:
        return self.w["embed_tokens.weight"].device

    @property
    def dtype(self) -> torch.dtype:
        return self.w["embed_tokens.weight"].dtype

    def _cos_sin(self, positions: torch.Tensor):
        if self._inv_freq_dev is None or self._inv_freq_dev.device != positions.device:
            # chép một lần: H2D trong lúc ghi CUDA Graph là lỗi (và là đồng bộ ẩn mỗi bước)
            self._inv_freq_dev = self.inv_freq.to(positions.device)
        freqs = positions.float().unsqueeze(1) * self._inv_freq_dev
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, meta: AttnMeta,
                k_cache: list[torch.Tensor], v_cache: list[torch.Tensor],
                trace: list[torch.Tensor] | None = None) -> torch.Tensor:
        """Trả logits fp32 của token cuối mỗi chuỗi: [B, vocab].

        k_cache[l], v_cache[l]: [num_slots, kv_heads, head_dim].
        trace: nếu truyền list, nhận hidden state [T, hidden] sau embedding và sau từng layer
        (num_layers + 1 phần tử, cùng quy ước với `output_hidden_states` của HF trừ phần tử
        cuối: HF áp final norm vào phần tử cuối, ta thì không). Dùng để khoanh lỗi từng layer.
        """
        c, w = self.cfg, self.w
        hd, nh, nkv = c.head_dim, c.num_heads, c.num_kv_heads
        x = F.embedding(input_ids, w["embed_tokens.weight"])
        cos, sin = self._cos_sin(positions)
        if trace is not None:
            trace.append(x.clone())
        nvtx = self.nvtx and x.is_cuda
        for i in range(c.num_layers):
            if nvtx:
                torch.cuda.nvtx.range_push(f"layer{i}")
            p = f"layers.{i}."
            h = self._norm(x, w[p + "input_layernorm.weight"])
            q = self._linear(h, w[p + "self_attn.q_proj.weight"], w[p + "self_attn.q_proj.bias"])
            k = self._linear(h, w[p + "self_attn.k_proj.weight"], w[p + "self_attn.k_proj.bias"])
            v = self._linear(h, w[p + "self_attn.v_proj.weight"], w[p + "self_attn.v_proj.bias"])
            q = rope(q.view(-1, nh, hd), cos, sin)
            k = rope(k.view(-1, nkv, hd), cos, sin)
            v = v.view(-1, nkv, hd)
            k_cache[i][meta.slot_mapping] = k
            v_cache[i][meta.slot_mapping] = v
            a = self._attention(q, k_cache[i], v_cache[i], meta)
            x = x + self._linear(a, w[p + "self_attn.o_proj.weight"])
            h = self._norm(x, w[p + "post_attention_layernorm.weight"])
            g = self._linear(h, w[p + "mlp.gate_proj.weight"])
            u = self._linear(h, w[p + "mlp.up_proj.weight"])
            x = x + self._linear(F.silu(g) * u, w[p + "mlp.down_proj.weight"])
            if trace is not None:
                trace.append(x.clone())
            if nvtx:
                torch.cuda.nvtx.range_pop()
        x = self._norm(x[meta.last_index], w["norm.weight"])
        return self._linear(x, w["lm_head.weight"]).float()

    def _attention(self, q, kc, vc, meta: AttnMeta) -> torch.Tensor:
        """Attention tham chiếu: gom K/V theo slot thành tensor đệm rồi dùng SDPA."""
        nh, hd = self.cfg.num_heads, self.cfg.head_dim
        if meta.decode_only:  # B chuỗi × 1 token, theo đúng thứ tự batch phẳng
            b = q.shape[0]
            kb = kc[meta.kv_slots].transpose(1, 2)
            vb = vc[meta.kv_slots].transpose(1, 2)
            o = F.scaled_dot_product_attention(q.view(b, nh, 1, hd), kb, vb, attn_mask=meta.mask,
                                               enable_gqa=True)
            return o.reshape(b, nh * hd)
        qb = q[meta.q_index].transpose(1, 2)  # [B, H, maxq, D]
        kb = kc[meta.kv_slots].transpose(1, 2)  # [B, KVH, maxc, D]
        vb = vc[meta.kv_slots].transpose(1, 2)
        o = F.scaled_dot_product_attention(qb, kb, vb, attn_mask=meta.mask, enable_gqa=True)
        o = o.transpose(1, 2)  # [B, maxq, H, D]
        if meta.out_index is not None:  # gather theo chỉ số: không đồng bộ ngầm
            o = o.reshape(-1, nh, hd)[meta.out_index]
        else:
            o = o[meta.q_valid]  # [T, H, D] theo đúng thứ tự batch phẳng
        return o.reshape(-1, nh * hd)
