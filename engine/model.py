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
from quant.pack import QWeight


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
    # Khối 11: dữ liệu cho kernel attention tự viết (đọc pool paged trực tiếp)
    cu_q: torch.Tensor | None = None  # [B+1] int32
    max_n: int = 0  # số token mới lớn nhất của một chuỗi
    max_ctx: int = 0  # chặn trên ctx_lens (chọn số đoạn split-K)

    @classmethod
    def build_paged(cls, seqs: list[tuple[int, int, list[int]]], block_size: int,
                    device: torch.device) -> AttnMeta:
        """Cho kernel attention tự viết: không cần kv_slots/mask (O(ctx) Python mỗi chuỗi mỗi
        bước ở bản tham chiếu) — chỉ block table, độ dài, vị trí ghi."""
        b = len(seqs)
        maxb = max(len(t) for _, _, t in seqs)
        bt = torch.zeros(b, maxb, dtype=torch.int32)
        slot_mapping, last, cu = [], [], [0]
        for i, (n, c, table) in enumerate(seqs):
            bt[i, :len(table)] = torch.tensor(table, dtype=torch.int32)
            slot_mapping += [table[p // block_size] * block_size + p % block_size
                             for p in range(c - n, c)]
            cu.append(cu[-1] + n)
            last.append(cu[-1] - 1)
        i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=device)
        i64 = lambda x: torch.tensor(x, dtype=torch.long, device=device)
        return cls(slot_mapping=i64(slot_mapping), q_index=None, kv_slots=None, mask=None,
                   q_valid=None, last_index=i64(last), block_size=block_size,
                   block_tables=bt.to(device), ctx_lens=i32([c for _, c, _ in seqs]),
                   cu_q=i32(cu), max_n=max(n for n, _, _ in seqs),
                   max_ctx=max(c for _, c, _ in seqs),
                   decode_only=all(n == 1 for n, _, _ in seqs))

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
        self.custom_attn = False  # attention tự viết đọc pool paged (khối 10, cắm ở khối 11)
        self.fused = False  # qkv/gate_up gộp, RoPE+ghi KV, residual+RMSNorm, SiLU×up (khối 11)
        self._inv_freq_dev: torch.Tensor | None = None
        self.quant: str | None = None  # "int8" / "int4" (khối 14): linear là QWeight
        self.q8_version = 2  # INT8: 2 = R=4 hàng/warp (khối 18; 0 = warp/hàng khối 13)
        self.qgemv_version = 3  # INT4: 3 = R=4 hàng/warp + HFMA2 (nhanh nhất, khối 13); 2 = fp32

    # GEMV dùng khi số hàng M ≤ GEMV_MAX_M; M > 8 chia thành từng nhóm 8 (mỗi nhóm đọc W một
    # lần). M lớn hơn → GEMM tự viết (khối 8). Điểm chuyển đo ở khối 9 (results/gemm_crossover.json):
    # một layer M = 24: GEMV 984 µs vs GEMM v5 1 293; M = 32: 1 305 vs 1 302; M = 48: 1 949 vs 1 352.
    GEMV_MAX_M = 32

    def use_custom_kernels(self, rmsnorm: bool = True, gemv: bool = True, gemm: bool = True,
                           attn: bool = True, fused: bool = True) -> None:
        """Bật kernel CUDA tự viết (chỉ khi model ở GPU fp16 và extension biên dịch được)."""
        ok = self.device.type == "cuda"
        if ok:
            from engine import ops

            ok = ops.available()
        self.custom_rmsnorm = ok and rmsnorm
        self.custom_gemv = ok and gemv and self.dtype == torch.float16
        self.custom_gemm = ok and gemm and self.dtype == torch.float16
        half = self.dtype == torch.float16
        self.custom_attn = ok and attn and half and self.cfg.head_dim in (64, 128)
        self.fused = ok and fused and half and self.custom_rmsnorm
        if self.fused:
            self._merge_weights()

    def _merge_weights(self) -> None:
        """Gộp q,k,v → qkv và gate,up → gate_up (một GEMV thay vì 3 / 2). Tensor gốc được thay
        bằng VIEW vào tensor gộp, nên không tốn thêm VRAM (đỉnh tạm thời: một layer)."""
        w = self.w
        for i in range(self.cfg.num_layers):
            p = f"layers.{i}."
            if p + "qkv.weight" in w:
                continue
            for name, parts in (("qkv", ["q_proj", "k_proj", "v_proj"]),
                                ("gate_up", ["gate_proj", "up_proj"])):
                pre = p + ("self_attn." if name == "qkv" else "mlp.")
                ws = [w[pre + n + ".weight"] for n in parts]
                cat = torch.cat(ws)
                off = 0
                for n, t in zip(parts, ws):
                    w[pre + n + ".weight"] = cat[off:off + t.shape[0]]
                    off += t.shape[0]
                w[p + name + ".weight"] = cat
                if name == "qkv":
                    bs = [w[pre + n + ".bias"] for n in parts]
                    bcat = torch.cat(bs)
                    off = 0
                    for n, t in zip(parts, bs):
                        w[pre + n + ".bias"] = bcat[off:off + t.shape[0]]
                        off += t.shape[0]
                    w[p + "qkv.bias"] = bcat

    def _qlinear(self, x: torch.Tensor, w: QWeight, b: torch.Tensor | None) -> torch.Tensor:
        """Linear với trọng số lượng tử (khối 14). M ≤ 32: GEMV lượng tử (đọc byte nén — chỗ
        lượng tử hoá có lợi); M lớn (prefill): giải nén cả ma trận ra fp16 rồi GEMM v5 — prefill
        là compute-bound nên byte trọng số không phải nút thắt; chi phí giải nén ~0,3 ms/ma trận."""
        from engine import ops

        m = x.shape[0]
        if x.is_cuda and m <= self.GEMV_MAX_M:
            x = x.contiguous()
            if w.bits == 4:
                f = lambda xx: ops.qgemv_int4(xx, w.q, w.sz, b, w.group, self.qgemv_version)
            else:
                f = lambda xx: ops.qgemv_int8(xx, w.q, w.s, b, self.q8_version)
            if m <= 8:
                return f(x)
            return torch.cat([f(x[i:i + 8]) for i in range(0, m, 8)])
        if x.is_cuda:
            wd = ops.dequant_int4(w.q, w.sz, w.group) if w.bits == 4 else ops.dequant_int8(w.q, w.s)
        else:
            wd = w.dequant_ref().to(x.dtype)
        return self._linear(x, wd, b)

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        e = self.w["embed_tokens.weight"]
        if not isinstance(e, QWeight):
            return F.embedding(ids, e)
        from engine import ops  # bảng embedding lượng tử: gom T hàng nén rồi giải nén T hàng

        if e.bits == 4:
            return ops.dequant_int4(e.q[ids].contiguous(), e.sz[ids].contiguous(), e.group)
        return ops.dequant_int8(e.q[ids].contiguous(), e.s[ids].contiguous())

    def _linear(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None
                ) -> torch.Tensor:
        if isinstance(w, QWeight):
            return self._qlinear(x, w, b)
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

    @classmethod
    def load_quantized(cls, path: Path, bits: int, group: int = 128, device: str = "cuda",
                       quant_lm_head: bool = True, awq_scales: dict | None = None,
                       head_bits: int | None = None) -> Qwen2:
        """Nạp + lượng tử KHI NẠP (khối 14): trọng số đọc về RAM, rồi từng ma trận lên GPU,
        lượng tử, bỏ bản fp16 — GPU không bao giờ giữ cả model fp16 (3B fp16 = 6,2 GB > 4 GB).
        q/k/v và gate/up gộp TRƯỚC khi lượng tử (cho đường fused khối 11).
        awq_scales: {"layers.i.qkv" | "layers.i.gate_up" | "layers.i.down": s [K]} (quant/awq.py)."""
        cfg = ModelConfig.from_dir(path)
        raw: dict[str, torch.Tensor] = {}
        for f in sorted(path.glob("*.safetensors")):
            raw.update(load_file(f))
        raw = {k.removeprefix("model."): v for k, v in raw.items()}
        dev = torch.device(device)
        half = lambda t: t.to(device=dev, dtype=torch.float16)
        q = lambda t: QWeight.from_float(half(t), bits, group)
        awq = awq_scales or {}
        w: dict = {}
        for i in range(cfg.num_layers):
            p = f"layers.{i}."
            a, m = p + "self_attn.", p + "mlp."
            ln1 = raw.pop(p + "input_layernorm.weight").float()
            ln2 = raw.pop(p + "post_attention_layernorm.weight").float()
            qkv = torch.cat([raw.pop(a + n + "_proj.weight") for n in "qkv"]).float()
            gu = torch.cat([raw.pop(m + "gate_proj.weight"), raw.pop(m + "up_proj.weight")]).float()
            down = raw.pop(m + "down_proj.weight").float()
            # AWQ: W·diag(s), x/s — gộp 1/s vào trọng số RMSNorm phía trước (qkv, gate_up) và
            # vào hàng của up_proj (down: silu(g)·u tuyến tính theo u)
            if p + "qkv" in awq:
                s_ = awq[p + "qkv"].float().cpu()
                qkv, ln1 = qkv * s_, ln1 / s_
            if p + "gate_up" in awq:
                s_ = awq[p + "gate_up"].float().cpu()
                gu, ln2 = gu * s_, ln2 / s_
            if p + "down" in awq:
                s_ = awq[p + "down"].float().cpu()
                down = down * s_
                gu[cfg.intermediate_size:] /= s_[:, None]
            w[p + "input_layernorm.weight"] = half(ln1)
            w[p + "post_attention_layernorm.weight"] = half(ln2)
            w[p + "qkv.weight"] = q(qkv)
            w[p + "qkv.bias"] = half(torch.cat([raw.pop(a + n + "_proj.bias") for n in "qkv"]))
            w[p + "self_attn.o_proj.weight"] = q(raw.pop(a + "o_proj.weight"))
            w[p + "gate_up.weight"] = q(gu)
            w[p + "mlp.down_proj.weight"] = q(down)
            del qkv, gu, down
        w["norm.weight"] = half(raw.pop("norm.weight"))
        emb = raw.pop("embed_tokens.weight")
        head = raw.pop("lm_head.weight", emb)
        if quant_lm_head:  # head_bits: lm_head/embedding lượng tử với số bit riêng (vd. 8)
            qh = lambda t: QWeight.from_float(half(t), head_bits or bits, group)
            w["lm_head.weight"] = qh(head)
            w["embed_tokens.weight"] = w["lm_head.weight"] if head is emb else qh(emb)
        else:
            w["embed_tokens.weight"] = half(emb)
            w["lm_head.weight"] = w["embed_tokens.weight"] if head is emb else half(head)
        del raw
        if dev.type == "cuda":  # trả bộ nhớ trung gian của phép lượng tử về driver (cho KV cache)
            torch.cuda.empty_cache()
        model = cls(cfg, w)
        model.quant = f"int{bits}"
        return model

    @property
    def device(self) -> torch.device:
        return self.w["norm.weight"].device

    @property
    def dtype(self) -> torch.dtype:
        return self.w["norm.weight"].dtype

    def weight_nbytes(self) -> int:
        """Byte trọng số trên thiết bị, đếm theo storage (view của tensor gộp không đếm hai lần)."""
        st = {}
        for t in self.w.values():
            ts = [x for x in (t.q, t.s, t.sz) if x is not None] if isinstance(t, QWeight) else [t]
            for x in ts:
                st[x.untyped_storage().data_ptr()] = x.untyped_storage().nbytes()
        return sum(st.values())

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
                trace: list[torch.Tensor] | None = None, return_hidden: bool = False
                ) -> torch.Tensor:
        """Trả logits fp32 của token cuối mỗi chuỗi: [B, vocab].

        k_cache[l], v_cache[l]: [num_slots, kv_heads, head_dim].
        trace: nếu truyền list, nhận hidden state [T, hidden] sau embedding và sau từng layer
        (num_layers + 1 phần tử, cùng quy ước với `output_hidden_states` của HF trừ phần tử
        cuối: HF áp final norm vào phần tử cuối, ta thì không). Dùng để khoanh lỗi từng layer.
        return_hidden: trả hidden state SAU final norm của MỌI token [T, hidden] thay vì logits
        token cuối (đo perplexity, khối 14: lm_head tính theo từng khúc để không cấp T×vocab).
        """
        c, w = self.cfg, self.w
        hd, nh, nkv = c.head_dim, c.num_heads, c.num_kv_heads
        x = self._embed(input_ids)
        cos, sin = self._cos_sin(positions)
        if trace is not None:
            trace.append(x.clone())
        if self.fused and trace is None:
            return self._forward_fused(x, cos, sin, meta, k_cache, v_cache, return_hidden)
        if self.quant:
            raise RuntimeError("model lượng tử chỉ chạy đường fused (GPU + kernel tự viết)")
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
        if return_hidden:
            return self._norm(x, w["norm.weight"])
        x = self._norm(x[meta.last_index], w["norm.weight"])
        return self._linear(x, w["lm_head.weight"]).float()

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """lm_head cho hidden đã norm (dùng với return_hidden)."""
        return self._linear(h, self.w["lm_head.weight"]).float()

    def _forward_fused(self, x, cos, sin, meta: AttnMeta, k_cache, v_cache,
                       return_hidden: bool = False) -> torch.Tensor:
        """Forward với kernel gộp (khối 11): mỗi layer 7 lời gọi thay vì ~25.
        norm → qkv (1 GEMV) → RoPE+ghi KV → attention → o → residual+norm → gate_up (1 GEMV)
        → SiLU×up → down → residual+norm của layer kế."""
        from engine import ops

        c, w = self.cfg, self.w
        eps = c.rms_norm_eps
        cos2, sin2 = cos.reshape(cos.shape[0], -1), sin.reshape(sin.shape[0], -1)
        nvtx = self.nvtx
        h = ops.rmsnorm(x, w["layers.0.input_layernorm.weight"], eps)
        for i in range(c.num_layers):
            if nvtx:
                torch.cuda.nvtx.range_push(f"layer{i}")
            p = f"layers.{i}."
            qkv = self._linear(h, w[p + "qkv.weight"], w[p + "qkv.bias"])
            q = ops.rope_kv_write(qkv, cos2, sin2, meta.slot_mapping, k_cache[i], v_cache[i],
                                  c.num_heads)
            a = self._attention(q, k_cache[i], v_cache[i], meta)
            o = self._linear(a, w[p + "self_attn.o_proj.weight"])
            h = ops.add_rmsnorm(x, o, w[p + "post_attention_layernorm.weight"], eps)
            m = ops.silu_mul(self._linear(h, w[p + "gate_up.weight"]))
            d = self._linear(m, w[p + "mlp.down_proj.weight"])
            if i + 1 < c.num_layers:
                h = ops.add_rmsnorm(x, d, w[f"layers.{i + 1}.input_layernorm.weight"], eps)
            else:
                x = x + d
            if nvtx:
                torch.cuda.nvtx.range_pop()
        if return_hidden:
            return self._norm(x, w["norm.weight"])
        x = self._norm(x[meta.last_index], w["norm.weight"])
        return self._linear(x, w["lm_head.weight"]).float()

    def _attention(self, q, kc, vc, meta: AttnMeta) -> torch.Tensor:
        """Attention tham chiếu: gom K/V theo slot thành tensor đệm rồi dùng SDPA."""
        nh, hd = self.cfg.num_heads, self.cfg.head_dim
        if meta.block_tables is not None and self.custom_attn:
            from engine import ops

            q3 = q.reshape(-1, nh, hd)
            sc = 1.0 / hd ** 0.5
            if meta.decode_only:  # mỗi chuỗi 1 query: kernel decode paged + split-K
                o = ops.attn_decode(q3, kc, vc, meta.block_tables, meta.ctx_lens,
                                    meta.block_size, meta.max_ctx, sc, 0)
            else:  # prefill hoặc batch trộn: MỘT lời gọi kernel prefill (decode = chuỗi n = 1)
                o = ops.attn_prefill(q3, kc, vc, meta.cu_q, meta.ctx_lens, meta.block_tables,
                                     meta.block_size, meta.max_n, sc)
            return o.reshape(-1, nh * hd)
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
