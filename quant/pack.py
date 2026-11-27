"""Lượng tử hoá trọng số và đóng gói cho kernel csrc/kernels/qgemv.cu (khối 13).

Hai định dạng, cả hai chỉ lượng tử TRỌNG SỐ (activation giữ fp16 — weight-only):

INT8 đối xứng per-channel (một scale cho mỗi hàng = mỗi kênh đầu ra):
    s[n] = max_k |W[n,k]| / 127,   q = round(W / s) ∈ [-127, 127],   Ŵ = q · s
    y[n] = s[n] · Σ_k x[k] · q[n,k]     ← scale nhân MỘT lần cuối hàng

INT4 bất đối xứng theo nhóm (group G = 128 phần tử liên tiếp theo K, mỗi nhóm scale + zero):
    s = (max − min) / 15,   z = round(−min / s) ∈ [0, 15],   q = clamp(round(W/s) + z, 0, 15)
    Ŵ = (q − z) · s
    Đóng gói 8 giá trị 4 bit vào một uint32 theo thứ tự XEN KẼ (xem `pack_int4`) để kernel tách
    một cặp giá trị thành half2 bằng một lệnh `lop3` (mẹo số mũ fp16).

Mọi hàm chạy được trên CPU lẫn GPU (torch thuần) và là THAM CHIẾU cho test kernel.
"""

from __future__ import annotations

import torch

GROUP = 128


# ---------------------------------------------------------------- INT8
def quantize_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """W [N, K] → (q int8 [N, K], scale fp16 [N]). Đối xứng per-channel."""
    wf = w.float()
    s = wf.abs().amax(dim=1) / 127.0
    # hàng toàn 0: scale 1 (không phải 1e-8 — số đó làm tròn về 0 trong fp16 → 0/0 = NaN)
    s = torch.where(s > 6.2e-5, s, torch.ones_like(s)).half().float()  # scale lưu fp16: lượng tử theo đúng giá trị kernel sẽ dùng
    q = torch.round(wf / s[:, None]).clamp_(-127, 127).to(torch.int8)
    return q, s.half()


def dequant_int8(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return (q.float() * s.float()[:, None]).half()


# ---------------------------------------------------------------- INT4
def quantize_int4(w: torch.Tensor, group: int = GROUP
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """W [N, K] → (q uint8 [N, K] giá trị 0..15, scale fp16 [N, K/G], zero fp16 [N, K/G]).

    Zero là SỐ NGUYÊN (lưu bằng fp16, chính xác tới 2048) → trong kernel q − z chính xác."""
    n, k = w.shape
    if k % group:
        raise ValueError(f"K = {k} không chia hết group {group}")
    wg = w.float().reshape(n, k // group, group)
    lo = wg.amin(-1).clamp_max(0)  # gồm 0 để số 0 biểu diễn chính xác
    hi = wg.amax(-1).clamp_min(0)
    s = (hi - lo) / 15
    s = torch.where(s > 6.2e-5, s, torch.ones_like(s)).half().float()  # 6.2e-5 ≈ fp16 nhỏ nhất
    z = torch.round(-lo / s).clamp_(0, 15)
    q = torch.clamp(torch.round(wg / s[..., None]) + z[..., None], 0, 15)
    return q.reshape(n, k).to(torch.uint8), s.half(), z.half()


def dequant_int4(q: torch.Tensor, s: torch.Tensor, z: torch.Tensor,
                 group: int = GROUP) -> torch.Tensor:
    n, k = q.shape
    qg = q.float().reshape(n, k // group, group)
    return ((qg - z.float()[..., None]) * s.float()[..., None]).reshape(n, k).half()


# Thứ tự nibble trong một uint32: giá trị v0..v7 nằm ở bit
#   v0:0  v2:4  v4:8  v6:12 | v1:16  v3:20  v5:24  v7:28
# → (word >> 4i) & 0x000F000F cho đúng cặp (v_{2i}, v_{2i+1}) ở nửa thấp / nửa cao: một half2.
_SHIFT = (0, 16, 4, 20, 8, 24, 12, 28)


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """q uint8 [N, K] (0..15), K % 8 == 0 → int32 [N, K/8] (bố trí xen kẽ ở trên)."""
    n, k = q.shape
    if k % 8:
        raise ValueError("K phải chia hết 8")
    q8 = q.to(torch.int64).reshape(n, k // 8, 8)
    word = torch.zeros(n, k // 8, dtype=torch.int64, device=q.device)
    for i, sh in enumerate(_SHIFT):
        word |= q8[..., i] << sh
    return (word - ((word >> 31) << 32)).to(torch.int32)  # về int32 có dấu, giữ nguyên bit


def unpack_int4(p: torch.Tensor) -> torch.Tensor:
    n, kw = p.shape
    w = p.to(torch.int64) & 0xFFFFFFFF
    out = torch.stack([(w >> sh) & 0xF for sh in _SHIFT], dim=-1)
    return out.reshape(n, kw * 8).to(torch.uint8)


def pack_scale_zero(s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """(scale, zero) → fp16 [N, K/G, 2]: kernel đọc cả hai bằng MỘT lần nạp 4 byte."""
    return torch.stack([s, z], dim=-1).contiguous()


class QWeight:
    """Trọng số đã lượng tử của một linear, dạng kernel dùng trực tiếp."""

    __slots__ = ("bits", "group", "q", "s", "shape", "sz")

    def __init__(self, bits: int, q: torch.Tensor, s: torch.Tensor | None,
                 sz: torch.Tensor | None, group: int, shape: tuple[int, int]):
        self.bits, self.q, self.s, self.sz, self.group, self.shape = bits, q, s, sz, group, shape

    @classmethod
    def from_float(cls, w: torch.Tensor, bits: int, group: int = GROUP,
                   chunk_rows: int = 4096) -> QWeight:
        """Lượng tử theo từng khúc `chunk_rows` hàng: phép tính trung gian fp32 của cả ma trận
        151936×2048 (embedding 3B) cần > 1 GiB — không vừa GPU 4 GB (bẫy gặp ở khối 14)."""
        n, k = w.shape
        if n > chunk_rows:
            parts = [cls.from_float(w[i:i + chunk_rows], bits, group, chunk_rows)
                     for i in range(0, n, chunk_rows)]
            cat = lambda xs: None if xs[0] is None else torch.cat(xs)
            return cls(bits, cat([p.q for p in parts]), cat([p.s for p in parts]),
                       cat([p.sz for p in parts]), parts[0].group, (n, k))
        if bits == 8:
            q, s = quantize_int8(w)
            return cls(8, q.contiguous(), s.contiguous(), None, 0, (n, k))
        if bits == 4:
            q, s, z = quantize_int4(w, group)
            return cls(4, pack_int4(q).contiguous(), None, pack_scale_zero(s, z), group, (n, k))
        raise ValueError(f"bits phải là 4 hoặc 8, nhận {bits}")

    def dequant_ref(self) -> torch.Tensor:
        """Ŵ fp16 bằng torch thuần (tham chiếu)."""
        if self.bits == 8:
            return dequant_int8(self.q, self.s)
        return dequant_int4(unpack_int4(self.q), self.sz[..., 0], self.sz[..., 1], self.group)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.q, self.s, self.sz)
                   if t is not None)

    def to(self, device) -> QWeight:
        mv = lambda t: None if t is None else t.to(device)
        return QWeight(self.bits, mv(self.q), mv(self.s), mv(self.sz), self.group, self.shape)
