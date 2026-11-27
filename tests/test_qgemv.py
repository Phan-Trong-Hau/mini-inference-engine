"""Khối 13: lượng tử hoá (quant/pack.py) và GEMV lượng tử (csrc/kernels/qgemv.cu).

Tham chiếu: F.linear fp32 với trọng số ĐÃ GIẢI NÉN bằng torch thuần (Ŵ). Kernel chỉ được sai
khác do thứ tự cộng + làm tròn đầu ra fp16 — không được sai khác do giải nén (giải nén chính xác).
"""

import pytest
import torch
import torch.nn.functional as F

from engine import ops
from quant.pack import (
    QWeight,
    dequant_int4,
    dequant_int8,
    pack_int4,
    quantize_int4,
    quantize_int8,
    unpack_int4,
)

gpu = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")

# (N, K): 0.5B q/o, k/v, gate/up, down, lm_head; 1.5B/3B; N lẻ; K nhỏ nhất (= 1 nhóm)
SHAPES = [(896, 896), (128, 896), (4864, 896), (896, 4864), (151936, 896), (2048, 2048),
          (256, 2048), (11008, 2048), (2048, 11008), (1, 128), (37, 256), (333, 384), (5, 640)]


# ---------------- CPU: lượng tử hoá / đóng gói ----------------
def test_pack_roundtrip():
    g = torch.Generator().manual_seed(0)
    q = torch.randint(0, 16, (7, 64), generator=g, dtype=torch.uint8)
    p = pack_int4(q)
    assert p.dtype == torch.int32 and p.shape == (7, 8)
    assert torch.equal(unpack_int4(p), q)


def test_pack_layout_pairs():
    """Cặp (v_{2i}, v_{2i+1}) ở bit 4i và 16+4i: đúng điều kernel lop3 giả định."""
    q = torch.arange(8, dtype=torch.uint8).view(1, 8)
    w = int(pack_int4(q)[0, 0]) & 0xFFFFFFFF
    for i in range(4):
        pair = (w >> (4 * i)) & 0x000F000F
        assert (pair & 0xF, pair >> 16) == (2 * i, 2 * i + 1)


def test_int8_error_bound():
    w = torch.randn(64, 256, generator=torch.Generator().manual_seed(1))
    q, s = quantize_int8(w)
    err = (dequant_int8(q, s).float() - w).abs()
    assert (err <= s.float()[:, None] * 0.5 + 1e-3).all()  # ≤ nửa bước lượng tử (+ làm tròn fp16)
    w[3] = 0
    q, s = quantize_int8(w)
    assert torch.isfinite(dequant_int8(q, s).float()).all() and (dequant_int8(q, s)[3] == 0).all()
    assert q.abs().max() <= 127


def test_int4_error_bound_and_zero_exact():
    w = torch.randn(32, 256, generator=torch.Generator().manual_seed(2))
    w[0, :128] = 0  # nhóm toàn 0
    q, s, z = quantize_int4(w, 128)
    wh = dequant_int4(q, s, z, 128).float()
    step = s.float().repeat_interleave(128, dim=1)
    assert ((wh - w).abs() <= step * 0.5 + 2e-3 * w.abs() + 1e-3).all()
    assert (wh[0, :128] == 0).all()  # số 0 biểu diễn chính xác (zero point nguyên)
    assert q.max() <= 15 and float(z.max()) <= 15


def test_int4_group64():
    w = torch.randn(8, 192)
    q, s, z = quantize_int4(w, 64)
    assert s.shape == (8, 3)
    assert (dequant_int4(q, s, z, 64).float() - w).abs().max() < 0.5


def test_bad_group_rejected():
    with pytest.raises(ValueError):
        quantize_int4(torch.randn(4, 100), 128)
    with pytest.raises(ValueError):
        QWeight.from_float(torch.randn(4, 128), 3)


# ---------------- GPU: kernel ----------------
def _case(n, k, m, bits, group=128, seed=0):
    g = torch.Generator(device="cuda").manual_seed(n * 13 + k + seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16, generator=g)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16, generator=g) / k ** 0.5
    b = torch.randn(n, device="cuda", dtype=torch.float16, generator=g)
    qw = QWeight.from_float(w, bits, group)
    return x, qw, b


@gpu
@pytest.mark.parametrize("nk", SHAPES)
@pytest.mark.parametrize("m", [1, 2, 5, 8])
@pytest.mark.parametrize("version", [0, 1, 2, 3])
def test_int4_gemv_matches_dequant(nk, m, version):
    n, k = nk
    x, qw, b = _case(n, k, m, 4)
    ref_w = qw.dequant_ref().float()
    for bias in (b, None):
        y = ops.qgemv_int4(x, qw.q, qw.sz, bias, 128, version).float()
        r = F.linear(x.float(), ref_w, None if bias is None else bias.float())
        tol = 2e-2 if version in (1, 3) else 2e-3  # HFMA2: tích fp16 từng 8 phần tử
        torch.testing.assert_close(y, r, atol=tol, rtol=1e-2)


@gpu
@pytest.mark.parametrize("nk", SHAPES)
@pytest.mark.parametrize("m", [1, 3, 8])
def test_int8_gemv_matches_dequant(nk, m):
    n, k = nk
    x, qw, b = _case(n, k, m, 8)
    for bias in (b, None):
        r = F.linear(x.float(), qw.dequant_ref().float(), None if bias is None else bias.float())
        for v in (0, 2):
            y = ops.qgemv_int8(x, qw.q, qw.s, bias, v).float()
            torch.testing.assert_close(y, r, atol=2e-3, rtol=1e-2)


@gpu
@pytest.mark.parametrize("nk", [(896, 896), (4864, 896), (896, 4864), (37, 256)])
@pytest.mark.parametrize("m", [1, 4, 8])
def test_int8_dp4a_matches_w8a8_reference(nk, m):
    """dp4a: x cũng lượng tử int8 per-token → tham chiếu là tích int CHÍNH XÁC × hai scale."""
    n, k = nk
    x, qw, b = _case(n, k, m, 8)
    xs = x.float().abs().amax(1).clamp_min(1e-8) / 127
    xq = torch.round(x.float() / xs[:, None]).clamp(-127, 127)
    r = (xq.double() @ qw.q.double().T).float() * xs[:, None] * qw.s.float()[None] + b.float()
    y = ops.qgemv_int8(x, qw.q, qw.s, b, 1).float()
    # làm tròn x trong kernel (rn) có thể lệch 1 mức ở giá trị .5 → sai số rất nhỏ
    torch.testing.assert_close(y, r, atol=3e-3, rtol=1e-2)


@gpu
@pytest.mark.parametrize("s", [1, 2, 4])
def test_split_k_same_result(s):
    x, qw, b = _case(256, 2048, 3, 4)
    base = ops.qgemv_int4(x, qw.q, qw.sz, b, 128, 0, 1).float()
    torch.testing.assert_close(ops.qgemv_int4(x, qw.q, qw.sz, b, 128, 0, s).float(), base,
                               atol=1e-3, rtol=1e-3)
    x8, q8, b8 = _case(256, 2048, 3, 8)
    base8 = ops.qgemv_int8(x8, q8.q, q8.s, b8, 0, 1).float()
    torch.testing.assert_close(ops.qgemv_int8(x8, q8.q, q8.s, b8, 0, s).float(), base8,
                               atol=1e-3, rtol=1e-3)


@gpu
def test_int4_group64_kernel():
    x, qw, b = _case(300, 640, 2, 4, group=64)
    y = ops.qgemv_int4(x, qw.q, qw.sz, b, 64, 0).float()
    r = F.linear(x.float(), qw.dequant_ref().float(), b.float())
    torch.testing.assert_close(y, r, atol=2e-3, rtol=1e-2)


@gpu
@pytest.mark.parametrize("nk", [(896, 896), (37, 256), (11008, 2048)])
def test_dequant_kernels_exact(nk):
    n, k = nk
    _, q4, _ = _case(n, k, 1, 4)
    assert torch.equal(ops.dequant_int4(q4.q, q4.sz, 128), q4.dequant_ref())
    _, q8, _ = _case(n, k, 1, 8)
    assert torch.equal(ops.dequant_int8(q8.q, q8.s), q8.dequant_ref())


@gpu
def test_bad_inputs_rejected():
    x, qw, _ = _case(64, 256, 1, 4)
    with pytest.raises(RuntimeError):
        ops.qgemv_int4(x[:, :128], qw.q, qw.sz)  # K sai
    with pytest.raises(RuntimeError):
        ops.qgemv_int4(torch.randn(9, 256, device="cuda", dtype=torch.float16), qw.q, qw.sz)
    with pytest.raises(RuntimeError):
        ops.qgemv_int4(x, qw.q, qw.sz, None, 96)  # G không chia hết 32
    with pytest.raises(RuntimeError):
        ops.qgemv_int4(x, qw.q, qw.sz[:10])  # sz thiếu
