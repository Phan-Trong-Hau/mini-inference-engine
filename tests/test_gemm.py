"""Khối 8: GEMM fp16 tự viết (v0–v5) so với tích fp32, shape của model (M = số token prefill) và
shape lẻ (không chia hết tile, K không chia hết 8, con trỏ lệch).

Sai số công bố: v0–v4 (tích luỹ fp32): ≤ 2e-3 + 1e-2·|y| như GEMV. v5 (HFMA2, tích fp16 từng đoạn
8): ≤ 1e-2 + 2e-2·|y| — đo thật ở docs/notes/gemm.md.
"""

import pytest
import torch
import torch.nn.functional as F

from engine import ops

pytestmark = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")

# (M, N, K): prefill 0.5B (q/o, k/v, gate/up, down) với M khác nhau; 1.5B; shape lẻ
SHAPES = [(65, 896, 896), (128, 128, 896), (200, 4864, 896), (512, 896, 4864),
          (1, 896, 896), (64, 1536, 1536), (97, 8960, 1536), (33, 40, 72), (7, 13, 5),
          (129, 130, 1000), (300, 1, 8), (1, 1, 1), (257, 129, 17)]
TOL = {v: (2e-3, 1e-2) for v in range(5)} | {5: (1e-2, 2e-2)}


def ref(x, w, b):
    return F.linear(x.float(), w.float(), None if b is None else b.float())


@pytest.mark.parametrize("mnk", SHAPES)
@pytest.mark.parametrize("version", [0, 1, 2, 3, 4, 5])
def test_gemm_matches(mnk, version):
    m, n, k = mnk
    g = torch.Generator(device="cuda").manual_seed(m * 31 + n * 7 + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16, generator=g)
    w = torch.randn(n, k, device="cuda", dtype=torch.float16, generator=g) / k ** 0.5
    b = torch.randn(n, device="cuda", dtype=torch.float16, generator=g)
    atol, rtol = TOL[version]
    for bias in (b, None):
        y = ops.gemm(x, w, bias, version).float()
        torch.testing.assert_close(y, ref(x, w, bias), atol=atol, rtol=rtol)


@pytest.mark.parametrize("tile", [1, 2])
@pytest.mark.parametrize("version", [3, 4, 5])
def test_both_tiles(tile, version):
    x = torch.randn(150, 896, device="cuda", dtype=torch.float16)
    w = torch.randn(300, 896, device="cuda", dtype=torch.float16) / 30
    atol, rtol = TOL[version]
    torch.testing.assert_close(ops.gemm(x, w, None, version, tile).float(), ref(x, w, None),
                               atol=atol, rtol=rtol)


def test_misaligned_and_noncontiguous():
    buf = torch.randn(1 + 70 * 896, device="cuda", dtype=torch.float16)
    x = buf[1:].view(70, 896)  # lệch 2 byte → không nạp vector được, phải lùi về vô hướng
    w = torch.randn(256, 896, device="cuda", dtype=torch.float16) / 30
    torch.testing.assert_close(ops.gemm(x, w).float(), ref(x, w, None), atol=2e-3, rtol=1e-2)
    xt = torch.randn(896, 70, device="cuda", dtype=torch.float16).t()
    torch.testing.assert_close(ops.gemm(xt, w).float(), ref(xt, w, None), atol=2e-3, rtol=1e-2)


def test_large_values_no_overflow_v4():
    # tích luỹ fp32: tổng vượt 65504 ở giữa vẫn đúng nếu kết quả cuối nằm trong fp16
    x = torch.full((64, 4864), 4.0, device="cuda", dtype=torch.float16)
    w = torch.full((64, 4864), 4.0, device="cuda", dtype=torch.float16)
    w[:, 2432:] = -4.0
    y = ops.gemm(x, w, None, 4).float()
    assert torch.all(y == 0)


def test_rejects_bad_input():
    x = torch.randn(4, 8, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError):
        ops.gemm(x, torch.randn(4, 9, device="cuda", dtype=torch.float16))
    with pytest.raises(RuntimeError):
        ops.gemm(x.float(), torch.randn(4, 8, device="cuda"))
    with pytest.raises(RuntimeError):
        ops.gemm(x, x, torch.randn(5, device="cuda", dtype=torch.float16))
