"""Kernel CUDA tự viết so với PyTorch trên nhiều shape, kể cả không chia hết kích thước block/vector.

Sai số công bố (fp16): RMSNorm khớp `engine.model.rms_norm` tới 1 ULP fp16 (atol 2e-3 rel 1e-3);
softmax fp16 atol 1e-3 (xác suất ≤ 1); fp32 atol 1e-5. Bỏ qua nếu không có GPU.
"""

import pytest
import torch

from engine import ops
from engine.model import rms_norm

pytestmark = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")

SHAPES = [(1, 896), (7, 896), (3, 1536), (5, 4864), (2, 151936), (4, 1), (3, 7), (9, 33),
          (2, 1000), (1, 2049), (64, 128)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_rmsnorm(shape, dtype):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=dtype, generator=g) * 3
    w = torch.randn(shape[-1], device="cuda", dtype=dtype, generator=g)
    ref = rms_norm(x, w, 1e-6)
    got = ops.rmsnorm(x, w, 1e-6)
    tol = {"atol": 2e-3, "rtol": 1e-3} if dtype == torch.float16 else {"atol": 1e-5, "rtol": 1e-5}
    torch.testing.assert_close(got, ref, **tol)


def test_rmsnorm_large_values_no_fp16_overflow():
    """Tổng bình phương 896 số cỡ 100 = ~9e6 ≫ 65 504: phải tích luỹ fp32."""
    x = torch.full((2, 896), 100.0, device="cuda", dtype=torch.float16)
    w = torch.ones(896, device="cuda", dtype=torch.float16)
    got = ops.rmsnorm(x, w, 1e-6)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, torch.ones_like(got), atol=1e-3, rtol=0)


def test_rmsnorm_noncontiguous_and_3d():
    x = torch.randn(4, 6, 1792, device="cuda", dtype=torch.float16)[..., ::2]
    w = torch.randn(896, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(ops.rmsnorm(x, w, 1e-6), rms_norm(x, w, 1e-6), atol=2e-3, rtol=1e-3)


def test_rmsnorm_misaligned_pointer_falls_back():
    buf = torch.randn(1 + 3 * 896, device="cuda", dtype=torch.float16)
    x = buf[1:].view(3, 896)  # lệch 2 byte: không được dùng vector load 16 byte
    w = torch.randn(896, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(ops.rmsnorm(x, w, 1e-6), rms_norm(x, w, 1e-6), atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("online", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_softmax(shape, dtype, online):
    x = torch.randn(shape, device="cuda", dtype=dtype) * 8
    ref = torch.softmax(x.float(), -1).to(dtype)
    got = ops.softmax(x, online)
    tol = {"atol": 1e-3, "rtol": 1e-2} if dtype == torch.float16 else {"atol": 1e-5, "rtol": 1e-4}
    torch.testing.assert_close(got, ref, **tol)


@pytest.mark.parametrize("online", [False, True])
def test_softmax_large_logits_and_masks(online):
    """Logits lớn (exp tràn nếu không trừ max), -inf (mask), hàng toàn -inf → NaN như torch."""
    x = torch.tensor([[1000.0, 999.0, -1000.0, float("-inf")],
                      [float("-inf")] * 4,
                      [60000.0, 60000.0, 0.0, 0.0]], device="cuda", dtype=torch.float16)
    ref = torch.softmax(x.float(), -1)
    got = ops.softmax(x, online).float()
    torch.testing.assert_close(got[[0, 2]], ref[[0, 2]], atol=1e-3, rtol=0)
    assert torch.isnan(got[1]).all() and torch.isnan(ref[1]).all()


@pytest.mark.parametrize("version", range(5))
@pytest.mark.parametrize("n", [1, 31, 256, 1000, 4097, 1 << 20, 3_000_001])
def test_reduce_sum(version, n):
    x = torch.rand(n, device="cuda") - 0.5
    ref = x.double().sum().item()
    got = ops.reduce_sum(x, version).item()
    assert abs(got - ref) <= 1e-4 * n ** 0.5 + 1e-5


def test_reduce_misaligned():
    x = (torch.rand(10_001, device="cuda") - 0.5)[3:]
    for v in range(5):
        assert abs(ops.reduce_sum(x, v).item() - x.double().sum().item()) < 1e-2


def test_bad_inputs_raise_not_crash():
    with pytest.raises(RuntimeError):
        ops.rmsnorm(torch.randn(2, 8, device="cuda"), torch.randn(9, device="cuda"), 1e-6)
    with pytest.raises(RuntimeError):
        ops.rmsnorm(torch.randn(2, 8), torch.randn(8), 1e-6)  # CPU
    with pytest.raises(RuntimeError):
        ops.softmax(torch.randn(2, 8, device="cuda", dtype=torch.float64))
