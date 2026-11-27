"""GEMV fp16 tự viết so với F.linear (tham chiếu tính fp32), mọi shape của Qwen 0.5B + shape lẻ.

Sai số công bố: so với tích fp32 chính xác, lệch ≤ 2e-3 + 1e-2·|y| (một vài ULP fp16 sau khi
tích luỹ fp32). cuBLAS fp16 cũng chỉ đạt cỡ đó.
"""

import pytest
import torch
import torch.nn.functional as F

from engine import ops

pytestmark = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")

# (N, K): q/o 896×896, k/v 128×896, gate/up 4864×896, down 896×4864, lm_head 151936×896,
# 1.5B: 1536×1536, 256×1536; lẻ: K không chia hết 8, N lẻ
SHAPES = [(896, 896), (128, 896), (4864, 896), (896, 4864), (151936, 896), (1536, 1536),
          (256, 1536), (8960, 1536), (1, 8), (33, 40), (7, 13), (130, 1000), (5, 1)]


def ref(x, w, b):
    return F.linear(x.float(), w.float(), None if b is None else b.float())


@pytest.mark.parametrize("nk", SHAPES)
@pytest.mark.parametrize("m", [1, 2, 3, 8])
@pytest.mark.parametrize("version", [1, 3])
def test_gemv_matches(nk, m, version):
    n, k = nk
    g = torch.Generator(device="cuda").manual_seed(n * 7 + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16, generator=g)
    w = (torch.randn(n, k, device="cuda", dtype=torch.float16, generator=g) / k ** 0.5)
    b = torch.randn(n, device="cuda", dtype=torch.float16, generator=g)
    for bias in (b, None):
        y = ops.gemv(x, w, bias, version).float()
        r = ref(x, w, bias)
        torch.testing.assert_close(y, r, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("version", [0, 2])
@pytest.mark.parametrize("split_k", [1, 2, 4])
def test_all_versions_and_splits(version, split_k):
    x = torch.randn(4, 896, device="cuda", dtype=torch.float16)
    w = torch.randn(130, 896, device="cuda", dtype=torch.float16) / 30
    y = ops.gemv(x, w, None, version, split_k if version else 0).float()
    torch.testing.assert_close(y, ref(x, w, None), atol=2e-3, rtol=1e-2)
    y3 = ops.gemv(x, w, None, 3, split_k).float()
    torch.testing.assert_close(y3, ref(x, w, None), atol=2e-3, rtol=1e-2)


def test_colmajor_matches():
    x = torch.randn(2, 896, device="cuda", dtype=torch.float16)
    w = torch.randn(4864, 896, device="cuda", dtype=torch.float16) / 30
    y = ops.gemv_colmajor(x, w.t().contiguous()).float()
    torch.testing.assert_close(y, ref(x, w, None), atol=2e-3, rtol=1e-2)


def test_misaligned_falls_back():
    buf = torch.randn(1 + 896, device="cuda", dtype=torch.float16)
    x = buf[1:].view(1, 896)
    w = torch.randn(128, 896, device="cuda", dtype=torch.float16) / 30
    torch.testing.assert_close(ops.gemv(x, w).float(), ref(x, w, None), atol=2e-3, rtol=1e-2)


def test_bad_inputs():
    w = torch.randn(8, 16, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError):
        ops.gemv(torch.randn(9, 16, device="cuda", dtype=torch.float16), w)  # M > 8
    with pytest.raises(RuntimeError):
        ops.gemv(torch.randn(1, 15, device="cuda", dtype=torch.float16), w)  # K lệch
    with pytest.raises(RuntimeError):
        ops.gemv(torch.randn(1, 16, device="cuda"), w)  # fp32
