"""Khối 12: kernel Triton so với PyTorch / kernel CUDA tự viết (cùng tham chiếu, cùng ngưỡng)."""

import math

import pytest
import torch

from engine import ops
from engine.model import rms_norm
from tests.test_attention import BS, make_pool, ref_attention

triton = pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="cần GPU")


@pytest.mark.parametrize("shape", [(1, 896), (7, 151936), (64, 4096), (3, 13), (128, 1000)])
def test_softmax(shape):
    from kernels_triton.softmax import softmax

    x = torch.randn(*shape, device="cuda", dtype=torch.float16) * 4
    torch.testing.assert_close(softmax(x).float(), x.float().softmax(-1), atol=1e-3, rtol=1e-2)


@pytest.mark.parametrize("shape", [(1, 896), (300, 1536), (5, 100), (4096, 896)])
def test_rmsnorm(shape):
    from kernels_triton.rmsnorm import rmsnorm

    x = torch.randn(*shape, device="cuda", dtype=torch.float16)
    w = torch.randn(shape[-1], device="cuda", dtype=torch.float16)
    torch.testing.assert_close(rmsnorm(x, w, 1e-6), rms_norm(x, w, 1e-6), atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("ctxs", [[1], [17], [1000], [3, 900, 64, 2049, 1], [300] * 32])
@pytest.mark.parametrize("splits", [0, 1, 3])
def test_decode_attention(ctxs, splits):
    from kernels_triton.decode_attn import attn_decode

    kc, vc, bt = make_pool(ctxs, 2, 64, seed=len(ctxs) + max(ctxs))
    q = torch.randn(len(ctxs), 14, 64, device="cuda", dtype=torch.float16)
    cl = torch.tensor(ctxs, dtype=torch.int32, device="cuda")
    o = attn_decode(q, kc, vc, bt, cl, BS, max(ctxs), 1 / math.sqrt(64), splits)
    ref = ref_attention(q, kc, vc, bt, [1] * len(ctxs), ctxs)
    torch.testing.assert_close(o.float(), ref, atol=2e-3, rtol=1e-2)
    if ops.available():  # cùng đầu vào → cùng kết quả với bản CUDA (trong ngưỡng fp16)
        oc = ops.attn_decode(q, kc, vc, bt, cl, BS, max(ctxs), 1 / math.sqrt(64), splits)
        torch.testing.assert_close(o, oc, atol=2e-3, rtol=1e-2)
