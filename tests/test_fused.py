"""Khối 11: kernel gộp so với chuỗi phép PyTorch mà chúng thay thế (engine/model.py)."""

import pytest
import torch
import torch.nn.functional as F

from engine import ops
from engine.model import rms_norm, rope

pytestmark = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")


@pytest.mark.parametrize("T", [1, 3, 64, 257])
@pytest.mark.parametrize("h,kvh,d", [(14, 2, 64), (12, 2, 128)])
def test_rope_kv_write(T, h, kvh, d):
    g = torch.Generator(device="cuda").manual_seed(T + h)
    qkv = torch.randn(T, (h + 2 * kvh) * d, device="cuda", dtype=torch.float16, generator=g)
    pos = torch.randint(0, 4000, (T,), device="cuda", generator=g)
    inv = 1.0 / (1e6 ** (torch.arange(0, d, 2, device="cuda").float() / d))
    f = pos.float()[:, None] * inv
    emb = torch.cat((f, f), -1)
    cos, sin = emb.cos(), emb.sin()
    n_slots = 4 * T + 8
    slots = torch.randperm(n_slots, device="cuda", generator=g)[:T]
    kc = torch.zeros(n_slots, kvh, d, device="cuda", dtype=torch.float16)
    vc = torch.zeros_like(kc)
    q = ops.rope_kv_write(qkv, cos, sin, slots, kc, vc, h)
    rq, rk, rv = qkv.split([h * d, kvh * d, kvh * d], -1)
    eq = rope(rq.view(T, h, d), cos[:, None], sin[:, None])
    ek = rope(rk.reshape(T, kvh, d), cos[:, None], sin[:, None])
    torch.testing.assert_close(q, eq, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(kc[slots], ek, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(vc[slots], rv.reshape(T, kvh, d), atol=0, rtol=0)
    mask = torch.ones(n_slots, dtype=torch.bool, device="cuda")
    mask[slots] = False
    assert (kc[mask] == 0).all() and (vc[mask] == 0).all()  # không ghi ra ngoài slot


@pytest.mark.parametrize("T,H", [(1, 896), (7, 896), (300, 1536), (5, 100), (3, 13)])
def test_add_rmsnorm(T, H):
    x = torch.randn(T, H, device="cuda", dtype=torch.float16)
    d = torch.randn(T, H, device="cuda", dtype=torch.float16)
    w = torch.randn(H, device="cuda", dtype=torch.float16)
    ex = x + d
    eh = rms_norm(ex, w, 1e-6)
    xx = x.clone()
    hh = ops.add_rmsnorm(xx, d, w, 1e-6)
    torch.testing.assert_close(xx, ex, atol=0, rtol=0)  # cộng fp16 y hệt PyTorch
    torch.testing.assert_close(hh, eh, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("T,I", [(1, 4864), (9, 4864), (100, 8960), (3, 5)])
def test_silu_mul(T, I):
    gu = torch.randn(T, 2 * I, device="cuda", dtype=torch.float16) * 3
    g, u = gu[:, :I], gu[:, I:]
    torch.testing.assert_close(ops.silu_mul(gu), F.silu(g) * u, atol=2e-3, rtol=1e-2)
