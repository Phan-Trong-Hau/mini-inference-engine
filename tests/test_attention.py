"""Khối 10: attention tự viết (prefill kiểu FlashAttention, decode paged + split-K) so với tham
chiếu fp32 tính từ K/V gom theo block table. Nhiều độ dài (kể cả lẻ, < 1 block, vượt nhiều tile),
GQA G = 7 (0.5B) và 6 (1.5B, D = 128), block table xáo trộn, batch trộn prefill + decode.

Sai số công bố: ≤ 2e-3 + 1e-2·|o| (đầu ra fp16, softmax và tích luỹ fp32).
"""

import math

import pytest
import torch

from engine import ops

pytestmark = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")
BS = 16


def make_pool(ctxs, kvh, d, seed, extra_blocks=7):
    g = torch.Generator(device="cuda").manual_seed(seed)
    need = sum(-(-c // BS) for c in ctxs) + extra_blocks
    perm = torch.randperm(need, generator=g, device="cuda").tolist()  # block không liên tiếp
    kc = torch.randn(need * BS, kvh, d, device="cuda", dtype=torch.float16, generator=g)
    vc = torch.randn(need * BS, kvh, d, device="cuda", dtype=torch.float16, generator=g)
    maxb = max(-(-c // BS) for c in ctxs)
    bt = torch.zeros(len(ctxs), maxb, dtype=torch.int32, device="cuda")
    i = 0
    for b, c in enumerate(ctxs):
        nb = -(-c // BS)
        bt[b, :nb] = torch.tensor(perm[i:i + nb], dtype=torch.int32)
        i += nb
    return kc, vc, bt


def gather(kc, bt, b, c):
    pos = torch.arange(c, device="cuda")
    slots = bt[b, pos // BS].long() * BS + pos % BS
    return kc[slots].float()  # [c, KVH, D]


def ref_attention(q, kc, vc, bt, ns, ctxs):
    """q [T, H, D]; chuỗi b có ns[b] token mới ở cuối ngữ cảnh ctxs[b]."""
    h, d = q.shape[1], q.shape[2]
    kvh = kc.shape[1]
    out, off = [], 0
    for b, (n, c) in enumerate(zip(ns, ctxs)):
        k = gather(kc, bt, b, c).repeat_interleave(h // kvh, dim=1)  # [c, H, D]
        v = gather(vc, bt, b, c).repeat_interleave(h // kvh, dim=1)
        qq = q[off:off + n].float()
        s = torch.einsum("qhd,khd->hqk", qq, k) / math.sqrt(d)
        qp = torch.arange(c - n, c, device="cuda")[:, None]
        s = s.masked_fill(torch.arange(c, device="cuda")[None, :] > qp, float("-inf"))
        out.append(torch.einsum("hqk,khd->qhd", s.softmax(-1), v))
        off += n
    return torch.cat(out)


CASES = [  # (ns, ctxs): ns[b] token mới, ngữ cảnh ctxs[b] (gồm cả token mới)
    ([1], [1]), ([5], [5]), ([17], [17]), ([33], [33]), ([128], [128]), ([200], [200]),
    ([7, 70, 1], [7, 70, 1]),  # nhiều chuỗi prefill độ dài khác nhau
    ([1, 1, 1], [9, 300, 47]),  # decode thuần qua kernel prefill
    ([40, 1, 3], [100, 513, 3]),  # trộn: prefill có ngữ cảnh cũ (sau preempt/chunk) + decode
    ([513], [513]),
]


@pytest.mark.parametrize("ns,ctxs", CASES)
@pytest.mark.parametrize("hkd", [(14, 2, 64), (12, 2, 128), (4, 4, 64)])
def test_prefill_matches(ns, ctxs, hkd):
    h, kvh, d = hkd
    kc, vc, bt = make_pool(ctxs, kvh, d, seed=sum(ctxs) + h)
    q = torch.randn(sum(ns), h, d, device="cuda", dtype=torch.float16)
    cu = torch.tensor([0] + list(torch.tensor(ns).cumsum(0)), dtype=torch.int32, device="cuda")
    cl = torch.tensor(ctxs, dtype=torch.int32, device="cuda")
    o = ops.attn_prefill(q, kc, vc, cu, cl, bt, BS, max(ns), 1 / math.sqrt(d))
    torch.testing.assert_close(o.float(), ref_attention(q, kc, vc, bt, ns, ctxs),
                               atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("ctxs", [[1], [15], [16], [17], [255], [1000], [4096],
                                  [3, 900, 64, 2049, 1], [300] * 32])
@pytest.mark.parametrize("hkd", [(14, 2, 64), (12, 2, 128)])
@pytest.mark.parametrize("splits", [0, 1, 3, 8])
def test_decode_matches(ctxs, hkd, splits):
    h, kvh, d = hkd
    kc, vc, bt = make_pool(ctxs, kvh, d, seed=len(ctxs) * 1000 + max(ctxs))
    q = torch.randn(len(ctxs), h, d, device="cuda", dtype=torch.float16)
    cl = torch.tensor(ctxs, dtype=torch.int32, device="cuda")
    o = ops.attn_decode(q, kc, vc, bt, cl, BS, max(ctxs), 1 / math.sqrt(d), splits)
    torch.testing.assert_close(o.float(), ref_attention(q, kc, vc, bt, [1] * len(ctxs), ctxs),
                               atol=2e-3, rtol=1e-2)


def test_large_scores_no_fp16_overflow():
    """|q·k| ≈ 64·30·30 ≫ 65 504: phải tính fp32 (bẫy weeks/Q2.md)."""
    kc, vc, bt = make_pool([64], 2, 64, seed=1)
    kc.fill_(30)
    q = torch.full((64, 14, 64), 30.0, device="cuda", dtype=torch.float16)
    cu = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
    cl = torch.tensor([64], dtype=torch.int32, device="cuda")
    o = ops.attn_prefill(q, kc, vc, cu, cl, bt, BS, 64, 1.0)
    assert torch.isfinite(o).all()
    od = ops.attn_decode(q[:1], kc, vc, bt, cl, BS, 64, 1.0, 0)
    assert torch.isfinite(od).all()


def test_prefill_memory_not_quadratic():
    """n = 4096: SDPA gom K/V + mask n×n; kernel của ta chỉ cấp đầu ra [n, H, D]."""
    n = 4096
    kc, vc, bt = make_pool([n], 2, 64, seed=2)
    q = torch.randn(n, 14, 64, device="cuda", dtype=torch.float16)
    cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    cl = torch.tensor([n], dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ops.attn_prefill(q, kc, vc, cu, cl, bt, BS, n, 0.125)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - base
    assert extra <= q.numel() * 2 * 1.01  # chỉ tensor đầu ra; n² fp32 sẽ là 64 MiB mỗi head
