"""Paged decode attention bằng Triton (khối 12), cùng giao diện với ops.attn_decode.

Một program cho (chuỗi b, head KV, đoạn s) — giống bản CUDA: nạp K/V một lần cho cả G head Q
(GQA), online softmax theo tile BLOCK_N khoá, split-K + bước gộp bằng PyTorch. Triton tự lo
nạp vector, chia luồng, shared memory; ta chỉ viết ở mức “khối dữ liệu”.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _decode(q_ptr, k_ptr, v_ptr, bt_ptr, len_ptr, acc_ptr, ml_ptr, scale, H, KVH, max_blocks,
            chunk, BS: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
            BLOCK_N: tl.constexpr, S: tl.constexpr):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    s = tl.program_id(2)
    ctx = tl.load(len_ptr + b)
    beg = s * chunk
    end = tl.minimum(ctx, beg + chunk)
    g = tl.arange(0, GP)
    gm = g < G
    d = tl.arange(0, D)
    qh = kvh * G + g
    q = tl.load(q_ptr + (b * H + qh)[:, None] * D + d[None, :], mask=gm[:, None], other=0.0)
    q = q.to(tl.float32) * scale  # [GP, D]
    m = tl.full([GP], float("-inf"), tl.float32)
    l = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    for t0 in range(beg, end, BLOCK_N):
        t = t0 + tl.arange(0, BLOCK_N)
        tm = t < end
        blk = tl.load(bt_ptr + b * max_blocks + t // BS, mask=tm, other=0)
        row = (blk * BS + t % BS) * KVH + kvh
        k = tl.load(k_ptr + row[:, None] * D + d[None, :], mask=tm[:, None], other=0.0)
        v = tl.load(v_ptr + row[:, None] * D + d[None, :], mask=tm[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee")  # [GP, BLOCK_N]
        sc = tl.where(tm[None, :], sc, float("-inf"))
        mn = tl.maximum(m, tl.max(sc, 1))
        p = tl.exp(sc - mn[:, None])
        corr = tl.exp(m - mn)
        l = l * corr + tl.sum(p, 1)
        acc = acc * corr[:, None] + tl.dot(p, v.to(tl.float32), input_precision="ieee")
        m = mn
    base = (b * H + qh) * S + s
    tl.store(acc_ptr + base[:, None] * D + d[None, :], acc, mask=gm[:, None])
    tl.store(ml_ptr + base * 2, m, mask=gm)
    tl.store(ml_ptr + base * 2 + 1, l, mask=gm)


def attn_decode(q, kc, vc, block_tables, ctx_lens, block_size: int, max_ctx: int, scale: float,
                splits: int = 0, block_n: int = 32, num_warps: int = 4) -> torch.Tensor:
    B, H, D = q.shape
    KVH = kc.shape[1]
    G = H // KVH
    if splits <= 0:  # cùng luật với bản CUDA (choose_splits)
        base = B * KVH
        splits = 1 if base >= 224 or max_ctx <= 256 else max(1, min(-(-224 // base),
                                                                    -(-max_ctx // 256), 32))
    chunk = -(-max_ctx // splits)
    acc = torch.empty(B, H, splits, D, device=q.device, dtype=torch.float32)
    ml = torch.empty(B, H, splits, 2, device=q.device, dtype=torch.float32)
    _decode[(B, KVH, splits)](q.contiguous(), kc, vc, block_tables, ctx_lens, acc, ml, scale, H,
                              KVH, block_tables.shape[1], chunk, BS=block_size, G=G,
                              GP=max(16, triton.next_power_of_2(G)), D=D, BLOCK_N=block_n,
                              S=splits, num_warps=num_warps)
    m, l = ml[..., 0], ml[..., 1]
    M = m.max(-1, keepdim=True).values
    w = torch.exp(m - M).nan_to_num(0.0)
    out = (acc * w[..., None]).sum(2) / (l * w).sum(-1, keepdim=True)
    return out.to(q.dtype)
