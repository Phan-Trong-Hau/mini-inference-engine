"""Hai bản sinh token tham chiếu, một chuỗi, để thấy KV cache làm gì (khối 3, tuần 5).

- `generate_nocache`: mỗi bước chạy lại forward trên TOÀN BỘ chuỗi (prompt + đã sinh).
  Bước thứ t xử lý n+t token → tổng O(n²) phép attention và O(n) lần đọc trọng số cho mỗi token.
- `generate_kvcache`: KV cache **liền mạch** (một tensor [max_len, kv_heads, head_dim] mỗi layer).
  Prefill chạy cả prompt một lần và ghi K/V; mỗi bước decode chỉ chạy 1 token mới, đọc lại K/V cũ.

Cả hai dùng chung `Qwen2.forward`; "liền mạch" ở đây = block table một block duy nhất dài
max_len, nên slot của vị trí p chính là p.
"""

from __future__ import annotations

import torch

from engine.model import AttnMeta, Qwen2
from engine.sampling import SamplingParams, sample


def _fresh_cache(model: Qwen2, max_len: int):
    c = model.cfg
    shape = (max_len, c.num_kv_heads, c.head_dim)
    k = [torch.zeros(shape, dtype=model.dtype, device=model.device) for _ in range(c.num_layers)]
    return k, [torch.zeros_like(t) for t in k]


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def generate_nocache(model: Qwen2, ids: list[int], max_tokens: int,
                     params: SamplingParams | None = None, timings: list[float] | None = None
                     ) -> list[int]:
    import time

    params = params or SamplingParams(max_tokens=max_tokens)
    dev, out = model.device, []
    for _ in range(max_tokens):
        t0 = time.perf_counter()
        seq = ids + out
        n = len(seq)
        k, v = _fresh_cache(model, n)  # bỏ cache mỗi bước: tính lại hết
        meta = AttnMeta.build([(n, n, [0])], n, dev)
        logits = model.forward(torch.tensor(seq, device=dev), torch.arange(n, device=dev),
                               meta, k, v)
        tok = sample(logits[0], params, None)
        _sync(dev)
        if timings is not None:
            timings.append(time.perf_counter() - t0)
        out.append(tok)
        if tok in model.cfg.eos_token_ids:
            break
    return out


def generate_kvcache(model: Qwen2, ids: list[int], max_tokens: int,
                     params: SamplingParams | None = None, timings: list[float] | None = None
                     ) -> list[int]:
    import time

    params = params or SamplingParams(max_tokens=max_tokens)
    dev = model.device
    max_len = len(ids) + max_tokens
    k, v = _fresh_cache(model, max_len)
    out: list[int] = []
    new, start = list(ids), 0  # prefill: cả prompt; decode: 1 token
    for _ in range(max_tokens):
        t0 = time.perf_counter()
        ctx = start + len(new)
        meta = AttnMeta.build([(len(new), ctx, [0])], max_len, dev)
        logits = model.forward(torch.tensor(new, device=dev),
                               torch.arange(start, ctx, device=dev), meta, k, v)
        tok = sample(logits[0], params, None)
        _sync(dev)
        if timings is not None:
            timings.append(time.perf_counter() - t0)
        out.append(tok)
        if tok in model.cfg.eos_token_ids:
            break
        new, start = [tok], ctx  # vị trí RoPE của token mới = ctx (không phải 0!)
    return out
