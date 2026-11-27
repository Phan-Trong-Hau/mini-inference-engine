"""Attention tự viết (khối 10): prefill theo độ dài, decode theo (batch, ngữ cảnh, split).

uv run python -m bench.bench_attn     → results/attn.json

Prefill (một chuỗi n token, H = 14, KVH = 2, D = 64 như Qwen 0.5B):
  - ours            : ops.attn_prefill đọc thẳng pool paged
  - sdpa_causal     : SDPA PyTorch trên K/V liền (is_causal=True) — trường hợp tốt nhất của SDPA
  - sdpa_engine     : như engine Q1: gom K/V theo slot + mask bool [n, n] rồi SDPA
  FLOP (causal, đếm phần cần thiết) = 2·2·H·D·n(n+1)/2.
Decode (B chuỗi × 1 query, ngữ cảnh ctx):
  - ours (split tự chọn), ours_s1 (không split), sdpa_engine (gom + mask)
  Byte tối thiểu = K+V của mọi chuỗi (2·ctx·KVH·D·2) + q + o. % trần chia 188,5 GB/s.
  Xoay vòng 8 pool KV (như 8 layer) để K/V không nằm sẵn trong L2.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from bench.bench_gemm import timeit
from bench.env import env_info, gpu_snapshot
from engine import ops

DRAM = json.loads(Path("results/roofline.json").read_text())["ceilings"]["dram_GBps"]
H, KVH, D, BS = 14, 2, 64, 16


def pools(n_slots, copies):
    return [(torch.randn(n_slots, KVH, D, device="cuda", dtype=torch.float16),
             torch.randn(n_slots, KVH, D, device="cuda", dtype=torch.float16))
            for _ in range(copies)]


def table(B, ctx):
    nb = -(-ctx // BS)
    perm = torch.randperm(B * nb, device="cuda").to(torch.int32)
    return perm.view(B, nb)


def slots_of(bt, ctx):
    pos = torch.arange(ctx, device="cuda")
    return bt[:, pos // BS].long() * BS + pos % BS  # [B, ctx]


def peak_extra(f):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    f()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def bench_prefill(rows):
    for n in (128, 256, 512, 1024, 2048, 4096):
        bt = table(1, n)
        kc, vc = pools(bt.numel() * BS, 1)[0]
        q = torch.randn(n, H, D, device="cuda", dtype=torch.float16)
        cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
        cl = torch.tensor([n], dtype=torch.int32, device="cuda")
        sl = slots_of(bt, n)[0]
        kk, vv = kc[sl].transpose(0, 1).unsqueeze(0), vc[sl].transpose(0, 1).unsqueeze(0)
        qq = q.transpose(0, 1).unsqueeze(0)
        sc = 1 / math.sqrt(D)
        fs = {"ours": lambda: ops.attn_prefill(q, kc, vc, cu, cl, bt, BS, n, sc),
              "sdpa_causal": lambda: F.scaled_dot_product_attention(qq, kk, vv, is_causal=True,
                                                                     enable_gqa=True)}

        def engine_style():
            k = kc[sl].transpose(0, 1).unsqueeze(0)
            v = vc[sl].transpose(0, 1).unsqueeze(0)
            mask = torch.ones(n, n, dtype=torch.bool, device="cuda").tril().view(1, 1, n, n)
            return F.scaled_dot_product_attention(qq, k, v, attn_mask=mask, enable_gqa=True)

        fs["sdpa_engine"] = engine_style
        flop = 4 * H * D * n * (n + 1) / 2
        for name, f in fs.items():
            us = timeit(f, reps=5)
            rows.append({"kind": "prefill", "n": n, "variant": name, "us": us,
                         "GFLOPs": round(flop / (us[0] * 1e-6) / 1e9, 1),
                         "extra_mem_MiB": round(peak_extra(f) / 2**20, 2)})
            print(rows[-1], flush=True)


def bench_decode(rows):
    for B in (1, 8, 32):
        for ctx in (256, 1024, 4096):
            bt = table(B, ctx)
            n_slots = bt.numel() * BS
            copies = max(1, min(8, (64 << 20) // (n_slots * KVH * D * 4)))
            ps = pools(n_slots, copies)
            q = torch.randn(B, H, D, device="cuda", dtype=torch.float16)
            cl = torch.full((B,), ctx, dtype=torch.int32, device="cuda")
            sc = 1 / math.sqrt(D)
            sl = slots_of(bt, ctx)
            mask = torch.ones(B, 1, 1, ctx, dtype=torch.bool, device="cuda")

            def eng(kc, vc):
                k = kc[sl].transpose(1, 2)
                v = vc[sl].transpose(1, 2)
                return F.scaled_dot_product_attention(q.view(B, H, 1, D), k, v, attn_mask=mask,
                                                      enable_gqa=True)

            variants = {"ours": lambda kc, vc: ops.attn_decode(q, kc, vc, bt, cl, BS, ctx, sc, 0),
                        "ours_s1": lambda kc, vc: ops.attn_decode(q, kc, vc, bt, cl, BS, ctx, sc,
                                                                  1),
                        "sdpa_engine": eng}
            nbytes = B * (2 * ctx * KVH * D * 2 + 2 * H * D * 2)
            for name, f in variants.items():
                it = iter(range(10**9))
                us = timeit(lambda f=f, it=it: f(*ps[next(it) % len(ps)]), reps=5)
                gbs = nbytes / (us[0] * 1e-6) / 1e9
                rows.append({"kind": "decode", "B": B, "ctx": ctx, "variant": name, "us": us,
                             "GBps": round(gbs, 1), "pct_dram": round(100 * gbs / DRAM, 1)})
                print(rows[-1], flush=True)
            ps = None  # trả VRAM trước cấu hình kế
            torch.cuda.empty_cache()


def main():
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "rows": []}
    bench_prefill(res["rows"])
    bench_decode(res["rows"])
    res["gpu_after"] = gpu_snapshot()
    Path("results/attn.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(res["gpu_before"], res["gpu_after"], sep="\n")


if __name__ == "__main__":
    main()
