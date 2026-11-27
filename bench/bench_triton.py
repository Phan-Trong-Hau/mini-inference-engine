"""CUDA tự viết so với Triton (khối 12) → results/triton.json

uv run python -m bench.bench_triton

- softmax, RMSNorm: GB/s (đọc + ghi tối thiểu) theo shape, % trần 188,5.
- decode attention: GB/s như bench_attn (xoay vòng pool), Triton với lưới tham số
  (BLOCK_N × num_warps — “autotune” làm tay để ghi lại TỪNG cấu hình, không chỉ cái thắng).
- PTX: số dòng, có nạp vector (ld.global.v4 / .v2) không, số thanh ghi khai báo.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch

from bench.bench_attn import BS, KVH, pools, table
from bench.bench_gemm import timeit
from bench.env import env_info, gpu_snapshot
from engine import ops
from kernels_triton import decode_attn as tda
from kernels_triton import rmsnorm as trn
from kernels_triton import softmax as tsm

DRAM = json.loads(Path("results/roofline.json").read_text())["ceilings"]["dram_GBps"]


def row(rows, kind, shape, variant, us, nbytes, **kw):
    gbs = nbytes / (us[0] * 1e-6) / 1e9
    rows.append({"kind": kind, "shape": shape, "variant": variant, "us": us, "GBps": round(gbs, 1),
                 "pct_dram": round(100 * gbs / DRAM, 1), **kw})
    print(rows[-1], flush=True)


def ptx_info(compiled) -> dict:
    ptx = compiled.asm["ptx"]
    return {"ptx_lines": ptx.count("\n"), "ld_global_v4": len(re.findall(r"ld\.global\S*\.v4", ptx)),
            "ld_global_v2": len(re.findall(r"ld\.global\S*\.v2", ptx)),
            "n_regs": getattr(compiled, "n_regs", None), "n_spills": getattr(compiled, "n_spills",
                                                                              None)}


def main():
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "rows": [], "ptx": {}}
    rows = res["rows"]
    for shape in [(1, 896), (4096, 896), (4096, 4096), (64, 151936)]:
        x = torch.randn(*shape, device="cuda", dtype=torch.float16)
        w = torch.randn(shape[1], device="cuda", dtype=torch.float16)
        nb = 2 * x.numel() * 2
        for name, f in [("cuda", lambda x=x: ops.softmax(x, False)), ("triton", lambda x=x: tsm.softmax(x)),
                        ("torch", lambda x=x: torch.softmax(x, -1))]:
            row(rows, "softmax", list(shape), name, timeit(f, reps=5), nb)
        for name, f in [("cuda", lambda x=x, w=w: ops.rmsnorm(x, w, 1e-6)),
                        ("triton", lambda x=x, w=w: trn.rmsnorm(x, w, 1e-6))]:
            row(rows, "rmsnorm", list(shape), name, timeit(f, reps=5), nb)
    for B, ctx in [(1, 4096), (8, 1024), (32, 1024), (32, 4096)]:
        bt = table(B, ctx)
        ps = pools(bt.numel() * BS, max(1, min(8, (64 << 20) // (bt.numel() * BS * KVH * 64 * 4))))
        q = torch.randn(B, 14, 64, device="cuda", dtype=torch.float16)
        cl = torch.full((B,), ctx, dtype=torch.int32, device="cuda")
        nb = B * (2 * ctx * KVH * 64 * 2 + 2 * 14 * 64 * 2)
        sc = 1 / math.sqrt(64)
        it = iter(range(10**9))
        us = timeit(lambda: ops.attn_decode(q, *ps[next(it) % len(ps)], bt, cl, BS, ctx, sc, 0),
                    reps=5)
        row(rows, "decode_attn", [B, ctx], "cuda", us, nb)
        for bn in (16, 32, 64):
            for nw in (2, 4, 8):
                it = iter(range(10**9))
                try:
                    us = timeit(lambda bn=bn, nw=nw: tda.attn_decode(
                        q, *ps[next(it) % len(ps)], bt, cl, BS, ctx, sc, 0, bn, nw), reps=5)
                except Exception as e:  # noqa: BLE001 — ghi lại cấu hình không chạy được
                    rows.append({"kind": "decode_attn", "shape": [B, ctx],
                                 "variant": f"triton_bn{bn}_w{nw}", "error": str(e)[:200]})
                    continue
                row(rows, "decode_attn", [B, ctx], f"triton_bn{bn}_w{nw}", us, nb)
        ps = None
        torch.cuda.empty_cache()
    # PTX của Triton (kernel đã biên dịch nằm trong cache của hàm jit)
    for name, fn in [("softmax", tsm._softmax), ("rmsnorm", trn._rmsnorm), ("decode", tda._decode)]:
        for dev_cache in fn.device_caches.values():
            for k, comp in list(dev_cache[0].items())[:1]:
                res["ptx"][name] = ptx_info(comp)
    res["gpu_after"] = gpu_snapshot()
    Path("results/triton.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res["ptx"], indent=1))


if __name__ == "__main__":
    main()
