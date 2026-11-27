"""Điểm chuyển GEMV ↔ GEMM theo số hàng M (khối 9, tuần 18 buổi 3).

uv run python -m bench.gemm_crossover     → results/gemm_crossover.json

Với mỗi lớp của 0.5B và M = 1…256: thời gian của (a) GEMV nhóm 8 (đọc W ⌈M/8⌉ lần, cách
engine làm ở Q1 cho M ≤ 64), (b) GEMM v3 (fp32), (c) GEMM v5 (HFMA2), (d) cuBLAS fp16. Cộng theo
một layer (q,k,v,o,gate,up,down) để ra ngưỡng GEMV_MAX_M cho engine.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from bench.bench_gemm import timeit
from bench.env import env_info, gpu_snapshot
from engine import ops

LAYER = [("q", 896, 896), ("k", 128, 896), ("v", 128, 896), ("o", 896, 896),
         ("gate", 4864, 896), ("up", 4864, 896), ("down", 896, 4864)]
MS = [1, 8, 16, 24, 32, 40, 48, 64, 96, 128, 192, 256]


def gemv_chunks(x, w):
    m = x.shape[0]
    if m <= 8:
        return ops.gemv(x, w)
    return torch.cat([ops.gemv(x[i:i + 8], w) for i in range(0, m, 8)])


def main():
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "rows": []}
    ws = {n: torch.randn(nn, k, device="cuda", dtype=torch.float16) / k ** 0.5
          for n, nn, k in LAYER}
    for m in MS:
        tot = {"gemv8": 0.0, "gemm_v3": 0.0, "gemm_v5": 0.0, "cublas_fp16": 0.0}
        for name, _, k in LAYER:
            x = torch.randn(m, k, device="cuda", dtype=torch.float16)
            w = ws[name]
            fs = {"gemv8": lambda x=x, w=w: gemv_chunks(x, w),
                  "gemm_v3": lambda x=x, w=w: ops.gemm(x, w, None, 3),
                  "gemm_v5": lambda x=x, w=w: ops.gemm(x, w, None, 5),
                  "cublas_fp16": lambda x=x, w=w: F.linear(x, w)}
            for v, f in fs.items():
                tot[v] += timeit(f, reps=5)[0]
        best = min(tot, key=tot.get)
        res["rows"].append({"M": m, "layer_us": {k: round(v, 1) for k, v in tot.items()},
                            "best": best})
        print(f"M={m:<4}", "  ".join(f"{k} {v:8.1f}" for k, v in tot.items()), "→", best,
              flush=True)
    res["gpu_after"] = gpu_snapshot()
    Path("results/gemm_crossover.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
