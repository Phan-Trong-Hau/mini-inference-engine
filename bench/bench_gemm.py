"""GEMM fp16 (khối 8): GFLOP/s theo shape prefill × phiên bản, so với cuBLAS.

uv run python -m bench.bench_gemm [--quick]     → results/gemm.json

Đường so sánh (ADR-0004: hiệu chỉnh mục tiêu “≥70% cuBLAS fp16”):
- cublas_fp16      : F.linear fp16 (HMMA chậm trên TU117 — mốc cũ, vô nghĩa làm mục tiêu)
- cublas_fp32      : F.linear trên bản fp32 của x, W (SGEMM, đường tốt nhất cuBLAS có trên máy
                     này cho phép tính fp32; KHÔNG tính thời gian đổi kiểu) — mốc mục tiêu mới
- cublas_fp32_tf   : như trên + đổi kiểu fp16→fp32 mỗi lần gọi (cái engine thật phải trả)
GFLOP/s = 2·M·N·K / thời gian; % trần chia 3 156 GFLOP/s (FFMA đo ở khối 2).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench.env import env_info, gpu_snapshot
from engine import ops

ROOF = json.loads(Path("results/roofline.json").read_text())["ceilings"]
FP32 = ROOF["fp32_GFLOPS"]
# (tên, N, K) của 0.5B; M = số token prefill
LAYERS = [("q/o_proj", 896, 896), ("k/v_proj", 128, 896), ("gate/up", 4864, 896),
          ("down", 896, 4864)]
MS = [64, 128, 256, 512, 1024, 2048]


def timeit(f, reps=7, min_inner=5) -> list[float]:
    # khởi động có đồng bộ mỗi lần: nếu không, CPU xếp hàng hàng nghìn launch của kernel chậm
    # (v0 ~100 ms) trong 0,3 s và GPU phải chạy hết backlog đó (lỗi thật đã gặp: treo 20 phút)
    t = time.perf_counter()
    while time.perf_counter() - t < 0.3:
        f()
        torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    f()
    b.record()
    b.synchronize()
    one = a.elapsed_time(b)
    inner = max(min_inner, int(20 / max(one, 1e-3)))  # ~20 ms mỗi lần đo
    out = []
    for _ in range(reps):
        a.record()
        for _ in range(inner):
            f()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / inner)
    out.sort()
    return [round(out[len(out) // 2], 2), round(out[0], 2), round(out[-1], 2)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/gemm.json")
    a = ap.parse_args()
    ms = [128, 512] if a.quick else MS
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "fp32_ceiling_GFLOPs": FP32,
           "rows": []}
    for name, n, k in LAYERS:
        w = torch.randn(n, k, device="cuda", dtype=torch.float16) / k ** 0.5
        w32 = w.float()
        for m in ms:
            x = torch.randn(m, k, device="cuda", dtype=torch.float16)
            x32 = x.float()
            flop = 2 * m * n * k
            var = {"cublas_fp16": lambda x=x, w=w: F.linear(x, w),
                   "cublas_fp32": lambda x32=x32, w32=w32: F.linear(x32, w32),
                   "cublas_fp32_tf": lambda x=x, w32=w32: F.linear(x.float(), w32).half()}
            for v in range(6):
                if v == 0 and m > 512:
                    continue  # quá chậm
                var[f"gemm_v{v}"] = lambda v=v, x=x, w=w: ops.gemm(x, w, None, v)
            if m in (128, 512):
                for t in (1, 2):
                    var[f"gemm_v4_tile{64 * t}"] = lambda t=t, x=x, w=w: ops.gemm(x, w, None, 4, t)
            for vn, f in var.items():
                us = timeit(f)
                g = flop / (us[0] * 1e-6) / 1e9
                res["rows"].append({"layer": name, "M": m, "N": n, "K": k, "variant": vn,
                                    "us": us, "GFLOPs": round(g, 1),
                                    "pct_fp32": round(100 * g / FP32, 1)})
                print(f"{name:>9} M={m:<5} {vn:>16} {us[0]:>10.1f} µs {g:>8.1f} GFLOP/s "
                      f"{100 * g / FP32:>5.1f}%", flush=True)
    res["gpu_after"] = gpu_snapshot()
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(res["gpu_before"], res["gpu_after"], sep="\n")


if __name__ == "__main__":
    main()
