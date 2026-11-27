"""GEMV fp16: GB/s theo shape và batch, so với cuBLAS (F.linear fp16). Khối 6.

uv run python -m bench.bench_gemv     → results/gemv.json

Chống L2 (1 MiB) làm đẹp số: mỗi lần gọi dùng một BẢN SAO trọng số khác, xoay vòng qua đủ bản
sao để tổng ≥ 16 MiB — nên mỗi lần gọi đều phải đọc W từ DRAM, như trong decode thật (24 layer
× 7 ma trận, không ma trận nào còn trong L2 khi tới lượt).
GB/s = (N·K + M·K + M·N)·2 byte / thời gian; % trần chia cho 188,5 GB/s đo ở khối 2.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench.env import env_info, gpu_snapshot
from engine import ops

DRAM = json.loads(Path("results/roofline.json").read_text())["ceilings"]["dram_GBps"]
SHAPES = {"q/o_proj": (896, 896), "k/v_proj": (128, 896), "gate/up": (4864, 896),
          "down": (896, 4864), "lm_head": (151936, 896)}


def timeit(fns, reps=7, inner=None) -> list[float]:
    """fns: danh sách hàm (mỗi hàm một bản sao W); gọi xoay vòng. Trả [median, min, max] µs."""
    inner = inner or max(len(fns), 20)
    t = time.perf_counter()
    i = 0
    while time.perf_counter() - t < 1.0:
        fns[i % len(fns)]()
        i += 1
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for j in range(inner):
            fns[j % len(fns)]()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / inner)
    out.sort()
    return [round(out[len(out) // 2], 2), round(out[0], 2), round(out[-1], 2)]


def main() -> None:
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "dram_ceiling_GBps": DRAM, "rows": []}
    for name, (n, k) in SHAPES.items():
        copies = max(1, (16 << 20) // (n * k * 2))
        ws = [torch.randn(n, k, device="cuda", dtype=torch.float16) / k ** 0.5
              for _ in range(copies)]
        for m in (1, 2, 4, 8):
            x = torch.randn(m, k, device="cuda", dtype=torch.float16)
            nbytes = (n * k + m * k + m * n) * 2
            variants = {"cublas_fp16": lambda w, x=x: F.linear(x, w),
                        "gemv_v3": lambda w, x=x: ops.gemv(x, w, None, 3)}
            if m == 1:
                variants.update({"gemv_v0_naive": lambda w, x=x: ops.gemv(x, w, None, 0),
                                 "gemv_v1_warp": lambda w, x=x: ops.gemv(x, w, None, 1),
                                 "gemv_v2_vec": lambda w, x=x: ops.gemv(x, w, None, 2)})
                if n == 128:
                    for s in (1, 2, 4):
                        variants[f"gemv_v3_splitk{s}"] = (
                            lambda w, x=x, s=s: ops.gemv(x, w, None, 3, s))
            if m == 1 and n <= 4864:
                wts = [w.t().contiguous() for w in ws]
                us = timeit([lambda wt=wt, x=x: ops.gemv_colmajor(x, wt) for wt in wts])
                res["rows"].append(_row(name, n, k, m, "colmajor_thread_per_col", us, nbytes))
                del wts
            for vname, f in variants.items():
                if vname == "gemv_v0_naive" and n > 4864:
                    continue  # quá chậm cho lm_head
                us = timeit([lambda w=w, f=f: f(w) for w in ws])
                res["rows"].append(_row(name, n, k, m, vname, us, nbytes))
        del ws
        torch.cuda.empty_cache()
    res["gpu_after"] = gpu_snapshot()
    Path("results/gemv.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for r in res["rows"]:
        print(f"{r['layer']:>9} M={r['M']} {r['variant']:>24} {r['us'][0]:>9.2f} µs "
              f"{r['GBps']:>7.1f} GB/s {r['pct_dram']:>5.1f}%")
    print(res["gpu_before"], res["gpu_after"], sep="\n")


def _row(name, n, k, m, variant, us, nbytes):
    gbs = nbytes / (us[0] * 1e-6) / 1e9
    return {"layer": name, "N": n, "K": k, "M": m, "variant": variant, "us": us,
            "GBps": round(gbs, 1), "pct_dram": round(100 * gbs / DRAM, 1)}


if __name__ == "__main__":
    main()
