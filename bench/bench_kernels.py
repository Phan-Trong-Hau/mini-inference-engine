"""Băng thông hiệu dụng của kernel tự viết so với PyTorch (khối 4).

uv run python -m bench.bench_kernels      → results/kernels_block4.json

GB/s = byte tối thiểu phải đọc + ghi / thời gian; % trần chia cho DRAM đo được 188,5 GB/s
(results/roofline.json). Shape nhỏ (một hàng 896) không thể đạt trần: thời gian bị chặn bởi
độ trễ launch — báo cả µs để thấy.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from bench.env import env_info, gpu_snapshot
from engine import ops
from engine.model import rms_norm

DRAM = json.loads(Path("results/roofline.json").read_text())["ceilings"]["dram_GBps"]


def timeit(f, reps=7, inner=20) -> list[float]:
    """Trung vị, min, max (ms) — khởi động ≥1 s cho xung GPU lên."""
    import time

    t = time.perf_counter()
    while time.perf_counter() - t < 1.0:
        f()
        torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(inner):
            f()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) / inner)
    out.sort()
    return [out[len(out) // 2], out[0], out[-1]]


def row(name, shape, nbytes, ms):
    gbs = nbytes / (ms[0] * 1e-3) / 1e9
    return {"kernel": name, "shape": list(shape), "us": [round(x * 1e3, 2) for x in ms],
            "GBps": round(gbs, 1), "pct_dram": round(100 * gbs / DRAM, 1)}


def main() -> None:
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "dram_ceiling_GBps": DRAM, "rows": []}
    rows = res["rows"]
    # reduction 256 MiB
    x = torch.rand(64 << 20, device="cuda")
    for v in range(5):
        rows.append(row(f"reduce_v{v}", x.shape, x.numel() * 4,
                        timeit(lambda v=v: ops.reduce_sum(x, v), inner=1 if v == 0 else 10)))
    rows.append(row("torch.sum", x.shape, x.numel() * 4, timeit(lambda: x.sum())))
    x = None  # giải phóng 256 MiB
    for shape in ((1, 896), (32, 896), (4096, 896), (16384, 4096)):
        h = torch.randn(shape, device="cuda", dtype=torch.float16)
        w = torch.randn(shape[-1], device="cuda", dtype=torch.float16)
        nb = 2 * h.numel() * 2 + w.numel() * 2
        rows.append(row("rmsnorm_cuda", shape, nb, timeit(lambda h=h, w=w: ops.rmsnorm(h, w, 1e-6))))
        rows.append(row("rmsnorm_torch_ref", shape, nb,
                        timeit(lambda h=h, w=w: rms_norm(h, w, 1e-6))))
    for shape in ((1, 151936), (8, 151936), (4096, 4096), (14 * 512, 512)):
        s = torch.randn(shape, device="cuda", dtype=torch.float16)
        nb = 2 * s.numel() * 2
        for online in (False, True):
            rows.append(row(f"softmax_cuda_{'online' if online else '3pass'}", shape, nb,
                            timeit(lambda s=s, o=online: ops.softmax(s, o))))
        rows.append(row("torch.softmax", shape, nb, timeit(lambda s=s: torch.softmax(s, -1))))
    res["gpu_after"] = gpu_snapshot()
    Path("results/kernels_block4.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for r in rows:
        print(f"{r['kernel']:>22} {r['shape']!s:>16}  {r['us'][0]:>9.2f} µs  "
              f"{r['GBps']:>7.1f} GB/s  {r['pct_dram']:>5.1f}%")
    print(res["gpu_before"], res["gpu_after"], sep="\n")


if __name__ == "__main__":
    main()
