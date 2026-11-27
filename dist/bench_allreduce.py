"""Đo ring / tree all-reduce trên CPU shared memory và khớp mô hình α–β.

uv run python -m dist.bench_allreduce            # → results/allreduce.json

α (chi phí cố định mỗi bước) đo bằng all-reduce 1 phần tử; β (giây/byte) khớp bình phương tối
thiểu trên các cỡ lớn. Lưu ý: "đường truyền" ở đây là bộ nhớ RAM chung + Barrier của
multiprocessing (α cỡ chục µs vì là semaphore giữa tiến trình), KHÔNG phải NVLink/PCIe.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from dist import comm as C
from dist.cost_model import ring_time, tree_time


def _worker(spec, rank, barrier, inputs, algo, reps, q):
    cm = C.Comm(spec, rank, barrier)
    try:
        x = inputs[rank]
        out = cm.all_reduce(x, algo)  # lần đầu: kiểm đúng
        steps = cm.steps
        times = []
        for _ in range(reps):
            barrier.wait()
            t0 = time.perf_counter()
            cm.all_reduce(x, algo)
            times.append(time.perf_counter() - t0)
        q.put((rank, out, steps, times))
    finally:
        cm.close()


def run(world: int, inputs: list[np.ndarray], algo: str, reps: int = 0):
    """Chạy all-reduce thật trên `world` tiến trình. Trả (kết quả từng rank, số bước, trung vị s)."""
    ctx = mp.get_context("spawn")
    n = max(1, inputs[0].size)
    shm, spec = C.create(world, n)
    try:
        b, q = ctx.Barrier(world), ctx.Queue()
        ps = [ctx.Process(target=_worker, args=(spec, r, b, inputs, algo, reps, q))
              for r in range(world)]
        for p in ps:
            p.start()
        got = {}
        for _ in range(world):
            r, out, steps, times = q.get(timeout=300)
            got[r] = (out, steps, times)
        for p in ps:
            p.join()
    finally:
        shm.close()
        shm.unlink()
    outs = [got[r][0] for r in range(world)]
    # thời gian một lần = rank chậm nhất của mỗi lượt
    t = float(np.median(np.max([got[r][2] for r in range(world)], axis=0))) if reps else 0.0
    return outs, got[0][1], t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="2,4")
    ap.add_argument("--reps", type=int, default=30)
    a = ap.parse_args()
    sizes = [1, 1 << 10, 1 << 14, 1 << 17, 1 << 20, 1 << 22]
    rows = []
    rng = np.random.default_rng(0)
    for world in map(int, a.worlds.split(",")):
        for n in sizes:
            xs = [rng.standard_normal(n).astype(np.float32) for _ in range(world)]
            ref = np.sum(xs, axis=0)
            for algo in ("ring", "tree"):
                outs, steps, t = run(world, xs, algo, a.reps)
                err = max(float(np.abs(o - ref).max()) for o in outs)
                rows.append({"world": world, "n": n, "bytes": 4 * n, "algo": algo,
                             "steps": steps, "time_s": t, "max_err": err})
                print(f"N={world} n={n:>8} {algo:4} {t * 1e6:10.1f} µs  bước {steps}  "
                      f"lỗi {err:.1e}")
    # khớp α, β theo từng (world, algo) — mô hình chỉ có nghĩa nếu khớp trên mọi cỡ
    fits = {}
    for world in map(int, a.worlds.split(",")):
        for algo in ("ring", "tree"):
            rs = [r for r in rows if r["world"] == world and r["algo"] == algo]
            f = ring_time if algo == "ring" else tree_time
            # t = α·f(0,N,1,0) + β·f(n,N,0,1) → hồi quy tuyến tính 2 hệ số
            X = np.array([[f(0, world, 1, 0), f(r["bytes"], world, 0, 1)] for r in rs])
            y = np.array([r["time_s"] for r in rs])
            (alpha, beta), *_ = np.linalg.lstsq(X, y, rcond=None)
            pred = X @ np.array([alpha, beta])
            fits[f"N{world}-{algo}"] = {"alpha_us": alpha * 1e6, "GB_s": 1 / beta / 1e9,
                                        "max_rel_err": float(np.max(np.abs(pred - y) / y))}
            print(f"N={world} {algo}: α={alpha * 1e6:.1f} µs, 1/β={1 / beta / 1e9:.2f} GB/s")
    Path("results/allreduce.json").write_text(json.dumps({"rows": rows, "fits": fits}, indent=1))


if __name__ == "__main__":
    main()
