"""Sampling trên GPU (khối 15): kernel và bước decode, so với bản Python từng chuỗi.

uv run python -m bench.bench_sampling     → results/sampling.json

1. Kernel: B hàng × V = 151 936, các cấu hình greedy / temperature / top-k / top-p; so với
   `engine.sampling.sample` gọi lần lượt từng hàng (đúng cách engine Q2 làm, mỗi hàng một `int()`
   = một lần đồng bộ). Đo đồng hồ tường gồm cả đồng bộ (đó là chi phí thật cho bước).
2. Bước decode trong engine (CUDA Graph) với temperature 0,8 / top_p 0,9: bật/tắt GPU sampler.
3. Chép bộ nhớ: H2D 5 mảng tham số + D2H B token, pinned vs pageable.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from bench.env import env_info, gpu_snapshot
from engine import ops
from engine.sampling import SamplingParams, sample

V = 151936
CFGS = {"greedy": (0.0, 0, 1.0), "temp0.8": (0.8, 0, 1.0), "top_k50": (0.8, 50, 1.0),
        "top_p0.9": (0.8, 0, 0.9), "top_k50+top_p0.9": (0.8, 50, 0.9)}


def wall(fn, reps=30) -> list[float]:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e6)
    ts.sort()
    return [round(ts[len(ts) // 2], 1), round(ts[0], 1), round(ts[-1], 1)]


def kernel_rows():
    rows = []
    g = torch.Generator(device="cuda").manual_seed(0)
    for B in (1, 8, 32):
        x = torch.randn(B, V, device="cuda", generator=g) * 3
        for name, (t, k, p) in CFGS.items():
            dt = torch.full((B,), t, device="cuda")
            dk = torch.full((B,), k, dtype=torch.int32, device="cuda")
            dp = torch.full((B,), p, device="cuda")
            ds = torch.arange(B, device="cuda")
            do = torch.zeros(B, dtype=torch.long, device="cuda")
            gpu = wall(lambda: ops.sample_tokens(x, dt, dk, dp, ds, do).tolist())
            sp = SamplingParams(temperature=t, top_k=k, top_p=p)
            gens = [torch.Generator(device="cuda").manual_seed(i) for i in range(B)]
            py = wall(lambda: [sample(x[i], sp, gens[i]) for i in range(B)], reps=10)
            rows.append({"B": B, "cfg": name, "gpu_kernel_us": gpu, "python_per_row_us": py,
                         "speedup": round(py[0] / gpu[0], 1)})
            print(rows[-1], flush=True)
    return rows


def engine_rows():
    from bench.step_time import med
    from engine.engine import EngineConfig, LLMEngine

    out = []
    for gpu_s in (False, True):
        eng = LLMEngine(EngineConfig(max_batch=32, use_gpu_sampling=gpu_s))
        p = eng.tokenizer.encode("hello " * 200)[:200]
        for B in (1, 16):
            per = []
            for _ in range(5):
                seqs = [eng.add_request(list(p), SamplingParams(
                    max_tokens=60, temperature=0.8, top_p=0.9, seed=i, ignore_eos=True))
                    for i in range(B)]
                for _ in range(9):
                    eng.step()
                ts = []
                for _ in range(40):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    eng.step()
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t) * 1e3)
                for s in seqs:
                    eng.abort(s)
                while eng.has_work():
                    eng.step()
                per.append(sorted(ts)[len(ts) // 2])
            out.append({"gpu_sampling": gpu_s, "B": B, "step_ms": med(per)})
            print(out[-1], flush=True)
        del eng
        torch.cuda.empty_cache()
    return out


def copy_rows():
    out = []
    for B in (1, 32):
        for pinned in (False, True):
            hs = [torch.zeros(B, dtype=torch.float32, pin_memory=pinned) for _ in range(5)]
            ds = [torch.empty(B, device="cuda") for _ in range(5)]
            tok = torch.zeros(B, dtype=torch.long, device="cuda")
            hout = torch.zeros(B, dtype=torch.long, pin_memory=pinned)

            def f():
                for h, d in zip(hs, ds):
                    d.copy_(h, non_blocking=True)
                hout.copy_(tok, non_blocking=True)
                torch.cuda.synchronize()
            out.append({"B": B, "pinned": pinned, "h2d5_d2h1_us": wall(f, 200)})
            print(out[-1], flush=True)
    return out


def main():
    res = {"env": env_info(), "gpu_before": gpu_snapshot()}
    res["kernel"] = kernel_rows()
    res["copies"] = copy_rows()
    res["engine_decode"] = engine_rows()
    res["gpu_after"] = gpu_snapshot()
    Path("results/sampling.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
