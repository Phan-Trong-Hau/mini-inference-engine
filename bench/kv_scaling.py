"""Thời gian mỗi bước theo độ dài: không cache (O(n) mỗi bước → O(n²) tổng) vs KV cache.

uv run python -m bench.kv_scaling --steps 256
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from bench.env import env_info, gpu_snapshot
from engine.config import DEFAULT_MODEL, model_dir
from engine.model import Qwen2
from engine.reference import generate_kvcache, generate_nocache
from engine.sampling import SamplingParams


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="results/kv_scaling.json")
    a = ap.parse_args()
    model = Qwen2.load(model_dir(a.model), "cuda", torch.float16)
    ids = list(range(1000, 1032))  # prompt 32 token cố định
    sp = SamplingParams(max_tokens=a.steps, ignore_eos=True)
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "prompt_len": len(ids)}
    generate_kvcache(model, ids, 16, sp)  # khởi động
    for name, fn in (("kvcache", generate_kvcache), ("nocache", generate_nocache)):
        runs = []
        for _ in range(a.repeats):
            t: list[float] = []
            fn(model, ids, a.steps, SamplingParams(max_tokens=a.steps, ignore_eos=True), t)
            runs.append(t)
        # trung vị theo từng bước qua các lần lặp
        per_step = [statistics.median(r[i] for r in runs) * 1e3 for i in range(a.steps)]
        totals = sorted(sum(r) for r in runs)
        res[name] = {"step_ms": [round(x, 3) for x in per_step],
                     "total_s": [round(totals[len(totals) // 2], 3), round(totals[0], 3),
                                 round(totals[-1], 3)]}
        marks = [1, 32, 64, 128, a.steps - 1]
        print(name, {m: round(per_step[m], 2) for m in marks if m < a.steps},
              "tổng (median,min,max) s:", res[name]["total_s"])
    res["gpu_after"] = gpu_snapshot()
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
