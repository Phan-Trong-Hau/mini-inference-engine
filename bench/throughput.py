"""Đo offline: tuần tự (batch 1) so với continuous batching, cùng prompt, cùng số token output.

uv run python -m bench.throughput --n 16 --max-tokens 128 --repeats 5 [--no-custom-kernels]

Tuần tự và continuous batching dùng cùng engine, cùng prompt, `ignore_eos` nên hai bên sinh
đúng cùng số token (bẫy weeks/Q1.md: so hai bên khác số token output).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from bench.env import env_info, gpu_snapshot
from engine.engine import EngineConfig, LLMEngine
from engine.sampling import SamplingParams

TOPICS = ["GPU memory", "KV cache", "Vietnam history", "photosynthesis", "TCP congestion control",
          "the Roman empire", "sorting algorithms", "black holes"]


def run(eng: LLMEngine, prompts, sp, batch: bool) -> dict:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if batch:
        seqs = eng.generate(prompts, sp)
    else:
        seqs = [eng.generate([p], sp)[0] for p in prompts]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    out = sum(len(s.output_ids) for s in seqs)
    tpot = [(s.token_times[-1] - s.first_token_time) / (len(s.token_times) - 1)
            for s in seqs if len(s.token_times) > 1]
    return {"seconds": dt, "output_tokens": out, "tokens_per_s": out / dt,
            "mean_tpot_ms": 1000 * sum(tpot) / len(tpot)}


def med(rs: list[dict], k: str) -> list[float]:
    v = sorted(r[k] for r in rs)
    return [round(v[len(v) // 2], 2), round(v[0], 2), round(v[-1], 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--no-custom-kernels", action="store_true")
    ap.add_argument("--no-gemv", action="store_true", help="linear qua cuBLAS thay vì GEMV tự viết")
    ap.add_argument("--modes", default="sequential,continuous")
    ap.add_argument("--out", default="results/throughput.json")
    a = ap.parse_args()
    eng = LLMEngine(EngineConfig(model=a.model, max_batch=a.n,
                                 use_custom_kernels=not a.no_custom_kernels,
                                 use_custom_gemv=not a.no_gemv))
    tk = eng.tokenizer
    prompts = [tk.encode_chat([{"role": "user", "content":
               f"Write a detailed explanation of {TOPICS[i % len(TOPICS)]} (#{i})."}])
               for i in range(a.n)]
    sp = SamplingParams(max_tokens=a.max_tokens, ignore_eos=True)
    t = time.perf_counter()
    while time.perf_counter() - t < 1.5:  # khởi động: xung GPU lên P0
        eng.generate(prompts[:2], SamplingParams(max_tokens=8))
    res = {"config": vars(a), "custom_rmsnorm": eng.model.custom_rmsnorm,
           "custom_gemv": eng.model.custom_gemv,
           "num_blocks": eng.kv.allocator.num_blocks, "env": env_info(),
           "gpu_before": gpu_snapshot()}
    for mode in a.modes.split(","):
        rs = [run(eng, prompts, sp, batch=mode == "continuous") for _ in range(a.repeats)]
        res[mode] = {"runs": rs, "tokens_per_s": med(rs, "tokens_per_s"),
                     "mean_tpot_ms": med(rs, "mean_tpot_ms")}
        print(mode, res[mode]["tokens_per_s"], "tok/s; TPOT", res[mode]["mean_tpot_ms"], "ms",
              flush=True)
    if "sequential" in res and "continuous" in res:
        res["speedup"] = round(res["continuous"]["tokens_per_s"][0]
                               / res["sequential"]["tokens_per_s"][0], 2)
        print("speedup", res["speedup"])
    res["kv_waste"] = eng.kv_waste()
    res["preemptions"] = eng.stats["preemptions"]
    res["gpu_after"] = gpu_snapshot()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(res["gpu_before"], res["gpu_after"], sep="\n")


if __name__ == "__main__":
    main()
