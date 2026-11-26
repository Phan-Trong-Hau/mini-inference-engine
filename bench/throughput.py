"""Đo offline: chạy tuần tự (batch 1) so với continuous batching trên GPU.

python -m bench.throughput --n 32 --max-tokens 128
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import torch

from engine.engine import EngineConfig, LLMEngine
from engine.sampling import SamplingParams

TOPICS = ["GPU memory", "KV cache", "Vietnam history", "photosynthesis", "TCP congestion control",
          "the Roman empire", "sorting algorithms", "black holes"]


def gpu_info() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,power.draw",
             "--format=csv,noheader"], text=True).strip()
    except Exception as e:  # noqa: BLE001
        out = f"n/a ({e})"
    return {"nvidia_smi": out, "torch": torch.__version__, "host": platform.node()}


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "uncommitted"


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
    return {"seconds": round(dt, 3), "output_tokens": out, "tokens_per_s": round(out / dt, 1),
            "mean_tpot_ms": round(1000 * sum(tpot) / len(tpot), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", default="results/throughput.json")
    a = ap.parse_args()
    eng = LLMEngine(EngineConfig(model=a.model, max_batch=a.n))
    tk = eng.tokenizer
    prompts = [tk.encode(tk.render_chat([{"role": "user", "content":
               f"Write a detailed explanation of {TOPICS[i % len(TOPICS)]} (#{i})."}]))
               for i in range(a.n)]
    sp = SamplingParams(max_tokens=a.max_tokens, ignore_eos=True)
    eng.generate(prompts[:2], SamplingParams(max_tokens=8))  # khởi động
    res = {"model": a.model, "n": a.n, "max_tokens": a.max_tokens, "commit": commit(),
           "num_blocks": eng.kv.allocator.num_blocks, "gpu_before": gpu_info()}
    res["sequential"] = run(eng, prompts, sp, batch=False)
    res["continuous_batching"] = run(eng, prompts, sp, batch=True)
    res["speedup"] = round(res["continuous_batching"]["tokens_per_s"]
                           / res["sequential"]["tokens_per_s"], 2)
    res["gpu_after"] = gpu_info()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
