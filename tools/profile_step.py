"""“Giải thích từng ms của một request” (cổng Q1): phân rã thời gian một bước prefill và một
bước decode theo nhóm kernel, và tách thời gian GPU bận khỏi chi phí host.

uv run python -m tools.profile_step     → results/step_breakdown.json

Cách đo: torch.profiler (CUPTI) cho thời gian từng kernel; đồng hồ tường (perf_counter, có
synchronize) cho cả bước. host_overhead = tường − tổng thời gian kernel (xấp xỉ: CPU dựng
AttnMeta, gọi ~400 kernel qua Python, sample() đồng bộ, không có kernel nào chồng lấp).
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from bench.env import env_info, gpu_snapshot
from engine.engine import EngineConfig, LLMEngine
from engine.sampling import SamplingParams

GROUPS = [("gemv (linear tự viết)", ("v3_splitk", "v1_warp", "gemv")),
          ("attention (SDPA)", ("fmha", "attention", "flash")),  # trước cuBLAS: fmha_cutlass*
          ("cuBLAS gemm", ("gemm", "s884", "sgemm", "cutlass")),
          ("rmsnorm (tự viết)", ("rmsnorm",)),
          ("gom/ghi KV (index, scatter)", ("index", "scatter", "gather")),
          ("softmax/sampling", ("softmax", "argmax", "topk", "sort", "multinomial", "reduce")),
          ("elementwise (rope, silu, mul, add, cast)", ("elementwise", "vectorized", "unrolled",
                                                        "cat", "copy", "fill", "silu", "mul"))]


def group_of(name: str) -> str:
    n = name.lower()
    for g, keys in GROUPS:
        if any(k in n for k in keys):
            return g
    return "khác"


def measure(eng: LLMEngine, prompts: list[list[int]], decode_steps: int) -> dict:
    sp = SamplingParams(max_tokens=decode_steps + 2, ignore_eos=True)
    for p in prompts:
        eng.add_request(p, sp)
    out = {}
    for phase in ("prefill", "decode"):
        if phase == "decode":
            walls = []
            for _ in range(decode_steps):  # tới giữa chuỗi; đo tường KHÔNG có profiler
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                eng.step()
                torch.cuda.synchronize()
                walls.append((time.perf_counter() - t0) * 1e3)
            walls = sorted(walls[-32:])
            out["decode_wall_no_profiler_ms"] = [round(walls[len(walls) // 2], 3),
                                                 round(walls[0], 3), round(walls[-1], 3)]
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            t0 = time.perf_counter()
            eng.step()
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) * 1e3
        by = defaultdict(float)
        n_kernels = 0
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                by[group_of(e.name)] += e.device_time / 1e3  # µs → ms
                n_kernels += 1
        gpu = sum(by.values())
        out[phase] = {"wall_ms": round(wall, 3), "gpu_kernel_ms": round(gpu, 3),
                      "host_overhead_ms": round(wall - gpu, 3), "n_kernels": n_kernels,
                      "by_group_ms": {k: round(v, 3) for k, v in sorted(by.items(),
                                                                         key=lambda kv: -kv[1])}}
    while eng.has_work():
        eng.step()
    return out


def main() -> None:
    eng = LLMEngine(EngineConfig(max_batch=16))
    tk = eng.tokenizer
    prompt = tk.encode_chat([{"role": "user", "content": "Explain how a GPU executes a warp."}])
    t = time.perf_counter()
    while time.perf_counter() - t < 1.5:
        eng.generate([prompt], SamplingParams(max_tokens=8))
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "prompt_len": len(prompt)}
    for b in (1, 8):
        r = measure(eng, [prompt] * b, decode_steps=64)
        res[f"batch{b}"] = r
        print(f"batch {b} decode tường không profiler (median,min,max): "
              f"{r['decode_wall_no_profiler_ms']} ms")
        for ph, v in r.items():
            if ph == "decode_wall_no_profiler_ms":
                continue
            print(f"batch {b} {ph}: tường {v['wall_ms']} ms, kernel {v['gpu_kernel_ms']} ms, "
                  f"host {v['host_overhead_ms']} ms, {v['n_kernels']} kernel")
            for g, ms in v["by_group_ms"].items():
                print(f"    {g:<45} {ms:8.3f} ms")
    res["gpu_after"] = gpu_snapshot()
    Path("results/step_breakdown.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
