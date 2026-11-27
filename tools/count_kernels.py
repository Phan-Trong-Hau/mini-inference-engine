"""Đếm kernel và thời gian GPU của MỘT bước decode (eager, không graph) theo cấu hình (khối 11).

uv run python -m tools.count_kernels [--no-attn] [--no-fused] [--batch 1]
"""

import argparse
import json
from collections import Counter

import torch
from torch.profiler import ProfilerActivity, profile

from engine.engine import EngineConfig, LLMEngine
from engine.sampling import SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--no-fused", action="store_true")
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    eng = LLMEngine(EngineConfig(max_batch=32, use_cuda_graphs=False, use_custom_attn=not a.no_attn,
                                 use_fused=not a.no_fused))
    p = eng.tokenizer.encode("hello " * 200)[:200]
    for _ in range(a.batch):
        eng.add_request(list(p), SamplingParams(max_tokens=40, ignore_eos=True))
    for _ in range(10):
        eng.step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        eng.step()
        torch.cuda.synchronize()
    ks = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    names = Counter(e.name.split("(")[0].split("<")[0][-40:] for e in ks)
    out = {"config": vars(a), "kernels": len(ks),
           "gpu_ms": round(sum(e.device_time for e in ks) / 1e3, 3),
           "top": names.most_common(12)}
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
