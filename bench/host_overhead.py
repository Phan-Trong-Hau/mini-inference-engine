"""Chi phí host mỗi bước decode (khối 17): CPU tốn bao nhiêu, GPU ngồi chờ bao nhiêu.

uv run python -m bench.host_overhead [--quant int4] [--tag x]   → results/host_overhead{tag}.json

Bước decode của engine là ĐỒNG BỘ: CPU lập lịch → dựng đầu vào → phát graph → chờ GPU (lấy
token) → xử lý kết quả. Trong lúc CPU làm phần trước và sau, GPU rảnh. Đo:
- wall: đồng hồ tường một `eng.step()` (decode thuần, CUDA Graph).
- gpu: thời gian GPU của đúng graph đó, đo bằng cudaEvent khi phát lại liên tiếp (không host).
- host lộ ra = wall − gpu  (phần GPU phải chờ CPU).
- và từng pha CPU: _schedule, graphs.run (dựng đầu vào + phát), _sample_all (gồm chờ GPU),
  phần còn lại của step (giải mã token, kiểm dừng).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from bench.env import env_info, gpu_snapshot
from engine.config import model_dir
from engine.engine import EngineConfig, LLMEngine
from engine.model import Qwen2
from engine.sampling import SamplingParams


def wrap(obj, name, acc):
    f = getattr(obj, name)

    def w(*a, **k):
        t = time.perf_counter()
        r = f(*a, **k)
        acc[name] = acc.get(name, 0.0) + time.perf_counter() - t
        return r
    setattr(obj, name, w)
    return f


def measure(eng, B, ctx=300, steps=60):
    # ctx 300 → 380 nằm trọn trong bucket 512: không ghi graph mới giữa vùng đo (bản đầu đo
    # 200 → 270, vượt bucket 256 → một lần ghi graph ~100 ms bị tính thành "chi phí host")
    p = eng.tokenizer.encode("hello " * ctx)[:ctx]
    seqs = [eng.add_request(list(p), SamplingParams(max_tokens=steps + 20, ignore_eos=True))
            for _ in range(B)]
    for _ in range(10):
        eng.step()
    acc: dict[str, float] = {}
    origs = [wrap(eng, "_schedule", acc), wrap(eng.graphs, "run", acc),
             wrap(eng, "_sample_all", acc)]
    walls = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        eng.step()
        walls.append(time.perf_counter() - t)
    eng._schedule, eng.graphs.run, eng._sample_all = origs
    # GPU của graph đang dùng: phát lại liên tiếp, đo bằng event
    from engine.graphs import BATCH_BUCKETS, CTX_BUCKETS, bucket

    g = eng.graphs.graphs[(bucket(B, BATCH_BUCKETS), bucket(ctx + steps + 10, CTX_BUCKETS))]
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(20):
        g.graph.replay()
    b.record()
    b.synchronize()
    gpu = a.elapsed_time(b) / 20
    for s in seqs:
        eng.abort(s)
    while eng.has_work():
        eng.step()
    wall = sum(walls) / len(walls) * 1e3  # trung bình: cùng cách tính với các pha
    ph = {k: round(v / steps * 1e3, 3) for k, v in acc.items()}
    ph["rest_of_step"] = round(wall - sum(ph.values()), 3)
    return {"B": B, "wall_ms": round(wall, 3), "gpu_graph_ms": round(gpu, 3),
            "host_exposed_ms": round(wall - gpu, 3),
            "gpu_busy_frac": round(gpu / wall, 3), "phases_ms": ph}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="", help="int4 / int8 (khối 14)")
    ap.add_argument("--batches", default="1,8,32")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-host-cpp", action="store_true")
    a = ap.parse_args()
    name = "Qwen/Qwen2.5-0.5B-Instruct"
    model = None
    if a.quant:
        model = Qwen2.load_quantized(model_dir(name), 8 if a.quant == "int8" else 4, head_bits=8)
    eng = LLMEngine(EngineConfig(model=name, max_batch=32, host_cpp=not a.no_host_cpp),
                    model=model)
    eng.generate([eng.tokenizer.encode("warm")] * 32, SamplingParams(max_tokens=16))
    res = {"quant": a.quant or "fp16", "env": env_info(), "gpu_before": gpu_snapshot(), "rows": []}
    for B in [int(x) for x in a.batches.split(",")]:
        r = measure(eng, B)
        res["rows"].append(r)
        print(r, flush=True)
    res["gpu_after"] = gpu_snapshot()
    Path(f"results/host_overhead{a.tag}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
