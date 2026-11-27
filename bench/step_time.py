"""Thời gian một bước decode (theo batch) và một bước prefill (theo số token), khối 9+.

uv run python -m bench.step_time [--no-graphs] [--no-gemm] [--tag x]  → results/step_time{tag}.json

Decode: B chuỗi cùng ngữ cảnh ~ctx token, đo đồng hồ tường của `eng.step()` (có synchronize hai
đầu) qua 48 bước liên tiếp sau 8 bước khởi động; trung vị [min, max] của 5 lần lặp.
Prefill: một chuỗi M token (TTFT phần GPU, không hàng đợi), trung vị của 5 lần.
MBU decode = byte phải đọc mỗi bước (trọng số + KV của B chuỗi) / thời gian / 188,5 GB/s.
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

DRAM = json.loads(Path("results/roofline.json").read_text())["ceilings"]["dram_GBps"] * 1e9


def weight_bytes(eng) -> int:
    """Byte trọng số đọc mỗi bước decode: mọi tensor một lần (lm_head gắn với embedding là CÙNG
    tensor → đếm một lần; embedding chỉ tra B hàng nhưng lm_head đọc trọn 272 MB)."""
    # đếm theo STORAGE: sau khi gộp (khối 11), q/k/v là view vào qkv — data_ptr khác nhau nhưng
    # cùng vùng nhớ (lỗi đã gặp: MBU 101%)
    st = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
          for t in eng.model.w.values()}
    return sum(st.values())


def med(xs):
    xs = sorted(xs)
    return [round(xs[len(xs) // 2], 3), round(xs[0], 3), round(xs[-1], 3)]


def decode_case(eng, B: int, ctx: int, steps=48, reps=5) -> dict:
    tk = eng.tokenizer
    p = tk.encode("hello " * 4)
    p = (p * (ctx // len(p) + 1))[:ctx]
    per_rep = []
    for _ in range(reps):
        seqs = [eng.add_request(list(p), SamplingParams(max_tokens=steps + 10, ignore_eos=True))
                for _ in range(B)]
        eng.step()  # prefill
        for _ in range(8):
            eng.step()
        ts = []
        for _ in range(steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            eng.step()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        for s in seqs:
            eng.abort(s)
        while eng.has_work():
            eng.step()
        per_rep.append(sorted(ts)[len(ts) // 2])
    ms = med(per_rep)
    c = eng.cfg
    kv = 2 * c.num_layers * c.num_kv_heads * c.head_dim * 2 * (ctx + 20) * B
    wb = weight_bytes(eng)
    mbu = (wb + kv) / (ms[0] * 1e-3) / DRAM
    return {"B": B, "ctx": ctx, "step_ms": ms, "tok_s": round(B / ms[0] * 1e3, 1),
            "mbu": round(mbu, 3)}


def prefill_case(eng, M: int, reps=5) -> dict:
    p = eng.tokenizer.encode("hello " * M)[:M]
    ts = []
    for _ in range(reps + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        s = eng.add_request(list(p), SamplingParams(max_tokens=1))
        eng.step()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
        assert s.finish_reason is not None
    return {"M": M, "prefill_ms": med(ts[1:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--no-gemm", action="store_true")
    ap.add_argument("--no-attn", action="store_true", help="attention SDPA tham chiếu (≤ khối 10)")
    ap.add_argument("--no-fused", action="store_true", help="không kernel gộp (≤ khối 10)")
    ap.add_argument("--batches", default="1,8,16,32")
    ap.add_argument("--ctx", type=int, default=200)
    ap.add_argument("--prefill", default="128,512,1024,2048")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    eng = LLMEngine(EngineConfig(max_batch=32, use_cuda_graphs=not a.no_graphs,
                                 use_custom_gemm=not a.no_gemm, use_custom_attn=not a.no_attn,
                                 use_fused=not a.no_fused))
    t = time.perf_counter()
    while time.perf_counter() - t < 1.5:
        eng.generate([eng.tokenizer.encode("warm up")], SamplingParams(max_tokens=16))
    res = {"config": vars(a), "env": env_info(), "gpu_before": gpu_snapshot(),
           "decode": [], "prefill": []}
    for B in [int(x) for x in a.batches.split(",") if x]:
        r = decode_case(eng, B, a.ctx)
        res["decode"].append(r)
        print("decode", r, flush=True)
    for M in [int(x) for x in a.prefill.split(",") if x]:
        r = prefill_case(eng, M)
        res["prefill"].append(r)
        print("prefill", r, flush=True)
    res["gpu_after"] = gpu_snapshot()
    Path(f"results/step_time{a.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(res["gpu_before"], res["gpu_after"], sep="\n")


if __name__ == "__main__":
    main()
