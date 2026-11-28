"""Throttle nhiệt (khối 22, tuần 47 buổi 2): tốc độ theo nhiệt độ / xung nhịp khi chạy liên tục.

uv run python -m tools.thermal --minutes 15 --batch 16 --out results/thermal.json

Chạy liên tục các đợt continuous batching (B chuỗi × 128 token, ignore_eos) trong `--minutes`,
mỗi đợt ghi tok/s cùng ảnh chụp nvidia-smi (nhiệt độ, xung SM, công suất, lý do throttle).
Kết quả: bảng tok/s theo dải nhiệt độ + hệ số tương quan tok/s ~ xung SM.
Lý do throttle là bitmask của NVML: 0x1 GPU idle, 0x4 SW power cap, 0x20 SW thermal, 0x40 HW
thermal (slowdown), 0x80 HW power brake.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bench.env import env_info, gpu_snapshot
from bench.throughput import TOPICS
from engine.engine import EngineConfig, LLMEngine
from engine.sampling import SamplingParams


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="results/thermal.json")
    a = ap.parse_args()
    eng = LLMEngine(EngineConfig(model="Qwen/Qwen2.5-0.5B-Instruct", max_batch=a.batch))
    tk = eng.tokenizer
    prompts = [tk.encode_chat([{"role": "user", "content":
               f"Write a detailed explanation of {TOPICS[i % len(TOPICS)]} (#{i})."}])
               for i in range(a.batch)]
    sp = SamplingParams(max_tokens=128, ignore_eos=True)
    rows = []
    t_end = time.time() + a.minutes * 60
    t0 = time.time()
    while time.time() < t_end:
        g0 = gpu_snapshot()
        torch.cuda.synchronize()
        s = time.perf_counter()
        seqs = eng.generate(prompts, sp)
        torch.cuda.synchronize()
        dt = time.perf_counter() - s
        g1 = gpu_snapshot()
        rows.append({"t": time.time() - t0, "tok_s": sum(len(q.output_ids) for q in seqs) / dt,
                     "temp_c": float(g1["temperature.gpu"]), "sm_mhz": float(g1["clocks.sm"]),
                     "power_w": float(g1["power.draw"]),
                     "throttle": g1["clocks_throttle_reasons.active"],
                     "temp_before": float(g0["temperature.gpu"])})
    tok = np.array([r["tok_s"] for r in rows])
    clk = np.array([r["sm_mhz"] for r in rows])
    temp = np.array([r["temp_c"] for r in rows])
    bands = {}
    for lo in range(int(temp.min()) // 5 * 5, int(temp.max()) + 5, 5):
        m = (temp >= lo) & (temp < lo + 5)
        if m.any():
            bands[f"{lo}-{lo + 4}"] = {"n": int(m.sum()), "tok_s": float(np.median(tok[m])),
                                       "sm_mhz": float(np.median(clk[m]))}
    first, last = rows[: max(1, len(rows) // 10)], rows[-max(1, len(rows) // 10):]
    res = {"config": vars(a), "env": env_info(), "rows": rows, "bands": bands,
           "corr_tok_clock": float(np.corrcoef(tok, clk)[0, 1]) if len(rows) > 2 else None,
           "first_10pct": {"tok_s": float(np.median([r["tok_s"] for r in first])),
                           "temp_c": float(np.median([r["temp_c"] for r in first])),
                           "sm_mhz": float(np.median([r["sm_mhz"] for r in first]))},
           "last_10pct": {"tok_s": float(np.median([r["tok_s"] for r in last])),
                          "temp_c": float(np.median([r["temp_c"] for r in last])),
                          "sm_mhz": float(np.median([r["sm_mhz"] for r in last]))},
           "throttle_reasons_seen": sorted({r["throttle"] for r in rows})}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "env")}, indent=1,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
