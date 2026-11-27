"""Bộ tải open-loop qua HTTP (khối 7): bắn vào server thật, stream SSE, đo phía client.

uv run python -m bench.http_load --url http://127.0.0.1:8000 --rate 4 --n 64 --seed 0

Cùng lịch Poisson và cùng dạng prompt với bench/loadgen.py (open-loop: thời điểm gửi cố định
trước, không chờ request trước — tránh coordinated omission). TTFT/ITL đo từ lúc gửi tới lúc nhận
chunk có nội dung. 429 được đếm riêng (không thử lại), vì đó là tín hiệu cho gateway.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np

from bench.env import env_info, gpu_snapshot
from bench.loadgen import TOPICS
from bench.summarize import summarize


def schedule(n: int, rate: float, seed: int, out_lo: int, out_hi: int):
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / rate, size=n)
    offs = np.cumsum(gaps) - gaps[0]
    out = []
    for i in range(n):
        topic = TOPICS[int(rng.integers(len(TOPICS)))]
        words = int(rng.integers(5, 60))
        text = f"Write about {topic}. " + " ".join(["Please be detailed."] * (words // 3))
        out.append((float(offs[i]), text, int(rng.integers(out_lo, out_hi + 1))))
    return out


async def one(c: httpx.AsyncClient, url: str, model: str, i: int, off: float, text: str,
              mt: int, t0: float, recs: list, rejected: list):
    await asyncio.sleep(max(0.0, t0 + off - time.perf_counter()))
    sent = time.perf_counter()
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": mt,
            "stream": True, "ignore_eos": True, "temperature": 0}
    times = []
    async with c.stream("POST", url + "/v1/chat/completions", json=body) as r:
        if r.status_code == 429:
            rejected.append({"id": i, "retry_after": r.headers.get("retry-after")})
            return
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])
            if ch["choices"] and ch["choices"][0]["delta"].get("content"):
                times.append(time.perf_counter())
    if times:
        recs.append({"id": i, "arrival": off, "prompt_len": len(text), "output_len": len(times),
                     "queue": 0.0, "ttft": times[0] - sent,
                     "token_times": [x - t0 for x in times], "e2e": times[-1] - sent,
                     "finish_reason": "length", "preemptions": 0, "max_tokens": mt})


async def run(a) -> dict:
    sched = schedule(a.n, a.rate, a.seed, a.out_lo, a.out_hi)
    recs, rejected = [], []
    lim = httpx.Limits(max_connections=a.n + 8)
    async with httpx.AsyncClient(timeout=600, limits=lim) as c:
        t0 = time.perf_counter() + 0.2
        await asyncio.gather(*(one(c, a.url, a.model, i, off, text, mt, t0, recs, rejected)
                               for i, (off, text, mt) in enumerate(sched)))
    recs.sort(key=lambda x: x["id"])
    return {"summary": summarize(recs, a.slo_ttft, a.slo_tpot), "rejected_429": len(rejected),
            "records": recs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-lo", type=int, default=32)
    ap.add_argument("--out-hi", type=int, default=128)
    ap.add_argument("--slo-ttft", type=float, default=1.0)
    ap.add_argument("--slo-tpot", type=float, default=0.1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    res = {"config": vars(a), "env": env_info(), "gpu_before": gpu_snapshot()}
    res.update(asyncio.run(run(a)))
    res["gpu_after"] = gpu_snapshot()
    name = f"http-r{a.rate:g}-n{a.n}-s{a.seed}{a.tag}"
    raw = Path("results/raw")
    raw.mkdir(parents=True, exist_ok=True)
    res_records = res.pop("records")
    res["tokens_received"] = sum(r["output_len"] for r in res_records)
    res["tokens_requested_completed"] = sum(r["max_tokens"] for r in res_records)
    (raw / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res_records))
    Path(f"results/{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    s = res["summary"]
    toks = sum(r["output_len"] for r in res_records)
    want = sum(r["max_tokens"] for r in res_records)
    print(f"token nhận / yêu cầu: {toks}/{want} (engine khác có thể dừng sớm ở EOS)")
    print(f"{s['throughput_tok_s']:.1f} tok/s, TTFT p50/p99 {s['ttft']['p50']:.3f}/"
          f"{s['ttft']['p99']:.3f} s, TPOT p50/p99 {s['tpot']['p50'] * 1e3:.1f}/"
          f"{s['tpot']['p99'] * 1e3:.1f} ms, 429: {res['rejected_429']}")


if __name__ == "__main__":
    main()
