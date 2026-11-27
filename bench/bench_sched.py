"""Khối 16: prefix cache, chunked prefill, chính sách lập lịch — đo dưới tải open-loop.

uv run python -m bench.bench_sched --exp prefix|chunked|policy   → results/sched-<exp>.json

prefix : 32 request, 2 req/s, system prompt chung ~900 token + câu hỏi riêng (trùng ≥ 80%),
         32 token output; cache tắt/bật → TTFT, số token prefill thật sự tính.
chunked: 8 luồng "chat" ngắn (256 token output) + cứ ~1,5 s một prompt dài 3 000 token chen vào;
         chunked tắt/bật (ngân sách 256 / 512 token/bước) → ITL/TPOT p99 của luồng ngắn.
policy : client "heavy" 10 req/s + client "light" 1 req/s (quá tải ~1,6×); fcfs / priority (light
         ưu tiên) / fair → goodput theo SLO (TTFT ≤ 1 s, TPOT ≤ 0,1 s) tổng và theo client.
Cùng lịch đến (seed), cùng prompt, ignore_eos cho mọi biến thể. Lặp `--repeats`, báo trung vị.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from bench.env import env_info, gpu_snapshot
from bench.summarize import summarize
from engine.engine import EngineConfig, LLMEngine
from engine.sampling import SamplingParams

SYS = ("You are a meticulous assistant for a GPU systems team. Follow the style guide: answer "
       "in short paragraphs, cite measured numbers, never guess. ")


@dataclass
class Req:
    idx: int
    offset: float
    prompt: list[int]
    max_tokens: int
    client: str = ""
    priority: int = 0
    extra: dict = field(default_factory=dict)


def drive(eng: LLMEngine, reqs: list[Req]) -> list[dict]:
    t0 = time.perf_counter()
    pending = sorted(reqs, key=lambda r: r.offset)
    live, recs = {}, []
    while pending or live:
        now = time.perf_counter()
        while pending and t0 + pending[0].offset <= now:
            r = pending.pop(0)
            s = eng.add_request(r.prompt, SamplingParams(max_tokens=r.max_tokens, ignore_eos=True),
                                req_id=str(r.idx), priority=r.priority, client=r.client)
            s.arrival = t0 + r.offset
            live[r.idx] = (r, s)
        if not eng.has_work():
            if pending:
                time.sleep(max(0.0, t0 + pending[0].offset - time.perf_counter()))
            continue
        for o in eng.step():
            if o.finished:
                r, s = live.pop(int(o.seq.req_id))
                tt = s.token_times
                recs.append({"id": r.idx, "client": r.client, "arrival": r.offset,
                             "prompt_len": len(r.prompt), "output_len": len(tt),
                             "queue": s.first_scheduled - s.arrival, "ttft": tt[0] - s.arrival,
                             "token_times": [x - t0 for x in tt],
                             "e2e": time.perf_counter() - s.arrival,
                             "cached_tokens": s.cached_tokens, **r.extra})
    return sorted(recs, key=lambda x: x["id"])


def poisson(rng, rate, n):
    g = rng.exponential(1.0 / rate, size=n)
    return list(np.cumsum(g) - g[0])


def wl_prefix(tok, seed):
    rng = np.random.default_rng(seed)
    system = SYS * 30  # ~900 token
    out = []
    for i, t in enumerate(poisson(rng, 2.0, 32)):
        q = f"Question {i}: explain item {int(rng.integers(1000))} " + "in detail " * int(
            rng.integers(10, 30))
        ids = tok.encode_chat([{"role": "system", "content": system},
                               {"role": "user", "content": q}])
        out.append(Req(i, t, ids, 32))
    return out


def wl_chunked(tok, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(8):
        ids = tok.encode_chat([{"role": "user", "content": f"Tell a long story number {i}."}])
        out.append(Req(i, 0.05 * i, ids, 256, extra={"kind": "chat"}))
    t = 1.0
    j = 100
    while t < 12:
        long = tok.encode("Background document. " * 800)[:3000]
        out.append(Req(j, t, long, 8, extra={"kind": "long"}))
        t += float(rng.exponential(1.5))
        j += 1
    return out


def wl_policy(tok, seed):
    rng = np.random.default_rng(seed)
    out, i = [], 0
    for client, rate, n in (("heavy", 10.0, 120), ("light", 1.0, 12)):
        for t in poisson(rng, rate, n):
            ids = tok.encode_chat([{"role": "user", "content": f"{client} request {i}: "
                                    + "describe caching " * int(rng.integers(20, 120))}])
            out.append(Req(i, t, ids, int(rng.integers(64, 160)), client=client,
                           priority=0 if client == "light" else 1))
            i += 1
    return out


def med(runs, key):
    return float(np.median([r[key] for r in runs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["prefix", "chunked", "policy"], required=True)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    variants = {
        "prefix": {"off": {}, "on": {"enable_prefix_cache": True}},
        "chunked": {"off": {}, "chunk256": {"chunked_prefill": True, "max_batched_tokens": 256},
                    "chunk512": {"chunked_prefill": True, "max_batched_tokens": 512}},
        "policy": {p: {"policy": p} for p in ("fcfs", "priority", "fair")},
    }[a.exp]
    wl = {"prefix": wl_prefix, "chunked": wl_chunked, "policy": wl_policy}[a.exp]
    res = {"exp": a.exp, "env": env_info(), "gpu_before": gpu_snapshot(), "variants": {}}
    model = None
    for name, kw in variants.items():
        eng = LLMEngine(EngineConfig(max_batch=32, **kw), model=model)
        model = eng.model
        reqs = wl(eng.tokenizer, 0)
        eng.generate([reqs[0].prompt[:50]], SamplingParams(max_tokens=8))  # khởi động
        runs = []
        for _ in range(a.repeats):
            if eng.prefix_cache is not None:
                eng.prefix_cache.clear()  # mỗi lượt bắt đầu cache lạnh
            pf0 = eng.stats["prefill_tokens"]
            recs = drive(eng, reqs)
            groups = {"all": recs}
            if a.exp == "chunked":
                groups = {"chat": [r for r in recs if r["kind"] == "chat"],
                          "long": [r for r in recs if r["kind"] == "long"]}
            if a.exp == "policy":
                groups.update({c: [r for r in recs if r["client"] == c]
                               for c in ("heavy", "light")})
            summ = {g: summarize(v) for g, v in groups.items()}
            summ["prefill_tokens_computed"] = eng.stats["prefill_tokens"] - pf0
            runs.append(summ)
        res["variants"][name] = {"config": kw, "runs": runs}
        r0 = runs[len(runs) // 2]
        brief = {g: {"ttft_p50": round(v["ttft"]["p50"], 3), "ttft_p99": round(v["ttft"]["p99"], 3),
                     "tpot_p99": round(v["tpot"]["p99"], 4), "itl_p99": round(v["itl"]["p99"], 4),
                     "goodput_req": round(v["goodput_req_frac"], 3),
                     "goodput_tok_s": round(v["goodput_tok_s"], 1)}
                 for g, v in r0.items() if isinstance(v, dict)}
        print(name, brief, "prefill_tok", r0["prefill_tokens_computed"], flush=True)
        del eng
        gc.collect()  # graph + KV của engine cũ nằm trong chu trình tham chiếu
        torch.cuda.empty_cache()
    res["gpu_after"] = gpu_snapshot()
    Path(f"results/sched-{a.exp}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
