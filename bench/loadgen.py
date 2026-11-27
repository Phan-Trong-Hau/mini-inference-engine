"""Bộ tải open-loop, chạy engine trong cùng tiến trình (khối 3; khối 7 thêm đích HTTP).

uv run python -m bench.loadgen --mode continuous --rate 4 --n 48 --seed 0 --repeats 5

Open-loop: thời điểm đến của request lấy từ phân phối Poisson (khoảng cách mũ) theo seed, cố
định TRƯỚC khi chạy, không phụ thuộc engine nhanh hay chậm. Mốc "arrival" của request là thời
điểm theo lịch, không phải lúc driver kịp đưa vào engine; nếu driver đang bận một bước forward
khi request tới, thời gian chờ đó được tính vào queue time/TTFT. Đó là cách tránh
"coordinated omission" (Gil Tene): bộ tải closed-loop chờ request trước xong mới gửi request
sau, nên khi hệ thống chậm nó tự gửi ít đi và giấu mất phần đuôi độ trễ.

Ba chế độ, cùng lịch đến, cùng prompt, cùng số token output (ignore_eos):
- sequential: max_batch = 1, từng request một.
- static: batch cố định ≤ B; chờ cả batch xong mới nhận batch sau; mọi chuỗi trong batch sinh
  bằng chuỗi dài nhất (padding output) và chỉ được trả khi cả batch xong.
- continuous: continuous batching của engine (khối 5 đo chính thức).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.env import env_info, gpu_snapshot
from bench.summarize import summarize
from engine.engine import EngineConfig, LLMEngine
from engine.sampling import SamplingParams

TOPICS = ["GPU memory", "KV cache", "Vietnam history", "photosynthesis", "TCP congestion control",
          "the Roman empire", "sorting algorithms", "black holes", "pho noodle soup",
          "the Mekong delta", "transformers", "compilers"]


@dataclass
class Req:
    idx: int
    offset: float  # giây kể từ đầu, theo lịch Poisson
    prompt: list[int]
    max_tokens: int


def make_workload(eng: LLMEngine, n: int, rate: float, seed: int, out_lo: int, out_hi: int
                  ) -> list[Req]:
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0 / rate, size=n)
    offsets = np.cumsum(gaps) - gaps[0]  # request đầu tới ở t = 0
    reqs = []
    for i in range(n):
        topic = TOPICS[int(rng.integers(len(TOPICS)))]
        words = int(rng.integers(5, 60))
        text = f"Write about {topic}. " + " ".join(["Please be detailed."] * (words // 3))
        ids = eng.tokenizer.encode_chat([{"role": "user", "content": text}])
        reqs.append(Req(i, float(offsets[i]), ids, int(rng.integers(out_lo, out_hi + 1))))
    return reqs


def run_once(eng: LLMEngine, reqs: list[Req], mode: str, static_batch: int) -> list[dict]:
    t0 = time.perf_counter()
    pending = list(reqs)
    live: dict[int, tuple[Req, object]] = {}
    records: list[dict] = []
    batch_end_wait: list[int] = []  # static: id chuỗi đang chờ cả batch xong

    def admit(r: Req, max_tokens: int):
        sp = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
        s = eng.add_request(r.prompt, sp, req_id=str(r.idx))
        s.arrival = t0 + r.offset  # mốc theo lịch, không phải lúc thêm vào
        live[r.idx] = (r, s)

    def record(r: Req, s, finish: float):
        tt = s.token_times[: r.max_tokens]  # static: bỏ phần token đệm
        records.append({
            "id": r.idx, "arrival": r.offset, "prompt_len": len(r.prompt),
            "output_len": len(tt), "queue": s.first_scheduled - s.arrival,
            "ttft": tt[0] - s.arrival, "token_times": [x - t0 for x in tt],
            "e2e": finish - s.arrival, "finish_reason": s.finish_reason,
            "preemptions": s.num_preemptions,
        })

    while pending or live:
        now = time.perf_counter()
        arrived = [r for r in pending if t0 + r.offset <= now]
        if mode == "static":
            if not live and arrived:
                group = arrived[:static_batch]
                longest = max(r.max_tokens for r in group)
                for r in group:
                    pending.remove(r)
                    admit(r, longest)
                    batch_end_wait.append(r.idx)
        else:
            for r in arrived:
                pending.remove(r)
                admit(r, r.max_tokens)
        if not eng.has_work():
            if pending:
                time.sleep(max(0.0, t0 + pending[0].offset - time.perf_counter()))
            continue
        for o in eng.step():
            if o.finished and mode != "static":
                r, s = live.pop(int(o.seq.req_id))
                record(r, s, time.perf_counter())
        if mode == "static" and not eng.has_work():
            end = time.perf_counter()
            for i in batch_end_wait:
                r, s = live.pop(i)
                record(r, s, end)
            batch_end_wait.clear()
    records.sort(key=lambda x: x["id"])
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--mode", choices=["sequential", "static", "continuous"], default="continuous")
    ap.add_argument("--rate", type=float, default=4.0, help="request/giây (Poisson)")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-lo", type=int, default=32)
    ap.add_argument("--out-hi", type=int, default=128)
    ap.add_argument("--static-batch", type=int, default=8)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--slo-ttft", type=float, default=1.0)
    ap.add_argument("--slo-tpot", type=float, default=0.1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    mb = 1 if a.mode == "sequential" else (a.static_batch if a.mode == "static" else a.max_batch)
    eng = LLMEngine(EngineConfig(model=a.model, max_batch=mb))
    reqs = make_workload(eng, a.n, a.rate, a.seed, a.out_lo, a.out_hi)
    # khởi động ≥1 s: xung GPU lên P0, cấp phát của PyTorch ổn định
    t = time.perf_counter()
    while time.perf_counter() - t < 1.5:
        eng.generate([reqs[0].prompt], SamplingParams(max_tokens=16, ignore_eos=True))
    name = f"loadgen-{a.mode}-r{a.rate:g}-n{a.n}-s{a.seed}{a.tag}"
    raw = Path("results/raw")
    raw.mkdir(parents=True, exist_ok=True)
    res = {"config": vars(a), "engine": {"max_batch": mb, "num_blocks": eng.kv.allocator.num_blocks,
                                         "block_size": eng.ec.block_size},
           "env": env_info(), "gpu_before": gpu_snapshot(), "runs": []}
    for k in range(a.repeats):
        recs = run_once(eng, reqs, a.mode, a.static_batch)
        with open(raw / f"{name}-rep{k}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        sm = summarize(recs, a.slo_ttft, a.slo_tpot)
        res["runs"].append(sm)
        print(f"lần {k}: {sm['throughput_tok_s']:.1f} tok/s, TTFT p50/p99 "
              f"{sm['ttft']['p50']:.3f}/{sm['ttft']['p99']:.3f} s, TPOT p50/p99 "
              f"{sm['tpot']['p50'] * 1e3:.1f}/{sm['tpot']['p99'] * 1e3:.1f} ms", flush=True)
    res["gpu_after"] = gpu_snapshot()
    res["median"] = _median_of_runs(res["runs"])
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res["median"], indent=1))


def _median_of_runs(runs: list[dict]) -> dict:
    """Trung vị [min, max] qua các lần lặp cho mỗi số tóm tắt."""
    def walk(key_path):
        vals = []
        for r in runs:
            v = r
            for k in key_path:
                v = v[k]
            vals.append(v)
        vals.sort()
        return [vals[len(vals) // 2], vals[0], vals[-1]]

    out: dict = {}
    for k, v in runs[0].items():
        if isinstance(v, dict):
            out[k] = {kk: walk((k, kk)) for kk in v}
        elif isinstance(v, (int, float)):
            out[k] = walk((k,))
    return out


if __name__ == "__main__":
    main()
