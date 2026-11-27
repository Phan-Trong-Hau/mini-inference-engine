"""Tóm tắt kết quả loadgen: p50/p90/p99 của TTFT, TPOT, ITL, queue time; throughput; goodput.

uv run python -m bench.summarize results/raw/loadgen-...-rep0.jsonl [--slo-ttft 1 --slo-tpot 0.1]

Định nghĩa (SPEC.md mục 6):
- TTFT  = thời điểm token đầu − arrival (theo lịch)
- TPOT  = (token cuối − token đầu) / (số token − 1), mỗi request một giá trị
- ITL   = khoảng cách giữa hai token liên tiếp, gộp mọi request (lấy cả phân phối)
- queue = lần đầu được xếp vào batch − arrival
- throughput = tổng token output / (token cuối cùng − arrival đầu tiên)
- goodput = như throughput nhưng chỉ tính request đạt SLO (TTFT ≤ X và TPOT ≤ Y)
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def pct(xs) -> dict:
    a = np.asarray(xs, dtype=float)
    if a.size == 0:
        return {"p50": float("nan"), "p90": float("nan"), "p99": float("nan"), "mean": float("nan")}
    p50, p90, p99 = np.percentile(a, [50, 90, 99])
    return {"p50": float(p50), "p90": float(p90), "p99": float(p99), "mean": float(a.mean())}


def summarize(recs: list[dict], slo_ttft: float = 1.0, slo_tpot: float = 0.1) -> dict:
    tpot, itl = [], []
    good_tok = good_req = 0
    for r in recs:
        tt = r["token_times"]
        t = (tt[-1] - tt[0]) / (len(tt) - 1) if len(tt) > 1 else 0.0
        tpot.append(t)
        itl += list(np.diff(tt))
        if r["ttft"] <= slo_ttft and t <= slo_tpot:
            good_req += 1
            good_tok += r["output_len"]
    start = min(r["arrival"] for r in recs)
    end = max(r["token_times"][-1] for r in recs)
    dur = end - start
    total = sum(r["output_len"] for r in recs)
    return {
        "n": len(recs), "duration_s": dur, "output_tokens": total,
        "throughput_tok_s": total / dur, "goodput_tok_s": good_tok / dur,
        "goodput_req_frac": good_req / len(recs),
        "ttft": pct([r["ttft"] for r in recs]), "tpot": pct(tpot), "itl": pct(itl),
        "queue": pct([r["queue"] for r in recs]), "e2e": pct([r["e2e"] for r in recs]),
        "preemptions": sum(r.get("preemptions", 0) for r in recs),
        "slo": {"ttft_s": slo_ttft, "tpot_s": slo_tpot},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--slo-ttft", type=float, default=1.0)
    ap.add_argument("--slo-tpot", type=float, default=0.1)
    a = ap.parse_args()
    with open(a.jsonl) as f:
        recs = [json.loads(line) for line in f]
    print(json.dumps(summarize(recs, a.slo_ttft, a.slo_tpot), indent=1))


if __name__ == "__main__":
    main()
