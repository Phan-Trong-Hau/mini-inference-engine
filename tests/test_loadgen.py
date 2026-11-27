"""Bộ tải: cùng seed → cùng lịch gửi; summarize tính đúng trên dữ liệu tay."""

import itertools

import pytest

from bench.loadgen import make_workload, run_once
from bench.summarize import summarize


def test_same_seed_same_schedule(make_engine):
    e = make_engine()
    a = make_workload(e, 20, 3.0, seed=7, out_lo=4, out_hi=8)
    b = make_workload(e, 20, 3.0, seed=7, out_lo=4, out_hi=8)
    c = make_workload(e, 20, 3.0, seed=8, out_lo=4, out_hi=8)
    key = lambda w: [(r.offset, r.prompt, r.max_tokens) for r in w]
    assert key(a) == key(b) and key(a) != key(c)
    gaps = [y.offset - x.offset for x, y in itertools.pairwise(a)]
    assert all(g >= 0 for g in gaps) and a[0].offset == 0


def test_summarize_by_hand():
    recs = [
        {"arrival": 0.0, "ttft": 0.5, "queue": 0.1, "e2e": 1.0, "output_len": 3,
         "token_times": [0.5, 0.7, 0.9]},
        {"arrival": 1.0, "ttft": 2.0, "queue": 1.5, "e2e": 3.0, "output_len": 2,
         "token_times": [3.0, 4.0]},
    ]
    s = summarize(recs, slo_ttft=1.0, slo_tpot=0.5)
    assert s["output_tokens"] == 5 and s["duration_s"] == pytest.approx(4.0)
    assert s["throughput_tok_s"] == pytest.approx(5 / 4)
    assert s["goodput_tok_s"] == pytest.approx(3 / 4)  # chỉ request 1 đạt SLO
    assert s["tpot"]["p50"] == pytest.approx((0.2 + 1.0) / 2)


@pytest.mark.parametrize("mode", ["sequential", "static", "continuous"])
def test_run_once_modes_produce_all_tokens(make_engine, mode):
    e = make_engine(max_batch=1 if mode == "sequential" else 4)
    reqs = make_workload(e, 4, 50.0, seed=1, out_lo=3, out_hi=6)
    recs = run_once(e, reqs, mode, static_batch=4)
    assert [r["output_len"] for r in recs] == [r.max_tokens for r in reqs]
    assert all(r["ttft"] >= 0 and r["queue"] >= 0 for r in recs)
    assert e.kv.allocator.num_free == e.kv.allocator.num_blocks
