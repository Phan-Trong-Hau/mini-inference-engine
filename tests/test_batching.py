"""Continuous batching, KV phân trang và preemption không được đổi kết quả."""

from engine.sampling import SamplingParams
from tests.conftest import PROMPTS


def ids(eng, p):
    return eng.tokenizer.encode(eng.tokenizer.render_chat([{"role": "user", "content": p}]))


def solo(make_engine, prompts, params):
    out = []
    for p in prompts:
        e = make_engine()
        out.append(e.generate([ids(e, p)], params)[0].output_ids)
    return out


def test_batched_equals_solo(make_engine):
    sp = SamplingParams(max_tokens=20)
    ref = solo(make_engine, PROMPTS, sp)
    e = make_engine()
    got = [s.output_ids for s in e.generate([ids(e, p) for p in PROMPTS], sp)]
    assert got == ref


def test_staggered_arrivals(make_engine):
    """Request đến giữa chừng (prefill trộn với decode trong cùng một bước)."""
    sp = SamplingParams(max_tokens=16)
    ref = solo(make_engine, PROMPTS, sp)
    e = make_engine()
    seqs = [e.add_request(ids(e, PROMPTS[0]), sp)]
    for p in PROMPTS[1:]:
        e.step()
        e.step()
        seqs.append(e.add_request(ids(e, p), sp))
    while e.has_work():
        e.step()
    assert [s.output_ids for s in seqs] == ref


def test_preemption_keeps_output(make_engine):
    sp = SamplingParams(max_tokens=40, ignore_eos=True)
    ref = solo(make_engine, PROMPTS, sp)
    e = make_engine(num_blocks=12)  # 192 token cho 4 chuỗi ~70 token → buộc preempt
    got = [s.output_ids for s in e.generate([ids(e, p) for p in PROMPTS], sp)]
    assert e.stats["preemptions"] > 0
    assert got == ref
    assert e.kv.allocator.num_free == 12


def test_seeded_sampling_reproducible(make_engine):
    sp = SamplingParams(max_tokens=12, temperature=0.8, top_p=0.9, seed=7)
    a = make_engine().generate([ids(make_engine(), PROMPTS[1])], sp)[0].output_ids
    e = make_engine()
    b = e.generate([ids(e, PROMPTS[1]), ids(e, PROMPTS[2])], [sp, SamplingParams(max_tokens=5)])
    assert b[0].output_ids == a


def test_abort_frees_blocks(make_engine):
    e = make_engine(num_blocks=64)
    s = e.add_request(ids(e, PROMPTS[0]), SamplingParams(max_tokens=50))
    e.step()
    e.abort(s)
    e.step()
    assert s.finish_reason == "abort" and e.kv.allocator.num_free == 64


def test_stop_string(make_engine):
    e = make_engine()
    sp = SamplingParams(max_tokens=30, stop=("3",), ignore_eos=True)
    (s,) = e.generate([e.tokenizer.encode("1 2 3 4 5")], sp)
    assert s.finish_reason == "stop" and "3" not in s.text
