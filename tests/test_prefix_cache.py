"""Khối 16: prefix cache (radix tree theo block), chunked prefill, chính sách lập lịch.

Điều phải đúng:
- Đếm tham chiếu: block chỉ về pool khi không còn ai (chuỗi hay cây) giữ; trả thừa → lỗi.
- Không bao giờ đuổi block đang được chuỗi dùng; không use-after-free (kiểm bất biến mỗi bước).
- Prefix cache và chunked prefill KHÔNG đổi đầu ra (greedy, so token với chạy thường).
"""

import random

import pytest

from engine.kv_cache import BlockAllocator
from engine.prefix_cache import RadixPrefixCache
from engine.sampling import SamplingParams

SYS = ("Bạn là trợ lý hữu ích. Trả lời ngắn gọn, chính xác, bằng tiếng Việt. "
       "Luôn giải thích từng bước khi được hỏi về toán. ") * 2


# ---------------- đơn vị ----------------
def test_refcount_basic():
    a = BlockAllocator(4)
    b = a.allocate(2)
    a.incref(b)
    a.free(b)
    assert a.num_free == 2  # còn một tham chiếu
    a.free(b)
    assert a.num_free == 4
    with pytest.raises(RuntimeError):
        a.free(b)  # thừa
    with pytest.raises(RuntimeError):
        a.incref([0])  # block đang tự do


def test_radix_match_insert_evict_lru():
    a = BlockAllocator(8)
    c = RadixPrefixCache(a, 4)
    toks = list(range(13))  # 3 block đầy + 1 token
    blocks = a.allocate(4)
    c.insert(toks, blocks)  # vào cây: 3 block đầy
    assert c.num_nodes == 3
    got = c.match(toks)  # ≤ (13-1)//4 = 3 block
    assert got == blocks[:3]
    assert c.match(toks[:8]) == blocks[:1]  # (8-1)//4 = 1: luôn chừa ≥1 token để tính
    a.free(got)
    a.free(blocks[:1])
    a.free(blocks)  # chuỗi xong: chỉ cây còn giữ 3 block
    assert a.num_free == 8 - 3
    c.check()
    other = a.allocate(1)
    c.insert([100, 101, 102, 103, 104], other)  # nhánh khác, mới hơn
    a.free(other)
    assert c.evict(1) == 1  # lá LRU: block thứ 3 của nhánh cũ
    assert c.match(toks) == blocks[:2]
    a.free(blocks[:2])
    c.check()


def test_evict_never_frees_block_in_use():
    a = BlockAllocator(4)
    c = RadixPrefixCache(a, 2)
    b = a.allocate(2)
    c.insert([1, 2, 3, 4], b)  # chuỗi vẫn giữ b → ref 2
    assert c.evict(10) == 0
    assert all(not a._is_free[x] for x in b)
    a.free(b)
    assert c.evict(10) == 2 and a.num_free == 4


# ---------------- engine (CPU fp32) ----------------
def _prompts(tok, n=4):
    qs = ["1 + 1 bằng mấy?", "Thủ đô của Pháp?", "Kể tên một loài chim.", "Màu của bầu trời?"]
    return [tok.encode_chat([{"role": "system", "content": SYS},
                             {"role": "user", "content": q}]) for q in qs[:n]]


def _run(eng, prompts, max_tokens=8, sequential=False):
    sp = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    if sequential:
        return [eng.generate([p], sp)[0].output_ids for p in prompts]
    return [s.output_ids for s in eng.generate(prompts, sp)]


def test_prefix_cache_same_outputs_and_hits(make_engine):
    ref = make_engine()
    ps = _prompts(ref.tokenizer)
    want = _run(ref, ps, sequential=True)
    e = make_engine(enable_prefix_cache=True)
    got = _run(e, ps, sequential=True)
    assert got == want
    st = e.prefix_cache.stats
    assert st["hit_tokens"] >= 3 * (len(ps[0]) // 2)  # 3 request sau dùng lại system prompt
    e.prefix_cache.check()
    # mọi block còn bận đều chỉ do cây giữ; dọn cây → pool đầy
    a = e.kv.allocator
    assert all(a.ref[b] == 1 for b in range(a.num_blocks) if not a._is_free[b])
    e.prefix_cache.clear()
    assert a.num_free == a.num_blocks


def test_prefix_cache_concurrent_batch(make_engine):
    """Cùng bước: request vào cùng lúc chưa chia sẻ được (chưa ai tính xong), nhưng request vào
    sau khi lượt đầu prefill xong thì khớp."""
    ref = make_engine()
    ps = _prompts(ref.tokenizer)
    want = _run(ref, ps)
    e = make_engine(enable_prefix_cache=True)
    s0 = e.add_request(ps[0], SamplingParams(max_tokens=8, ignore_eos=True))
    e.step()  # prefill ps[0] → vào cây
    rest = [e.add_request(p, SamplingParams(max_tokens=8, ignore_eos=True)) for p in ps[1:]]
    while e.has_work():
        e.step()
    assert [s0.output_ids] + [s.output_ids for s in rest] == want
    assert all(s.cached_tokens > 0 for s in rest)


@pytest.mark.parametrize("budget", [7, 16, 50])
def test_chunked_prefill_same_outputs(make_engine, budget):
    ref = make_engine()
    ps = _prompts(ref.tokenizer, 3)
    want = _run(ref, ps)
    e = make_engine(chunked_prefill=True, max_batched_tokens=budget)
    assert _run(e, ps) == want
    assert e.kv.allocator.num_free == e.kv.allocator.num_blocks


def test_stress_invariants_tiny_pool(make_engine):
    """Pool nhỏ (preempt nhiều) + prefix cache + chunked + huỷ ngẫu nhiên: bất biến mỗi bước,
    đầu ra các chuỗi không bị huỷ = chạy riêng lẻ."""
    rng = random.Random(0)
    ref = make_engine()
    base = _prompts(ref.tokenizer)
    ps = [base[i % 4][: len(base[i % 4]) - rng.randrange(0, 6)] for i in range(8)]
    want = _run(ref, ps, max_tokens=30, sequential=True)
    e = make_engine(num_blocks=12, enable_prefix_cache=True, chunked_prefill=True,
                    max_batched_tokens=40, max_batch=6)
    seqs = [e.add_request(p, SamplingParams(max_tokens=30, ignore_eos=True)) for p in ps]
    aborted = set()
    steps = 0
    while e.has_work():
        e.step()
        steps += 1
        if steps % 5 == 0 and len(aborted) < 2:
            i = rng.randrange(len(seqs))
            e.abort(seqs[i])
            aborted.add(i)
        a = e.kv.allocator
        e.prefix_cache.check()
        held = {}
        for s in e.running + list(e.waiting):
            for b in s.block_table:
                assert not a._is_free[b], "chuỗi giữ block đã giải phóng (use-after-free)"
                held[b] = held.get(b, 0) + 1
        tree = {n.block for n in e.prefix_cache._iter()}
        for b in range(a.num_blocks):
            assert a.ref[b] == held.get(b, 0) + (b in tree), f"ref sai ở block {b}"
        assert steps < 2000
    assert e.stats["preemptions"] > 0
    for i, s in enumerate(seqs):
        if s.finish_reason != "abort":
            assert s.output_ids == want[i], i
    e.prefix_cache.clear()
    assert e.kv.allocator.num_free == e.kv.allocator.num_blocks


def test_policy_priority_and_fair(make_engine):
    e = make_engine(policy="priority", max_batch=1)
    sp = SamplingParams(max_tokens=2, ignore_eos=True)
    low = e.add_request([1, 2, 3], sp, priority=5)
    high = e.add_request([4, 5, 6], sp, priority=0)
    e.step()
    assert high.status.value == "running" and low.status.value == "waiting"
    while e.has_work():
        e.step()
    f = make_engine(policy="fair", max_batch=1)
    a1 = [f.add_request([7, 8, 9], sp, client="A") for _ in range(3)]
    b1 = f.add_request([7, 8, 9], sp, client="B")
    order = []
    while f.has_work():
        f.step()
        for s in a1 + [b1]:
            if s.first_scheduled is not None and s not in order:
                order.append(s)
    assert order.index(b1) == 1  # B được phục vụ ngay sau request đầu tiên của A
    with pytest.raises(ValueError):
        make_engine(policy="lottery")
