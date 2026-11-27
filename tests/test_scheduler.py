"""Khối 5: paged KV, AttnMeta, scheduler, preemption, lỗi bảo mật #3 (livelock)."""

import pytest
import torch

from engine.kv_cache import BlockAllocator
from engine.model import AttnMeta
from engine.reference import generate_kvcache
from engine.sampling import SamplingParams
from tests.conftest import PROMPTS


def ids(eng, p):
    return eng.tokenizer.encode_chat([{"role": "user", "content": p}])


def run_bounded(eng, max_steps=2000):
    """Chạy tới khi hết việc; quá max_steps thì coi là kẹt (livelock) và fail."""
    for _ in range(max_steps):
        if not eng.has_work():
            return
        eng.step()
    raise AssertionError("scheduler kẹt: quá số bước cho phép")


# ---------- allocator ----------
def test_double_free_detected_per_block():
    a = BlockAllocator(4)
    x = a.allocate(2)
    a.free([x[0]])
    with pytest.raises(RuntimeError):
        a.free([x[0]])  # số block tự do (3) chưa vượt 4 nhưng vẫn phải bắt
    with pytest.raises(RuntimeError):
        a.free([x[1], x[1]])
    with pytest.raises(RuntimeError):
        a.free([7])
    a.free([x[1]])
    assert a.num_free == 4


def test_allocate_free_cycle_no_leak():
    a = BlockAllocator(8)
    held = []
    for k in range(50):
        if a.can_allocate(3):
            held.append(a.allocate(3))
        else:
            a.free(held.pop(0))
    for h in held:
        a.free(h)
    assert a.num_free == 8 and sorted(a._free) == list(range(8))


# ---------- paged = liền mạch ----------
@pytest.mark.parametrize("block_size", [1, 3, 16, 64])
def test_paged_equals_contiguous(cpu_model, make_engine, block_size):
    e = make_engine(block_size=block_size, num_blocks=4096 // block_size)
    p = ids(e, PROMPTS[2])
    ref = generate_kvcache(cpu_model, p, 20)
    (s,) = e.generate([p], SamplingParams(max_tokens=20))
    assert s.output_ids == ref


def test_attnmeta_block_boundaries_and_padding():
    """Slot của vị trí p = table[p // B]·B + p % B; hàng đệm có ít nhất một ô được nhìn."""
    meta = AttnMeta.build([(3, 5, [7]), (1, 18, [2, 9])], 16, torch.device("cpu"))
    assert meta.slot_mapping.tolist() == [7 * 16 + 2, 7 * 16 + 3, 7 * 16 + 4, 9 * 16 + 1]
    assert meta.kv_slots[1, 15].item() == 2 * 16 + 15 and meta.kv_slots[1, 16].item() == 9 * 16
    assert meta.mask[1, 0, 1:, 0].all()  # hàng đệm của chuỗi 2 (n_new = 1)
    assert not meta.mask[0, 0, 0, 3]  # token mới đầu tiên (vị trí 2) không nhìn vị trí 3
    assert meta.last_index.tolist() == [2, 3]


def test_mixed_lengths_no_nan_and_match_solo(make_engine):
    e = make_engine()
    prompts = [ids(e, p) for p in PROMPTS]
    seqs = [e.add_request(p, SamplingParams(max_tokens=1)) for p in prompts]
    e.step()
    solo = [make_engine().generate([p], SamplingParams(max_tokens=1))[0].output_ids
            for p in prompts]
    assert [s.output_ids for s in seqs] == solo


def test_kv_waste_under_10pct(make_engine):
    """Paged chỉ phí phần trống của block cuối mỗi chuỗi: trung bình ≈ (B−1)/2 slot/chuỗi.
    Với chuỗi ~130 token và B = 16, lãng phí ≈ 6%. (Chuỗi ~70 token cho ~11%: đo thật, xem
    guide khối 5 — N3 ≤10% phụ thuộc độ dài chuỗi so với block_size.)"""
    e = make_engine()
    e.generate([ids(e, p) for p in PROMPTS], SamplingParams(max_tokens=96, ignore_eos=True))
    assert e.kv_waste() <= 0.10, e.kv_waste()


# ---------- lỗi #3 ----------
def test_max_model_len_clamped_to_kv_capacity(make_engine):
    e = make_engine(num_blocks=2)  # 32 slot
    assert e.max_model_len == 32


def test_never_fitting_request_rejected(make_engine):
    e = make_engine(num_blocks=2)
    with pytest.raises(ValueError):
        e.add_request(list(range(100, 140)), SamplingParams(max_tokens=4))  # 40 ≥ 32
    with pytest.raises(ValueError):
        e.add_request(list(range(100, 132)), SamplingParams(max_tokens=4))  # 32 ≥ 32


def test_lone_sequence_hits_capacity_finishes_length(make_engine):
    """Bản nháp: chuỗi một mình cần nhiều block hơn pool → preempt mãi, vòng lặp vô hạn."""
    e = make_engine(num_blocks=2)
    s = e.add_request(list(range(100, 120)), SamplingParams(max_tokens=100, ignore_eos=True))
    run_bounded(e, 200)
    assert s.finish_reason == "length" and s.total_len == 32
    assert e.kv.allocator.num_free == 2


def test_defensive_lone_seq_without_clamp(make_engine):
    """Phòng thủ: kể cả khi ai đó phá bất biến max_model_len, scheduler vẫn không kẹt."""
    e = make_engine(num_blocks=2)
    e.max_model_len = 10_000
    s = e.add_request(list(range(100, 120)), SamplingParams(max_tokens=100, ignore_eos=True))
    run_bounded(e, 200)
    assert s.finish_reason == "length"
    w = e.add_request(list(range(100, 140)), SamplingParams(max_tokens=2))  # 40 > 32 slot
    run_bounded(e, 50)
    assert w.finish_reason == "length" and not e.has_work()


def test_preemption_no_thrashing(make_engine):
    sp = SamplingParams(max_tokens=40, ignore_eos=True)
    e = make_engine(num_blocks=12)
    seqs = [e.add_request(ids(e, p), sp) for p in PROMPTS]
    run_bounded(e, 1000)
    assert all(s.finish_reason == "length" for s in seqs)
    # mỗi preempt tốn một lần prefill lại; không được preempt mỗi bước
    assert 0 < e.stats["preemptions"] <= len(PROMPTS) * 3, e.stats["preemptions"]
    assert e.stats["steps"] < 400
