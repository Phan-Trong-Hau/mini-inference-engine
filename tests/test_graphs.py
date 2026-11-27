"""Khối 9: CUDA Graphs cho decode — kết quả trùng với chạy eager (không graph), kể cả khi batch
được đệm lên bucket, khi ngữ cảnh vượt ranh giới bucket C, và khi chuỗi vào/ra giữa chừng."""

import pytest
import torch

from engine import ops
from engine.engine import EngineConfig, LLMEngine
from engine.sampling import SamplingParams
from tests.conftest import MODEL, PROMPTS

pytestmark = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")


@pytest.fixture(scope="module")
def gpu_model(path):
    from engine.model import Qwen2

    return Qwen2.load(path, "cuda", torch.float16)


def make(gpu_model, graphs, **kw):
    return LLMEngine(EngineConfig(model=MODEL, num_blocks=kw.pop("num_blocks", 512),
                                  use_cuda_graphs=graphs, **kw), model=gpu_model)


def prompts(eng, n):
    out = []
    for i in range(n):
        p = PROMPTS[i % len(PROMPTS)] + " " + "detail " * (i * 7)
        out.append(eng.tokenizer.encode_chat([{"role": "user", "content": p}]))
    return out


@pytest.mark.parametrize("n", [1, 3, 5, 8])
def test_graph_matches_eager(gpu_model, n):
    sp = SamplingParams(max_tokens=24, ignore_eos=True)
    e0 = make(gpu_model, False)
    ps = prompts(e0, n)
    ref = [s.output_ids for s in e0.generate(ps, sp)]
    e1 = make(gpu_model, True)
    got = [s.output_ids for s in e1.generate(ps, sp)]
    assert e1.graphs.replays > 0
    same = sum(a == b for a, b in zip(ref, got))
    assert same == n, f"{same}/{n} chuỗi trùng"


def test_crosses_ctx_bucket(gpu_model):
    """prompt ~250 token + 30 token output: bước decode đổi từ bucket C=256 sang 512."""
    e0 = make(gpu_model, False)
    p = e0.tokenizer.encode_chat([{"role": "user", "content": "word " * 205}])
    assert 230 < len(p) < 256
    sp = SamplingParams(max_tokens=30, ignore_eos=True)
    ref = e0.generate([p], sp)[0].output_ids
    e1 = make(gpu_model, True)
    got = e1.generate([p], sp)[0].output_ids
    assert {k[1] for k in e1.graphs.graphs} >= {256, 512}
    assert got == ref


def test_staggered_arrivals_and_padding_do_not_corrupt_kv(gpu_model):
    """Chuỗi vào/ra lệch nhau (batch đổi 1→3→2…, đệm lên bucket): mỗi chuỗi phải ra đúng như
    khi chạy MỘT MÌNH — hàng đệm ghi vào slot rác, không đè KV chuỗi thật."""
    e1 = make(gpu_model, True)
    ps = prompts(e1, 3)
    lens = [10, 30, 20]
    alone = [make(gpu_model, False).generate([p], SamplingParams(max_tokens=m, ignore_eos=True))[0]
             .output_ids for p, m in zip(ps, lens)]
    seqs = [e1.add_request(ps[0], SamplingParams(max_tokens=lens[0], ignore_eos=True))]
    for _ in range(4):
        e1.step()
    seqs += [e1.add_request(p, SamplingParams(max_tokens=m, ignore_eos=True))
             for p, m in zip(ps[1:], lens[1:])]
    while e1.has_work():
        e1.step()
    assert [s.output_ids for s in seqs] == alone
    assert e1.kv.allocator.num_free == e1.kv.allocator.num_blocks


def test_dummy_slot_outside_allocator(gpu_model):
    e = make(gpu_model, True, num_blocks=64)
    assert e.kv.dummy_block == 64 and e.kv.k[0].shape[0] == 65 * 16
    got = e.kv.allocator.allocate(64)
    assert 64 not in got
