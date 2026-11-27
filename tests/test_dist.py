"""Khối 21: collective và tensor parallel MÔ PHỎNG (nhiều tiến trình CPU, shared memory)."""
import itertools

import numpy as np
import pytest
import torch

from dist import cost_model as cmod
from dist.bench_allreduce import run
from dist.comm import chunk_bounds


def test_chunk_bounds_cover():
    for n in (0, 1, 5, 7, 100):
        for w in (1, 2, 3, 4):
            ch = chunk_bounds(n, w)
            assert ch[0][0] == 0 and ch[-1][1] == n
            assert all(a[1] == b[0] for a, b in itertools.pairwise(ch))


@pytest.mark.parametrize("world", [2, 3, 4, 5])
@pytest.mark.parametrize("algo", ["ring", "tree"])
@pytest.mark.parametrize("n", [1, 7, 1000])
def test_all_reduce_matches_sum(world, algo, n):
    rng = np.random.default_rng(world * 100 + n)
    xs = [rng.standard_normal(n).astype(np.float32) for _ in range(world)]
    outs, steps, _ = run(world, xs, algo)
    ref = np.sum(xs, axis=0)
    for o in outs:  # mọi rank ra cùng kết quả = tổng
        np.testing.assert_allclose(o, ref, rtol=1e-5, atol=1e-5)
    L = int(np.ceil(np.log2(world)))
    want = 2 * (world - 1) if algo == "ring" else 2 * L
    assert steps == want + 2  # +2: đồng bộ nạp và đồng bộ chép ra


def test_cost_model_shapes():
    a, b = 10e-6, 1 / 10e9
    # n nhỏ: tree thắng (ít bước); n lớn: ring thắng (ít byte)
    assert cmod.tree_time(64, 8, a, b) < cmod.ring_time(64, 8, a, b)
    assert cmod.ring_time(1 << 28, 8, a, b) < cmod.tree_time(1 << 28, 8, a, b)
    x = cmod.crossover_bytes(8, a, b)
    assert abs(cmod.ring_time(x, 8, a, b) - cmod.tree_time(x, 8, a, b)) < 1e-9
    # N=2: ring và tree cùng chi phí độ trễ (2 bước)
    assert cmod.ring_time(0, 2, a, b) == cmod.tree_time(0, 2, a, b)


def test_tp2_matches_tp1_and_engine(path):
    from dist.tp import run_tp
    from engine.model import AttnMeta, Qwen2

    ids = [151644, 872, 198, 785, 6722, 315, 9625, 374, 30, 151645, 198, 151644, 77091, 198]
    l1, _ = run_tp(path, ids, 1)
    l2, s2 = run_tp(path, ids, 2, "ring")
    l2t, _ = run_tp(path, ids, 2, "tree")
    m = Qwen2.load(path, "cpu", torch.float32)
    n = len(ids)
    k = [torch.zeros(n, m.cfg.num_kv_heads, m.cfg.head_dim) for _ in range(m.cfg.num_layers)]
    v = [torch.zeros_like(t) for t in k]
    ref = m.forward(torch.tensor(ids), torch.arange(n), AttnMeta.build([(n, n, [0])], n, "cpu"),
                    k, v)[0].numpy()
    np.testing.assert_allclose(l1[-1], ref, atol=2e-4, rtol=0)
    np.testing.assert_allclose(l2, l1, atol=2e-4, rtol=0)
    np.testing.assert_allclose(l2t, l1, atol=2e-4, rtol=0)
    assert (l2.argmax(-1) == l1.argmax(-1)).all()
    # 24 layer × 2 all-reduce × (2(N−1)+2) bước + all-gather lm_head (2 bước) = 194
    assert s2 == [24 * 2 * 4 + 2] * 2
