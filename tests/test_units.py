import pytest
import torch

from engine.kv_cache import BlockAllocator, blocks_needed
from engine.sampling import SamplingParams, sample


def test_allocator():
    a = BlockAllocator(4)
    x = a.allocate(3)
    assert x == [0, 1, 2] and a.num_free == 1
    with pytest.raises(MemoryError):
        a.allocate(2)
    a.free(x)
    assert a.num_free == 4
    with pytest.raises(RuntimeError):
        a.free([0])


def test_blocks_needed():
    assert [blocks_needed(n, 16) for n in (1, 16, 17, 32)] == [1, 1, 2, 2]


def test_top_k_one_is_greedy():
    lg = torch.randn(100)
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        assert sample(lg, SamplingParams(temperature=1.0, top_k=1), g) == int(lg.argmax())


def test_sampling_distribution():
    """Tần suất mẫu khớp softmax (chi-square thô)."""
    lg = torch.tensor([2.0, 1.0, 0.0, -1.0])
    g = torch.Generator().manual_seed(1)
    n = 20000
    counts = torch.bincount(torch.tensor(
        [sample(lg, SamplingParams(temperature=1.0), g) for _ in range(n)]), minlength=4).float()
    exp = torch.softmax(lg, 0) * n
    chi2 = ((counts - exp) ** 2 / exp).sum()
    assert chi2 < 16.3  # p≈0.001, 3 bậc tự do


def test_top_p_cuts_tail():
    lg = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    g = torch.Generator().manual_seed(2)
    seen = {sample(lg, SamplingParams(temperature=1.0, top_p=0.8), g) for _ in range(2000)}
    assert seen == {0, 1}


def test_params_validation():
    for bad in ({"max_tokens": 0}, {"temperature": -1}, {"top_p": 0}, {"top_k": -1}):
        with pytest.raises(ValueError):
            SamplingParams(**bad)
