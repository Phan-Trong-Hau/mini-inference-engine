"""Khối 15: sampling trên GPU (csrc/kernels/sampling.cu).

- Philox4x32-10 khớp bản Python viết theo bài gốc (Salmon et al. 2011).
- Greedy = torch.argmax (kể cả hoà → chỉ số nhỏ nhất).
- Phân phối: chi-square giữa tần suất rút được và xác suất giải tích (temperature, top-k, top-p,
  kết hợp), cả V nhỏ lẫn V = 151 936.
- Tái lập: cùng (seed, offset) → cùng token, bất kể chuỗi nằm ở hàng nào của batch.
"""

import math

import pytest
import torch

from engine import ops

pytestmark = pytest.mark.skipif(not ops.available(), reason="cần GPU + nvcc")
M32 = 0xFFFFFFFF


def philox_py(seed: int, off: int) -> int:
    k0, k1 = seed & M32, (seed >> 32) & M32
    c = [off & M32, (off >> 32) & M32, 0, 0]
    for _ in range(10):
        p0, p1 = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        c = [((p1 >> 32) ^ c[1] ^ k0) & M32, p1 & M32, ((p0 >> 32) ^ c[3] ^ k1) & M32, p0 & M32]
        k0, k1 = (k0 + 0x9E3779B9) & M32, (k1 + 0xBB67AE85) & M32
    v = (c[0] << 32) | c[1]
    return v - (1 << 64) if v >= 1 << 63 else v


def test_philox_matches_python():
    seeds = [0, 1, 42, 2**40 + 7, 2**62]
    offs = [0, 1, 5, 2**33, 123456]
    s = torch.tensor(seeds, device="cuda")
    o = torch.tensor(offs, device="cuda")
    got = ops.philox_u64(s, o).tolist()
    assert got == [philox_py(a, b) for a, b in zip(seeds, offs)]


def _params(B, temp=1.0, k=0, p=1.0, seed=0, off=0):
    f = lambda v, dt: torch.full((B,), v, dtype=dt, device="cuda")
    return (f(temp, torch.float32), f(k, torch.int32), f(p, torch.float32),
            torch.arange(B, device="cuda") * 0 + seed, f(off, torch.int64))


def test_greedy_matches_argmax_and_ties():
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(7, 151936, device="cuda", generator=g)
    x[3, 100] = x[3, 5000] = 1e4  # hoà → chỉ số nhỏ nhất
    t, k, p, s, o = _params(7, temp=0.0)
    assert torch.equal(ops.sample_tokens(x, t, k, p, s, o), x.argmax(-1))
    assert int(ops.sample_tokens(x, t, k, p, s, o)[3]) == 100


def _target(logits, temp, k, p):
    lg = logits.double() / temp
    if k:
        kth = torch.topk(lg, k).values[-1]
        lg = lg.masked_fill(lg < kth, -math.inf)
    pr = torch.softmax(lg, -1)
    if p < 1:
        sp, si = torch.sort(pr, descending=True)
        drop = (sp.cumsum(-1) - sp) >= p
        pr = torch.zeros_like(pr).scatter_(0, si, sp.masked_fill(drop, 0))
        pr = pr / pr.sum()
    return pr


def _draw(logits, n, temp, k, p):
    """n lần rút với offset 0..n-1 (một hàng/lần: batch n hàng cùng logits)."""
    bs = max(1, min(n, (256 << 20) // (logits.numel() * 4)))  # ≤ 256 MiB logits mỗi lượt
    x = logits[None].expand(bs, -1).contiguous()
    t, kk, pp, s, _ = _params(bs, temp, k, p, seed=1234)
    out = []
    for i in range(0, n, bs):
        o = torch.arange(i, i + bs, device="cuda")
        out.append(ops.sample_tokens(x, t, kk, pp, s, o))
    return torch.cat(out)[:n]


def _chi2_ok(tokens, prob, min_expected=5.0):
    n = tokens.numel()
    cnt = torch.bincount(tokens, minlength=prob.numel()).double().cpu()
    exp = prob.cpu() * n
    assert cnt[exp == 0].sum() == 0, "rút trúng token xác suất 0"
    big = exp >= min_expected
    obs = torch.cat([cnt[big], cnt[~big].sum()[None]])
    e = torch.cat([exp[big], exp[~big].sum()[None]])
    keep = e > 0
    obs, e = obs[keep], e[keep]
    chi = ((obs - e) ** 2 / e).sum().item()
    df = obs.numel() - 1
    # ngưỡng ~ p = 0.001: df + 3.1·sqrt(2·df) + 3 (xấp xỉ Wilson–Hilferty đủ chặt cho test)
    assert chi < df + 3.1 * math.sqrt(2 * df) + 3, f"chi2={chi:.1f} df={df}"


@pytest.mark.parametrize("temp,k,p", [(1.0, 0, 1.0), (0.7, 0, 1.0), (1.0, 5, 1.0),
                                      (1.3, 0, 0.8), (0.9, 10, 0.7), (1.0, 1, 1.0)])
def test_distribution_small_vocab(temp, k, p):
    g = torch.Generator(device="cuda").manual_seed(7)
    logits = torch.randn(40, device="cuda", generator=g) * 2
    tok = _draw(logits, 60000, temp, k, p)
    _chi2_ok(tok, _target(logits, temp, k, p))


@pytest.mark.parametrize("temp,k,p", [(1.0, 0, 0.9), (0.8, 50, 1.0), (1.0, 40, 0.95)])
def test_distribution_full_vocab(temp, k, p):
    """V = 151 936 với phân phối nhọn như model thật (đuôi dài rất nhỏ)."""
    g = torch.Generator(device="cuda").manual_seed(3)
    logits = torch.randn(151936, device="cuda", generator=g) * 3
    logits[:20] += torch.linspace(12, 6, 20, device="cuda")
    tok = _draw(logits, 20000, temp, k, p)
    _chi2_ok(tok, _target(logits, temp, k, p))


def test_seed_reproducible_and_batch_independent():
    g = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn(6, 151936, device="cuda", generator=g)
    t = torch.tensor([1.0, 0.8, 1.2, 1.0, 0.0, 1.0], device="cuda")
    k = torch.tensor([0, 20, 0, 5, 0, 0], dtype=torch.int32, device="cuda")
    p = torch.tensor([0.9, 1.0, 0.5, 1.0, 1.0, 1.0], device="cuda")
    s = torch.tensor([1, 2, 3, 4, 5, 6], device="cuda")
    o = torch.tensor([0, 9, 2, 7, 1, 3], device="cuda")
    a = ops.sample_tokens(x, t, k, p, s, o)
    assert torch.equal(a, ops.sample_tokens(x, t, k, p, s, o))
    perm = torch.tensor([5, 2, 0, 4, 1, 3], device="cuda")  # đổi thứ tự hàng trong batch
    b = ops.sample_tokens(x[perm], t[perm], k[perm], p[perm], s[perm], o[perm])
    assert torch.equal(b, a[perm])
    for i in range(6):  # đứng một mình
        one = ops.sample_tokens(x[i:i + 1], t[i:i + 1], k[i:i + 1], p[i:i + 1], s[i:i + 1],
                                o[i:i + 1])
        assert int(one) == int(a[i])
    o2 = o + 1
    assert not torch.equal(ops.sample_tokens(x, t, k, p, s, o2)[:4], a[:4])  # offset khác → khác


def test_extreme_inputs():
    x = torch.full((3, 1000), -1e30, device="cuda")
    x[0, 7] = 0
    x[1] = 0  # đều
    x[2, 999] = 5
    t, k, p, s, o = _params(3, temp=1.0, p=0.5)
    out = ops.sample_tokens(x, t, k, p, s, o).tolist()
    assert out[0] == 7 and out[2] == 999 and 0 <= out[1] < 1000
    t, k, p, s, o = _params(3, temp=1e-3, k=1)
    assert ops.sample_tokens(x, t, k, p, s, o).tolist()[2] == 999


def test_engine_gpu_sampling_seeded_reproducible():
    from engine.engine import EngineConfig, LLMEngine
    from engine.sampling import SamplingParams

    eng = LLMEngine(EngineConfig(num_blocks=256, max_batch=8))
    assert eng.gpu_sampler is not None
    p = eng.tokenizer.encode_chat([{"role": "user", "content": "Kể một câu chuyện ngắn."}])
    sp = SamplingParams(max_tokens=24, temperature=0.9, top_p=0.9, top_k=50, seed=7,
                        ignore_eos=True)
    a = eng.generate([p], sp)[0].output_ids
    # cùng seed, nhưng chạy chung batch với chuỗi khác (greedy + seed khác) → vẫn y hệt
    others = [SamplingParams(max_tokens=30, ignore_eos=True),
              SamplingParams(max_tokens=20, temperature=1.0, seed=99, ignore_eos=True)]
    seqs = eng.generate([p[:5], p, p], [others[0], sp, others[1]])
    assert seqs[1].output_ids == a
    assert seqs[2].output_ids != a
    greedy = eng.generate([p], SamplingParams(max_tokens=24, ignore_eos=True))[0].output_ids
    assert greedy != a  # có lấy mẫu thật
    del eng


def test_unseeded_requests_get_unpredictable_seeds(make_engine):
    """Rà soát bảo mật: seed của request không có seed phải khác giữa các engine (các lần khởi
    động server); seed tường minh vẫn tái lập."""
    from engine.sampling import SamplingParams

    a, b = make_engine(), make_engine()
    sa = [a.add_request([1, 2, 3], SamplingParams(temperature=1.0)).gpu_seed for _ in range(4)]
    sb = [b.add_request([1, 2, 3], SamplingParams(temperature=1.0)).gpu_seed for _ in range(4)]
    assert sa != sb and len(set(sa)) == 4
    assert a.add_request([1], SamplingParams(seed=5)).gpu_seed == 5
    assert b.add_request([1], SamplingParams(seed=5)).gpu_seed == 5
