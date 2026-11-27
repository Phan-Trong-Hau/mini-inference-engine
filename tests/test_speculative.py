"""Khối 18: speculative decoding giữ đúng phân phối của model đích.

- Thống kê: một bước nhận/từ chối với p, q ngẫu nhiên (V nhỏ) → tần suất token ĐẦU TIÊN ra = p
  (chi-square), kể cả khi nháp rất tệ (q đều) hay p có xác suất 0.
- Chính xác (greedy): đầu ra speculative = đích tự sinh, từng token (ngữ cảnh ≤ 256: attention
  cùng số đoạn split-K, xem engine/speculative.py).
"""

import math

import pytest
import torch

from engine import ops
from engine.speculative import accept_reject

gpu = pytest.mark.skipif(not ops.available(), reason="cần GPU")


def _chi2(counts, p, n):
    e = p * n
    keep = e >= 5
    obs = torch.cat([counts[keep], counts[~keep].sum()[None]])
    ex = torch.cat([e[keep], e[~keep].sum()[None]])
    m = ex > 0
    chi = ((obs[m] - ex[m]) ** 2 / ex[m]).sum().item()
    df = int(m.sum()) - 1
    return chi < df + 3.1 * math.sqrt(2 * df) + 3, chi, df


@gpu
@pytest.mark.parametrize("case", ["random", "uniform_draft", "zeros_in_p", "same"])
def test_first_token_distribution_equals_target(case):
    g = torch.Generator(device="cuda").manual_seed(1)
    V, k, N = 12, 3, 40000
    p = torch.softmax(torch.randn(k + 1, V, device="cuda", generator=g) * 1.5, -1)
    q = torch.softmax(torch.randn(k, V, device="cuda", generator=g) * 1.5, -1)
    if case == "uniform_draft":
        q = torch.full((k, V), 1 / V, device="cuda")
    if case == "zeros_in_p":
        p[:, :4] = 0
        p = p / p.sum(-1, keepdim=True)
    if case == "same":
        q = p[:k].clone()
    counts = torch.zeros(V, dtype=torch.float64)
    acc = 0
    for _ in range(N):
        d = torch.stack([torch.multinomial(q[i], 1, generator=g)[0] for i in range(k)])
        j, x = accept_reject(p, q, d, g)
        first = int(d[0]) if j >= 1 else x
        counts[first] += 1
        acc += j
    ok, chi, df = _chi2(counts, p[0].double().cpu(), N)
    assert ok, (case, chi, df)
    if case == "same":
        assert acc == N * k  # q = p: không bao giờ từ chối
    if case == "zeros_in_p":
        assert counts[:4].sum() == 0


@gpu
def test_greedy_exact_equals_target():
    from engine.config import model_dir
    from engine.model import Qwen2
    from engine.speculative import SpeculativeDecoder
    from engine.tokenizer import ChatTokenizer

    path = model_dir("Qwen/Qwen2.5-0.5B-Instruct")
    target = Qwen2.load(path, "cuda", torch.float16)
    target.use_custom_kernels()
    draft = Qwen2.load_quantized(path, 4, head_bits=8)
    draft.use_custom_kernels()
    sd = SpeculativeDecoder(target, draft, max_len=512)
    tok = ChatTokenizer(path)
    for q, k in [("Explain GPUs briefly.", 2), ("Viết một câu về Hà Nội.", 4),
                 ("1, 2, 3, 4,", 7)]:
        p = tok.encode_chat([{"role": "user", "content": q}])
        want = sd.generate_target_only(p, 96).tokens
        got = sd.generate(p, 96, k=k)
        assert got.tokens == want, (q, k)
        assert got.drafted > 0 and 0 < got.acceptance <= 1
    with pytest.raises(ValueError):
        sd.generate(p, 10, k=8)
