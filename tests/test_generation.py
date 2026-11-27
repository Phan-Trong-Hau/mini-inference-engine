"""Khối 3: không cache = KV cache liền mạch = engine (paged); sampling đúng phân phối; streaming."""

import torch

from engine.reference import generate_kvcache, generate_nocache
from engine.sampling import SamplingParams, sample
from tests.conftest import PROMPTS


def test_nocache_equals_kvcache_equals_engine(cpu_model, make_engine):
    e = make_engine()
    for p in PROMPTS[:2]:
        ids = e.tokenizer.encode_chat([{"role": "user", "content": p}])
        a = generate_nocache(cpu_model, ids, 12)
        b = generate_kvcache(cpu_model, ids, 12)
        (s,) = make_engine().generate([ids], SamplingParams(max_tokens=12))
        assert a == b == s.output_ids


def _chi2(counts, probs, n):
    keep = probs > 0
    exp = probs[keep] * n
    return float(((counts[keep] - exp) ** 2 / exp).sum()), int(keep.sum()) - 1


def test_topk_topp_distribution():
    """Sau top-k=3 và top-p, tần suất mẫu khớp phân phối đã cắt và chuẩn hoá lại."""
    lg = torch.tensor([3.0, 2.5, 2.0, 1.0, 0.5, -1.0])
    g = torch.Generator().manual_seed(3)
    n = 20000
    for params, expect_support in ((SamplingParams(temperature=0.7, top_k=3), 3),
                                   (SamplingParams(temperature=1.0, top_p=0.75), None)):
        draws = torch.tensor([sample(lg, params, g) for _ in range(n)])
        counts = torch.bincount(draws, minlength=6).float()
        p = torch.softmax(lg / params.temperature, 0)
        if params.top_k:
            p[params.top_k:] = 0
        else:
            sp = p.clone()
            drop = (sp.cumsum(0) - sp) >= params.top_p  # lg đã sắp giảm dần
            sp[drop] = 0
            p = sp
            expect_support = int((~drop).sum())
        p = p / p.sum()
        chi2, dof = _chi2(counts, p, n)
        assert int((counts > 0).sum()) == expect_support
        assert chi2 < {1: 10.8, 2: 13.8, 3: 16.3, 4: 18.5}[dof]  # p ≈ 0,001


def test_temperature_zero_is_argmax_and_seed_independent():
    lg = torch.randn(1000)
    assert sample(lg, SamplingParams(), None) == int(lg.argmax())


def test_streamed_pieces_equal_final_text(make_engine):
    e = make_engine()
    ids = e.tokenizer.encode_chat([{"role": "user", "content": "Đếm từ 1 đến 10 bằng tiếng Việt."}])
    s = e.add_request(ids, SamplingParams(max_tokens=40, stop=("năm",)))
    streamed = ""
    while e.has_work():
        for o in e.step():
            streamed += o.new_text
    assert streamed == s.text
    if s.finish_reason == "stop":
        assert "năm" not in streamed
