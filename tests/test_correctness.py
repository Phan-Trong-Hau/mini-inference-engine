"""Engine phải cho đúng kết quả của HF transformers (fp32, CPU).

Nghiệm thu khối 1: logits token cuối khớp HF (atol 1e-3) trên 4 prompt.
"""

import pytest
import torch

from engine.sampling import SamplingParams
from tests.conftest import PROMPTS
from tools.compare_layers import compare, run_ours

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def hf(path):
    m = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    return m.eval()


def chat_ids(engine, text):
    return engine.tokenizer.encode_chat([{"role": "user", "content": text}])


def test_param_count_matches_file(path, cpu_model):
    from tools.count_params import by_hand, from_file

    hand, real = by_hand(cpu_model.cfg)["total"], from_file(path)
    assert abs(hand - real) / real < 1e-3  # nghiệm thu: ±0,1%
    # tie_word_embeddings: lm_head là chính ma trận embedding, không phải bản sao
    assert cpu_model.w["lm_head.weight"].data_ptr() == cpu_model.w["embed_tokens.weight"].data_ptr()


def test_chat_template_matches_hf(path, make_engine):
    tok = transformers.AutoTokenizer.from_pretrained(path)
    eng = make_engine()
    for p in PROMPTS:
        msgs = [{"role": "user", "content": p}]
        ref = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        ref = ref["input_ids"] if isinstance(ref, dict) or hasattr(ref, "keys") else ref
        assert eng.tokenizer.encode_chat(msgs) == list(ref)


@pytest.mark.parametrize("prompt", PROMPTS)
def test_prefill_logits_match_hf(hf, cpu_model, make_engine, prompt):
    ids = chat_ids(make_engine(), prompt)
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0, -1]
    _, got = run_ours(cpu_model, ids)
    assert torch.allclose(got, ref, atol=1e-3, rtol=0), (got - ref).abs().max()
    assert int(got.argmax()) == int(ref.argmax())


def test_every_layer_matches_hf(hf, cpu_model, make_engine):
    """Công cụ so từng layer: mọi hidden state lệch < 1e-3 (fp32)."""
    ids = chat_ids(make_engine(), PROMPTS[1])
    for name, err in compare(cpu_model, hf, ids):
        assert err < 1e-3, f"{name}: {err}"


def test_compare_tool_localizes_bug(hf, path):
    """Cố ý làm sai layer 5: công cụ phải chỉ ra layer 5 là chỗ đầu tiên lệch."""
    from engine.model import Qwen2

    bad = Qwen2.load(path, "cpu", torch.float32)
    bad.w["layers.5.mlp.up_proj.weight"] = bad.w["layers.5.mlp.up_proj.weight"] * 1.01
    rows = compare(bad, hf, [9707, 11, 1879, 525, 498, 30])
    first = next(name for name, err in rows if err > 1e-3)
    assert first == "layer 5"


def test_greedy_tokens_match_hf(hf, make_engine):
    """Greedy 24 token khớp HF. Phải tắt repetition_penalty=1.1 trong generation_config."""
    eng = make_engine()
    for p in PROMPTS[:2]:
        ids = chat_ids(eng, p)
        ref = hf.generate(torch.tensor([ids]), max_new_tokens=24, do_sample=False,
                          repetition_penalty=1.0, top_k=None, top_p=None, temperature=None)
        ref = ref[0, len(ids):].tolist()
        (seq,) = eng.generate([ids], SamplingParams(max_tokens=24))
        assert seq.output_ids == ref  # cùng độ dài: cả hai dừng ở EOS hoặc ở 24 token
