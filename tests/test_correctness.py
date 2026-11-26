"""Engine phải cho đúng kết quả của HF transformers (fp32, CPU)."""

import pytest
import torch

from engine.sampling import SamplingParams
from tests.conftest import PROMPTS

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def hf(path):
    m = transformers.AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
    return m.eval()


def chat_ids(engine, text):
    return engine.tokenizer.encode(engine.tokenizer.render_chat([{"role": "user", "content": text}]))


def test_chat_template_matches_hf(path, make_engine):
    tok = transformers.AutoTokenizer.from_pretrained(path)
    eng = make_engine()
    for p in PROMPTS:
        msgs = [{"role": "user", "content": p}]
        ref = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        assert eng.tokenizer.render_chat(msgs) == ref


def test_prefill_logits_match_hf(hf, make_engine):
    eng = make_engine()
    ids = chat_ids(eng, PROMPTS[0])
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0, -1]
    seq = eng.add_request(ids, SamplingParams(max_tokens=1))
    eng._schedule()
    from engine.model import AttnMeta
    meta = AttnMeta.build([(len(ids), len(ids), seq.block_table)], 16, torch.device("cpu"))
    got = eng.model.forward(torch.tensor(ids), torch.arange(len(ids)), meta, eng.kv.k, eng.kv.v)[0]
    assert torch.allclose(got, ref, atol=1e-3, rtol=1e-4), (got - ref).abs().max()


def test_greedy_tokens_match_hf(hf, make_engine):
    eng = make_engine()
    for p in PROMPTS[:2]:
        ids = chat_ids(eng, p)
        ref = hf.generate(torch.tensor([ids]), max_new_tokens=24, do_sample=False,
                           repetition_penalty=1.0, top_k=None, top_p=None, temperature=None)[0, len(ids):]
        ref = ref.tolist()
        (seq,) = eng.generate([ids], SamplingParams(max_tokens=24))
        n = len(seq.output_ids)
        assert seq.output_ids == ref[:n]
