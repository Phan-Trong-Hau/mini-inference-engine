"""Khối 18: structured output (engine/grammar.py)."""

import json
import random

import pytest

from engine import ops
from engine.grammar import Grammar, TokenMasker, validate
from engine.sampling import SamplingParams

PERSON = {"type": "object", "properties": {
    "name": {"type": "string", "maxLength": 20},
    "age": {"type": "integer"},
    "role": {"enum": ["admin", "user", "guest"]},
    "score": {"type": "number"},
    "active": {"type": "boolean"},
    "tags": {"type": "array", "items": {"type": "string", "maxLength": 8}, "maxItems": 3}}}
SCHEMAS = [
    PERSON,
    {"type": "object", "properties": {"city": {"type": "string"}, "pop": {"type": "integer"}}},
    {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 5},
    {"type": "object", "properties": {"ok": {"type": "boolean"}, "err": {"type": "null"},
                                      "inner": {"type": "object", "properties": {
                                          "x": {"type": "number"}, "y": {"type": "number"}}}}},
    {"type": "object", "properties": {}},
]


def accepts(g, text):
    s = g.walk(g.start, text)
    return s is not None and g.accepting(s)


def test_dfa_accepts_valid_rejects_invalid():
    g = Grammar(PERSON)
    good = ('{"name":"An","age":-31,"role":"user","score":3.25,"active":true,'
            '"tags":["a","bc"]}')
    assert accepts(g, good) and validate(json.loads(good), PERSON)
    for bad in [good.replace('"user"', '"root"'), good.replace("-31", "031"),
                good.replace("3.25", "3."), good.replace('"An"', '"' + "x" * 21 + '"'),
                good.replace(',"tags":["a","bc"]', ""),  # thiếu thuộc tính
                good.replace('["a","bc"]', '["a","b","c","d"]'),  # quá maxItems
                good[:-1], good + " ", good.replace(":", ": ", 1)]:
        assert not accepts(g, bad), bad
    assert accepts(Grammar(SCHEMAS[4]), "{}")
    a = Grammar(SCHEMAS[2])
    assert accepts(a, "[1,2,3]") and not accepts(a, "[]") and not accepts(a, "[1,2,3,4,5,6]")


def test_random_walks_are_valid():
    """Đi ngẫu nhiên trên automaton tới trạng thái chấp nhận → luôn là JSON hợp lệ theo schema."""
    rng = random.Random(0)
    for sc in SCHEMAS:
        g = Grammar(sc)
        for _ in range(200):
            s, out = g.start, []
            while True:
                st = g.states[s]
                if g.accepting(s) and (not st.t or rng.random() < 0.3) and st.r is None:
                    break
                chars = ['"'] + (["a", "Z", "7"] if st.r else []) if st.r is not None \
                    else list(st.t)
                ch = rng.choice(chars)
                out.append(ch)
                s = g.step(s, ch)
            assert validate(json.loads("".join(out)), sc), "".join(out)


def test_schema_limits():
    deep = {"type": "string"}
    for _ in range(6):
        deep = {"type": "object", "properties": {"a": deep}}
    for bad in [deep, {"type": "string", "maxLength": 10000}, {"type": "tuple"},
                {"type": "array", "items": {"type": "integer"}, "maxItems": 100},
                {"type": "object", "properties": {f"k{i}": {"type": "null"} for i in range(40)}},
                {"enum": []}, {"type": "object", "properties": {'a"b': {"type": "null"}}},
                {"type": "string", "description": "x" * 9000}, "string"]:
        with pytest.raises(ValueError):
            Grammar(bad)


class _FakeTok:
    def __init__(self, vocab):
        self.v = vocab
        self.vocab_size = len(vocab)

    def decode(self, ids):
        return self.v[ids[0]]


def test_mask_matches_bruteforce():
    vocab = ['{"', 'name', '":"', 'An', '"', ',"', 'age', '":', '1', '-', '0', 'x"', '"}', '}',
             '{"name":"', 'é', '', ' ', 'abc"', '","', '3.', '5']
    eos = [len(vocab)]
    m = TokenMasker(_FakeTok(vocab), len(vocab) + 1, eos, "cpu")
    g = Grammar({"type": "object", "properties": {"name": {"type": "string", "maxLength": 4},
                                                  "age": {"type": "integer"}}})
    for s in range(len(g.states)):
        mk = m.mask(g, s).tolist()
        for i, t in enumerate(vocab):
            want = bool(t) and all(32 <= ord(c) < 127 for c in t) and g.walk(s, t) is not None
            assert mk[i] == want, (s, t)
        assert mk[eos[0]] == g.accepting(s)


def test_max_tokens_must_cover_schema(make_engine):
    e = make_engine()
    with pytest.raises(ValueError):
        e.add_request([1, 2], SamplingParams(max_tokens=10, json_schema=PERSON))


@pytest.mark.skipif(not ops.available(), reason="cần GPU")
def test_engine_json_100_percent_valid():
    from engine.engine import EngineConfig, LLMEngine

    eng = LLMEngine(EngineConfig(num_blocks=512, max_batch=16))
    asks = ["Tạo hồ sơ một người dùng.", "Give me data about a city.", "List some numbers.",
            "Return a status object.", "Return an empty object."]
    n_ok = n = 0
    for sc, q in zip(SCHEMAS, asks):
        p = eng.tokenizer.encode_chat([{"role": "user", "content": q + " Reply in JSON."}])
        g = Grammar(sc)
        params = [SamplingParams(max_tokens=g.max_chars + 1, json_schema=sc)] + [
            SamplingParams(max_tokens=g.max_chars + 1, json_schema=sc, temperature=1.0,
                           seed=i) for i in range(5)]
        for s in eng.generate([p] * len(params), params):
            n += 1
            assert s.finish_reason == "stop", (s.finish_reason, s.text)
            n_ok += validate(json.loads(s.text), sc)
    assert n_ok == n == 30
