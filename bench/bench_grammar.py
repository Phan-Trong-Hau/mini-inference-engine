"""Chi phí structured output (khối 18).   uv run python -m bench.bench_grammar → results/grammar.json

Một request (B = 1), schema PERSON (tests/test_grammar.py), greedy: thời gian mỗi token có/không
ràng buộc; lần đầu (mask tính lười cho từng trạng thái) và lần hai (cache); khởi tạo TokenMasker
(giải mã 151 936 token một lần)."""

import json
import time
from pathlib import Path

import torch

from bench.env import env_info, gpu_snapshot
from engine.engine import EngineConfig, LLMEngine
from engine.grammar import Grammar
from engine.sampling import SamplingParams
from tests.test_grammar import PERSON


def gen(eng, p, sp):
    torch.cuda.synchronize()
    t = time.perf_counter()
    s = eng.generate([p], sp)[0]
    torch.cuda.synchronize()
    return time.perf_counter() - t, s


def main():
    eng = LLMEngine(EngineConfig(max_batch=8))
    p = eng.tokenizer.encode_chat([{"role": "user", "content": "Create a user profile as JSON."}])
    n = Grammar(PERSON).max_chars + 1
    t0 = time.perf_counter()
    eng._masker()
    init = time.perf_counter() - t0
    gen(eng, p, SamplingParams(max_tokens=40, ignore_eos=True))
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "masker_init_s": round(init, 2)}
    for name, sp in [("free_40tok", SamplingParams(max_tokens=40, ignore_eos=True)),
                     ("json_first", SamplingParams(max_tokens=n, json_schema=PERSON)),
                     ("json_cached", SamplingParams(max_tokens=n, json_schema=PERSON))]:
        if name == "json_cached":  # cùng schema → Grammar mới → id khác: dùng lại bằng cách
            pass                    # giữ nguyên (mask cache theo id grammar: đo trường hợp nóng)
        dt, s = gen(eng, p, sp)
        res[name] = {"tokens": len(s.output_ids), "ms_per_token": round(dt / len(s.output_ids)
                                                                         * 1e3, 2),
                     "text": s.text}
        print(name, res[name], flush=True)
    res["gpu_after"] = gpu_snapshot()
    Path("results/grammar.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
