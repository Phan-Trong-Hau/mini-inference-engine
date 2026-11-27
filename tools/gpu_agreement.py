"""Độ khớp của engine GPU fp16 với HF fp32 CPU (greedy). Fp16 không thể khớp bit, nên công bố
tỉ lệ khớp thay vì đòi khớp 100%.

uv run python -m tools.gpu_agreement --n 16 --tokens 32

Số đo:
- prefix_match: số token đầu giống hệt trước lần lệch đầu tiên (trung bình / tối thiểu)
- full_match_frac: tỉ lệ prompt khớp trọn `tokens` token
- argmax_prefill: tỉ lệ token đầu (từ prefill) trùng
- logits_maxabs_prefill: lệch tuyệt đối lớn nhất của logits prefill (fp16 GPU vs fp32 CPU)
Sau lần lệch đầu tiên hai bên sinh từ hai ngữ cảnh khác nhau, nên so tiếp không có nghĩa.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from bench.env import env_info
from engine.config import DEFAULT_MODEL, model_dir
from engine.model import Qwen2
from engine.reference import generate_kvcache
from engine.tokenizer import ChatTokenizer
from tools.compare_layers import run_ours

QUESTIONS = ["Thủ đô của Việt Nam là gì?", "Write a haiku about GPUs.", "1, 2, 3, 4, 5,",
             "Explain KV cache in one sentence.", "What is 17 * 23?", "Kể tên 3 món ăn Huế.",
             "Translate 'good morning' to French.", "Why is the sky blue?",
             "List three prime numbers.", "Viết một câu về sông Mekong.",
             "What does a GPU warp mean?", "Give me a synonym for fast.",
             "Who wrote Hamlet?", "Định nghĩa thuật toán.", "How many legs does a spider have?",
             "Name a famous Vietnamese poet."]


def main() -> None:
    import transformers

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--out", default="results/gpu_agreement.json")
    ap.add_argument("--custom-kernels", action="store_true", help="RMSNorm + GEMV tự viết")
    ap.add_argument("--gemv-max-m", type=int, default=None,
                    help="ngưỡng GEMV/GEMM; 0 = MỌI linear qua GEMM tự viết (kiểm độ khớp GEMM)")
    ap.add_argument("--gemm-version", type=int, default=None)
    ap.add_argument("--engine", action="store_true",
                    help="sinh qua LLMEngine (attention paged tự viết, kernel gộp, CUDA Graph)")
    a = ap.parse_args()
    path = model_dir(a.model)
    tok = ChatTokenizer(path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    gpu = Qwen2.load(path, "cuda", torch.float16)
    if a.custom_kernels:
        gpu.use_custom_kernels()
        if a.gemv_max_m is not None:
            gpu.GEMV_MAX_M = a.gemv_max_m
        if a.gemm_version is not None:
            gpu.gemm_version = a.gemm_version
    rows = []
    eng = None
    for q in QUESTIONS[: a.n]:
        ids = tok.encode_chat([{"role": "user", "content": q}])
        with torch.no_grad():
            ref = hf.generate(torch.tensor([ids]), max_new_tokens=a.tokens, do_sample=False,
                              repetition_penalty=1.0, top_k=None, top_p=None,
                              temperature=None)[0, len(ids):].tolist()
            ref_logits = hf(torch.tensor([ids])).logits[0, -1]
        if a.engine:
            from engine.engine import EngineConfig, LLMEngine
            from engine.sampling import SamplingParams

            if eng is None:
                eng = LLMEngine(EngineConfig(model=a.model, max_batch=8), model=gpu)
            got = eng.generate([ids], SamplingParams(max_tokens=a.tokens))[0].output_ids
        else:
            got = generate_kvcache(gpu, ids, a.tokens)
        _, lg = run_ours(gpu, ids)
        k = next((i for i, (x, y) in enumerate(zip(got, ref)) if x != y), min(len(got), len(ref)))
        rows.append({"q": q, "prefix_match": k, "len_ref": len(ref), "len_got": len(got),
                     "full": got == ref,
                     "logits_maxabs": float((lg.cpu() - ref_logits).abs().max())})
        print(rows[-1], flush=True)
    res = {"env": env_info(), "custom_kernels": a.custom_kernels,
           "engine": a.engine, "gemv_max_m": gpu.GEMV_MAX_M, "gemm_version": gpu.gemm_version, "n": len(rows), "tokens": a.tokens,
           "full_match_frac": sum(r["full"] for r in rows) / len(rows),
           "prefix_match_mean": sum(r["prefix_match"] for r in rows) / len(rows),
           "prefix_match_min": min(r["prefix_match"] for r in rows),
           "argmax_prefill_frac": sum(r["prefix_match"] > 0 for r in rows) / len(rows),
           "logits_maxabs_max": max(r["logits_maxabs"] for r in rows), "rows": rows}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print({k: v for k, v in res.items() if k not in ("rows", "env")})


if __name__ == "__main__":
    main()
