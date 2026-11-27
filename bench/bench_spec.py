"""Speculative decoding (khối 18): đích Qwen2.5-1.5B INT8 + nháp Qwen2.5-0.5B INT4 (AWQ, head INT8).

uv run python -m bench.bench_spec    → results/spec.json

Ngân sách VRAM tính trước: docs/notes/vram-budget.md (fp16 + fp16 = 4 076 MB không vừa).
So với đích chạy MỘT MÌNH qua đúng đường graph decode (`generate_target_only`), batch 1.
Greedy: k ∈ {1..6} + kiểm từng token trùng với đích một mình; temperature 0,8: k = 4.
8 prompt chat, 128 token output mỗi prompt (dừng ở EOS nếu có). tok/s = tổng token / tổng giây.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from bench.env import env_info, gpu_snapshot
from engine.config import model_dir
from engine.model import Qwen2
from engine.speculative import SpeculativeDecoder
from engine.tokenizer import ChatTokenizer

PROMPTS = ["Explain what a KV cache is in a transformer.", "Write a short poem about rain.",
           "List three tips for writing clean Python code.", ("What is the capital of Japan "
           "and why is it famous?"), "Describe how a GPU differs from a CPU.",
           "Give me a recipe for fried rice.", "Summarize the plot of Romeo and Juliet.",
           "Thủ đô của Việt Nam là gì? Giới thiệu ngắn."]


def load_pair():
    awq = Path("results/raw/awq-Qwen2.5-0.5B-Instruct-int4.pt")
    scales = torch.load(awq, weights_only=True) if awq.exists() else None
    target = Qwen2.load_quantized(model_dir("Qwen/Qwen2.5-1.5B-Instruct"), 8)
    target.use_custom_kernels()
    draft = Qwen2.load_quantized(model_dir("Qwen/Qwen2.5-0.5B-Instruct"), 4, awq_scales=scales,
                                 head_bits=8)
    draft.use_custom_kernels()
    return target, draft, scales is not None


def run(sd, prompts, fn, **kw):
    """Chạy hai lần, lấy lần hai: lần đầu ghi CUDA Graph cho các bucket (số hàng, ngữ cảnh) mới
    — ~0,1 s mỗi graph, nếu tính vào sẽ làm sai số (bẫy khối 17)."""
    _run(sd, prompts, fn, **kw)
    return _run(sd, prompts, fn, **kw)


def _run(sd, prompts, fn, **kw):
    toks = secs = dsecs = 0
    outs, acc = [], []
    for p in prompts:
        r = fn(p, **kw)
        toks += len(r.tokens)
        secs += r.seconds
        dsecs += r.seconds - r.prefill_s
        outs.append(r.tokens)
        if r.drafted:
            acc.append((r.accepted, r.drafted, r.rounds))
    out = {"tok_s": round(toks / secs, 2), "tokens": toks, "seconds": round(secs, 3),
           "decode_tok_s": round((toks - len(prompts)) / dsecs, 2)}
    if acc:
        a, d, rd = map(sum, zip(*acc))
        out.update(acceptance=round(a / d, 3), tokens_per_round=round(toks / rd, 2))
    return out, outs


def main():
    tok = ChatTokenizer(model_dir("Qwen/Qwen2.5-0.5B-Instruct"))
    target, draft, awq = load_pair()
    eos = target.cfg.eos_token_ids
    sd = SpeculativeDecoder(target, draft, max_len=1024)
    prompts = [tok.encode_chat([{"role": "user", "content": p}]) for p in PROMPTS]
    res = {"env": env_info(), "gpu_before": gpu_snapshot(), "draft_awq": awq,
           "weights_MiB": {"target_1.5B_int8": round(target.weight_nbytes() / 2**20, 1),
                           "draft_0.5B_int4": round(draft.weight_nbytes() / 2**20, 1)},
           "max_alloc_MiB": None, "greedy": {}, "sampled": {}}
    base, base_out = run(sd, prompts, sd.generate_target_only, max_tokens=128, eos=eos)
    res["greedy"]["target_only"] = base
    print("target only", base, flush=True)
    for k in range(1, 7):
        r, outs = run(sd, prompts, sd.generate, max_tokens=128, k=k, eos=eos)
        r["speedup"] = round(r["tok_s"] / base["tok_s"], 3)
        r["decode_speedup"] = round(r["decode_tok_s"] / base["decode_tok_s"], 3)
        r["prompts_identical_to_target"] = sum(a == b for a, b in zip(outs, base_out))
        res["greedy"][f"k{k}"] = r
        print("greedy k", k, r, flush=True)
    sb, _ = run(sd, prompts, sd.generate_target_only, max_tokens=128, temperature=0.8, eos=eos)
    res["sampled"]["target_only"] = sb
    for k in (2, 3):
        r, _ = run(sd, prompts, sd.generate, max_tokens=128, k=k, temperature=0.8, eos=eos)
        r["speedup"] = round(r["tok_s"] / sb["tok_s"], 3)
        r["decode_speedup"] = round(r["decode_tok_s"] / sb["decode_tok_s"], 3)
        res["sampled"][f"k{k}"] = r
        print("temp 0.8 k", k, r, flush=True)
    res["max_alloc_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    res["gpu_after"] = gpu_snapshot()
    Path("results/spec.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(res["weights_MiB"], res["max_alloc_MiB"])


if __name__ == "__main__":
    main()
