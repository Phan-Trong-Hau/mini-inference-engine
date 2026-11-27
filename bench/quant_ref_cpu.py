"""Perplexity tham chiếu KHÔNG lượng tử cho model không vừa GPU (3B: fp16 6,2 GB > 4 GB).

uv run python -m bench.quant_ref_cpu --model Qwen/Qwen2.5-3B-Instruct --chunks 4
    → ghi "bf16-cpu" vào results/quant-<model>.json

Chạy forward tham chiếu (PyTorch thuần, SDPA) trên CPU bằng bf16 cho N khúc đầu — đúng các khúc
CTX = 1024 mà bench/quant_eval.py dùng; so với `quant_eval --chunks N` trên cùng N khúc.
bf16 (8 bit định trị) kém chính xác hơn fp16 một chút: delta ở mức < 1% không phân giải được.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from bench.quant_eval import CTX, wikitext_ids
from engine.config import model_dir
from engine.kv_cache import KVCache
from engine.model import AttnMeta, Qwen2
from engine.tokenizer import ChatTokenizer


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--chunks", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    path = model_dir(a.model)
    ids = wikitext_ids(ChatTokenizer(path))
    model = Qwen2.load(path, "cpu", torch.bfloat16)
    kv = KVCache(model.cfg, CTX // 16, 16, torch.device("cpu"), torch.bfloat16)
    nll, n = 0.0, 0
    t0 = time.perf_counter()
    for c in range(a.chunks):
        x = torch.tensor(ids[c * CTX:(c + 1) * CTX])
        meta = AttnMeta.build([(CTX, CTX, list(range(CTX // 16)))], 16, torch.device("cpu"))
        h = model.forward(x, torch.arange(CTX), meta, kv.k, kv.v, return_hidden=True)[:-1]
        for i in range(0, h.shape[0], 256):
            lp = F.log_softmax(model.logits(h[i:i + 256]), -1)
            nll -= lp.gather(1, x[1:][i:i + 256, None]).sum().item()
        n += CTX - 1
        print(c, round(math.exp(nll / n), 4), round(time.perf_counter() - t0), "s", flush=True)
    f = Path(f"results/quant-{a.model.split('/')[-1]}.json")
    res = json.loads(f.read_text()) if f.exists() else {"variants": {}}
    res.setdefault("variants", {})[f"bf16-cpu@{a.chunks}chunks"] = {
        "ppl": round(math.exp(nll / n), 4), "tokens": n, "seconds": round(time.perf_counter() - t0)}
    f.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
