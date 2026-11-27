"""So hidden state từng layer của engine với HF transformers để khoanh vùng lỗi.

uv run python -m tools.compare_layers --prompt "Thủ đô của Việt Nam là gì?"

In ra sai số tuyệt đối lớn nhất sau embedding, sau từng layer và ở logits. Layer đầu tiên
có sai số nhảy vọt là nơi có lỗi.
"""

from __future__ import annotations

import argparse

import torch

from engine.config import DEFAULT_MODEL, model_dir
from engine.model import AttnMeta, Qwen2, rms_norm
from engine.tokenizer import ChatTokenizer


def run_ours(model: Qwen2, ids: list[int]) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Prefill một chuỗi trong KV cache tạm; trả (trace, logits token cuối)."""
    c, n, bs = model.cfg, len(ids), 16
    nblk = -(-n // bs)
    shape = (nblk * bs, c.num_kv_heads, c.head_dim)
    kc = [torch.zeros(shape, dtype=model.dtype, device=model.device) for _ in range(c.num_layers)]
    vc = [torch.zeros_like(t) for t in kc]
    meta = AttnMeta.build([(n, n, list(range(nblk)))], bs, model.device)
    trace: list[torch.Tensor] = []
    logits = model.forward(torch.tensor(ids, device=model.device),
                           torch.arange(n, device=model.device), meta, kc, vc, trace=trace)
    return trace, logits[0]


def compare(model: Qwen2, hf, ids: list[int]) -> list[tuple[str, float]]:
    """Trả [(tên, max|ours-hf|)] cho embedding, từng layer, final norm, logits."""
    trace, logits = run_ours(model, ids)
    with torch.no_grad():
        out = hf(torch.tensor([ids]), output_hidden_states=True)
    hs = [h[0] for h in out.hidden_states]  # num_layers+1; phần tử cuối đã qua final norm
    rows = [("embedding", (trace[0] - hs[0]).abs().max().item())]
    for i in range(1, model.cfg.num_layers):
        rows.append((f"layer {i - 1}", (trace[i] - hs[i]).abs().max().item()))
    last = rms_norm(trace[-1], model.w["norm.weight"], model.cfg.rms_norm_eps)
    rows.append((f"layer {model.cfg.num_layers - 1} + norm", (last - hs[-1]).abs().max().item()))
    rows.append(("logits[-1]", (logits - out.logits[0, -1]).abs().max().item()))
    return rows


def main() -> None:
    import transformers

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default="Thủ đô của Việt Nam là gì?")
    a = ap.parse_args()
    path = model_dir(a.model)
    model = Qwen2.load(path, "cpu", torch.float32)
    hf = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    tok = ChatTokenizer(path)
    ids = tok.encode_chat([{"role": "user", "content": a.prompt}])
    print(f"{len(ids)} token")
    for name, err in compare(model, hf, ids):
        print(f"{name:>22}  max|Δ| = {err:.3e}")


if __name__ == "__main__":
    main()
