"""Sampling: greedy, temperature, top-k, top-p, có seed riêng từng request."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0
    top_k: int = 0  # 0 = tắt
    seed: int | None = None
    stop: tuple[str, ...] = ()
    ignore_eos: bool = False
    json_schema: dict | None = None  # structured output (khối 18, engine/grammar.py)

    def __post_init__(self):
        if self.max_tokens < 1:
            raise ValueError("max_tokens phải ≥ 1")
        if self.temperature < 0:
            raise ValueError("temperature phải ≥ 0")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p phải trong (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k phải ≥ 0")


def sample(logits: torch.Tensor, p: SamplingParams, gen: torch.Generator | None) -> int:
    """logits: [vocab] fp32."""
    if p.temperature == 0:
        return int(torch.argmax(logits))
    logits = logits / p.temperature
    if p.top_k > 0:
        kth = torch.topk(logits, min(p.top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if p.top_p < 1:
        sp, si = torch.sort(probs, descending=True)
        # giữ token nhỏ nhất sao cho tổng xác suất các token đứng trước < top_p
        drop = (sp.cumsum(-1) - sp) >= p.top_p
        sp = sp.masked_fill(drop, 0)
        probs = torch.zeros_like(probs).scatter_(0, si, sp)
    return int(torch.multinomial(probs, 1, generator=gen))
