"""Cấu hình model (đọc từ config.json của HF) và đường dẫn tới model trong cache."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position: int
    tie_word_embeddings: bool
    eos_token_ids: tuple[int, ...]

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @classmethod
    def from_dir(cls, path: Path) -> "ModelConfig":
        c = json.loads((path / "config.json").read_text())
        if c.get("model_type") != "qwen2":
            raise ValueError(f"chỉ hỗ trợ qwen2, nhận {c.get('model_type')}")
        eos = {c["eos_token_id"]} if isinstance(c["eos_token_id"], int) else set(c["eos_token_id"])
        gen = path / "generation_config.json"
        if gen.exists():
            g = json.loads(gen.read_text()).get("eos_token_id", [])
            eos |= {g} if isinstance(g, int) else set(g)
        return cls(
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=c["num_key_value_heads"],
            rms_norm_eps=c["rms_norm_eps"],
            rope_theta=c["rope_theta"],
            max_position=c["max_position_embeddings"],
            tie_word_embeddings=c.get("tie_word_embeddings", False),
            eos_token_ids=tuple(sorted(eos)),
        )


def model_dir(name_or_path: str = DEFAULT_MODEL) -> Path:
    p = Path(name_or_path)
    if p.is_dir():
        return p
    return Path(snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors", "*.txt"]))
