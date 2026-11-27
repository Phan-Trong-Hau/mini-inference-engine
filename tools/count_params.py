"""Đếm tham số, FLOP và byte mỗi bước decode của Qwen2 — tính tay từ config và đối chiếu file.

uv run python -m tools.count_params [--model Qwen/Qwen2.5-1.5B-Instruct]
"""

from __future__ import annotations

import argparse
import json

from safetensors import safe_open

from engine.config import DEFAULT_MODEL, ModelConfig, model_dir


def by_hand(c: ModelConfig) -> dict[str, int]:
    """Công thức tính tay; xem docs/notes/qwen2.md mục 3."""
    h, i, d = c.hidden_size, c.intermediate_size, c.head_dim
    q_out, kv_out = c.num_heads * d, c.num_kv_heads * d
    embed = c.vocab_size * h
    attn = (h * q_out + q_out) + 2 * (h * kv_out + kv_out) + q_out * h  # q,k,v có bias; o không
    mlp = 3 * h * i
    norms = 2 * h
    layer = attn + mlp + norms
    lm_head = 0 if c.tie_word_embeddings else c.vocab_size * h
    total = embed + c.num_layers * layer + h + lm_head
    # số phần tử trọng số tham gia nhân ma trận mỗi token (lm_head dùng lại embedding nếu tie)
    matmul = c.num_layers * (h * q_out + 2 * h * kv_out + q_out * h + mlp) + c.vocab_size * h
    return {"embed": embed, "per_layer": layer, "attn_per_layer": attn, "mlp_per_layer": mlp,
            "total": total, "matmul_params": matmul}


def from_file(path) -> int:
    n = 0
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(str(f), "pt") as sf:
            for k in sf.keys():  # noqa: SIM118 (safe_open không iterable)
                p = 1
                for s in sf.get_slice(k).get_shape():
                    p *= s
                n += p
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ctx", type=int, default=512, help="độ dài ngữ cảnh để tính FLOP attention")
    a = ap.parse_args()
    path = model_dir(a.model)
    c = ModelConfig.from_dir(path)
    hand = by_hand(c)
    real = from_file(path)
    d = c.head_dim
    attn_flop = c.num_layers * 2 * 2 * c.num_heads * d * a.ctx  # QK^T và PV, mỗi token mới
    res = {
        **hand,
        "file_total": real,
        "rel_err_%": round(100 * (hand["total"] - real) / real, 4),
        "flop_per_token_matmul": 2 * hand["matmul_params"],
        f"flop_per_token_attn_ctx{a.ctx}": attn_flop,
        "decode_bytes_weights_fp16": 2 * hand["matmul_params"],
        "kv_bytes_per_token_fp16": 2 * c.num_layers * c.num_kv_heads * d * 2,
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
