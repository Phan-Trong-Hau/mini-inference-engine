"""Kernel CUDA C++ tự viết (csrc/), nạp bằng torch.utils.cpp_extension.load (JIT).

Lần đầu `import` sẽ biên dịch (~1–2 phút) vào build/ext/; các lần sau dùng lại nếu nguồn không đổi.
Biên dịch cho sm_75 (GTX 1650), CUDA Toolkit 13.2 (ADR-0001).

    from engine import ops
    y = ops.rmsnorm(x, w, 1e-6)
"""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
CSRC = ROOT / "csrc"
SOURCES = [CSRC / "ext.cpp", CSRC / "kernels/rmsnorm.cu", CSRC / "kernels/softmax.cu",
           CSRC / "kernels/reduce_op.cu", CSRC / "kernels/gemv.cu",
           CSRC / "kernels/gemm.cu", CSRC / "kernels/attn_decode.cu",
           CSRC / "kernels/attn_prefill.cu", CSRC / "kernels/fused.cu",
           CSRC / "kernels/qgemv.cu", CSRC / "kernels/sampling.cu"]


@cache
def _ext():
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.2")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    from torch.utils.cpp_extension import load

    build = ROOT / "build/ext"
    build.mkdir(parents=True, exist_ok=True)
    return load(name="mie_ops", sources=[str(s) for s in SOURCES], build_directory=str(build),
                extra_cuda_cflags=["-O3", "-lineinfo", "--use_fast_math"],
                extra_cflags=["-O3"], verbose=False)


def available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        _ext()
        return True
    except Exception:  # noqa: BLE001
        return False


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return _ext().rmsnorm(x, w, eps)


def softmax(x: torch.Tensor, online: bool = True) -> torch.Tensor:
    return _ext().softmax(x, online)


def reduce_sum(x: torch.Tensor, version: int = 4) -> torch.Tensor:
    return _ext().reduce_sum(x, version)


def gemv(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None, version: int = 3,
         split_k: int = 0) -> torch.Tensor:
    """y = x·wᵀ + b cho x [M ≤ 8, K] fp16, w [N, K] fp16 (bố trí của F.linear)."""
    return _ext().gemv(x, w, b, version, split_k)


def gemv_colmajor(x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor | None = None
                  ) -> torch.Tensor:
    return _ext().gemv_colmajor(x, wt, b)


def gemm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None, version: int = 4,
         tile: int = 0) -> torch.Tensor:
    """y = x·wᵀ + b, x [M, K] fp16, w [N, K] fp16; tích luỹ fp32 (v5: HFMA2 từng đoạn). Khối 8."""
    return _ext().gemm(x, w, b, version, tile)


def attn_decode(q, k_cache, v_cache, block_tables, ctx_lens, block_size: int, max_ctx: int,
                scale: float, splits: int = 0) -> torch.Tensor:
    """Paged decode attention (khối 10): q [B, H, D] → [B, H, D]. splits 0 = tự chọn theo max_ctx."""
    return _ext().attn_decode(q, k_cache, v_cache, block_tables, ctx_lens, block_size, max_ctx,
                              scale, splits)


def attn_prefill(q, k_cache, v_cache, cu_q, ctx_lens, block_tables, block_size: int, max_n: int,
                 scale: float) -> torch.Tensor:
    """Prefill attention kiểu FlashAttention trên pool KV phân trang (khối 10): q [T, H, D]."""
    return _ext().attn_prefill(q, k_cache, v_cache, cu_q, ctx_lens, block_tables, block_size,
                               max_n, scale)


def rope_kv_write(qkv, cos, sin, slots, k_cache, v_cache, num_heads: int) -> torch.Tensor:
    """qkv [T, (H+2KVH)·D] → q xoay [T, H, D]; k xoay, v ghi vào pool tại slots (khối 11)."""
    return _ext().rope_kv_write(qkv, cos, sin, slots, k_cache, v_cache, num_heads)


def add_rmsnorm(x, d, w, eps: float) -> torch.Tensor:
    """x += d TẠI CHỖ; trả RMSNorm(x)·w (khối 11)."""
    return _ext().add_rmsnorm(x, d, w, eps)


def silu_mul(gu) -> torch.Tensor:
    """[T, 2I] (gate|up) → silu(gate)·up [T, I] (khối 11)."""
    return _ext().silu_mul(gu)


def qgemv_int4(x, wq, sz, b=None, group: int = 128, version: int = 0, split_k: int = 0):
    """y = x·Ŵᵀ + b, Ŵ INT4 group-wise (quant/pack.py), x [M ≤ 8, K] fp16 (khối 13)."""
    return _ext().qgemv_int4(x, wq, sz, b, group, version, split_k)


def qgemv_int8(x, wq, scale, b=None, version: int = 0, split_k: int = 0):
    """y = x·Ŵᵀ + b, Ŵ INT8 per-channel; version 1 = dp4a (x lượng tử int8 per-token)."""
    return _ext().qgemv_int8(x, wq, scale, b, version, split_k)


def dequant_int4(wq, sz, group: int = 128):
    return _ext().dequant_int4(wq, sz, group)


def dequant_int8(wq, scale):
    return _ext().dequant_int8(wq, scale)


def sample_tokens(logits, temp, top_k, top_p, seed, offset):
    """Sampling cả batch trên GPU (khối 15): logits [B, V] fp32; temp/top_p fp32 [B], top_k
    int32 [B] (0 = tắt), seed/offset int64 [B] → token int64 [B] (trên GPU, không đồng bộ)."""
    return _ext().sample_tokens(logits, temp, top_k, top_p, seed, offset)


def philox_u64(seed, offset):
    return _ext().philox_u64(seed, offset)


@cache
def host():
    """Extension C++ CPU thuần cho phần việc host (khối 17): csrc/host/decode_inputs.cpp."""
    from torch.utils.cpp_extension import load

    build = ROOT / "build/host"
    build.mkdir(parents=True, exist_ok=True)
    return load(name="mie_host", sources=[str(CSRC / "host/decode_inputs.cpp")],
                build_directory=str(build), extra_cflags=["-O3"], verbose=False)
