"""KV cache phân trang (paged): một pool block cố định, mỗi chuỗi giữ một block table."""

from __future__ import annotations

import torch

from engine.config import ModelConfig


class BlockAllocator:
    def __init__(self, num_blocks: int):
        if num_blocks <= 0:
            raise ValueError("num_blocks phải > 0")
        self.num_blocks = num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))  # pop() trả block nhỏ nhất trước

    @property
    def num_free(self) -> int:
        return len(self._free)

    def can_allocate(self, n: int) -> bool:
        return n <= len(self._free)

    def allocate(self, n: int) -> list[int]:
        if n > len(self._free):
            raise MemoryError(f"cần {n} block, còn {len(self._free)}")
        return [self._free.pop() for _ in range(n)]

    def free(self, blocks: list[int]) -> None:
        self._free.extend(reversed(blocks))
        if len(self._free) > self.num_blocks:
            raise RuntimeError("giải phóng block hai lần")


def blocks_needed(num_tokens: int, block_size: int) -> int:
    return -(-num_tokens // block_size)


class KVCache:
    def __init__(self, cfg: ModelConfig, num_blocks: int, block_size: int,
                 device: torch.device, dtype: torch.dtype):
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        shape = (num_blocks * block_size, cfg.num_kv_heads, cfg.head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.num_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.num_layers)]

    @staticmethod
    def bytes_per_token(cfg: ModelConfig, dtype: torch.dtype) -> int:
        elem = torch.tensor([], dtype=dtype).element_size()
        return 2 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * elem

    @classmethod
    def auto_num_blocks(cls, cfg: ModelConfig, block_size: int, dtype: torch.dtype,
                        device: torch.device, gpu_fraction: float = 0.85,
                        reserve_bytes: int = 600 << 20) -> int:
        """Số block vừa với VRAM còn trống, chừa chỗ cho activation và logits."""
        if device.type != "cuda":
            return 2048
        free, total = torch.cuda.mem_get_info(device)
        budget = min(free - reserve_bytes, int(total * gpu_fraction) - (total - free))
        per_block = cls.bytes_per_token(cfg, dtype) * block_size
        n = budget // per_block
        if n < 16:
            raise MemoryError(f"không đủ VRAM cho KV cache (còn {free >> 20} MiB)")
        return int(n)
