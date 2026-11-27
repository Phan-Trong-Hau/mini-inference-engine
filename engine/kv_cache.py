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
        self._is_free = [True] * num_blocks
        # Khối 16: đếm tham chiếu. Một block có thể thuộc nhiều chuỗi (prefix chung) + cây prefix
        # cache. allocate → ref 1; incref khi chia sẻ; free = giảm ref, về pool khi ref = 0.
        self.ref = [0] * num_blocks

    @property
    def num_free(self) -> int:
        return len(self._free)

    def can_allocate(self, n: int) -> bool:
        return n <= len(self._free)

    def allocate(self, n: int) -> list[int]:
        if n > len(self._free):
            raise MemoryError(f"cần {n} block, còn {len(self._free)}")
        out = [self._free.pop() for _ in range(n)]
        for b in out:
            self._is_free[b] = False
            self.ref[b] = 1
        return out

    def incref(self, blocks: list[int]) -> None:
        for b in blocks:
            if not 0 <= b < self.num_blocks or self._is_free[b]:
                raise RuntimeError(f"incref block {b} không đang được dùng")
            self.ref[b] += 1

    def free(self, blocks: list[int]) -> None:
        """Trả block về pool. Kiểm TỪNG block (không chỉ đếm): trả hai lần, trả block ngoài
        pool, hoặc trùng trong cùng danh sách đều là lỗi logic của scheduler → dừng ngay, vì
        nếu lặng lẽ chấp nhận, hai chuỗi sẽ dùng chung một block và ghi đè KV của nhau."""
        seen = set()
        for b in blocks:
            if not 0 <= b < self.num_blocks:
                raise RuntimeError(f"block {b} ngoài pool")
            if self._is_free[b] or b in seen:
                raise RuntimeError(f"giải phóng block {b} hai lần")
            seen.add(b)
        for b in reversed(blocks):
            self.ref[b] -= 1
            if self.ref[b] == 0:  # chỉ trả về pool khi không còn ai tham chiếu
                self._is_free[b] = True
                self._free.append(b)


def blocks_needed(num_tokens: int, block_size: int) -> int:
    return -(-num_tokens // block_size)


class KVCache:
    def __init__(self, cfg: ModelConfig, num_blocks: int, block_size: int,
                 device: torch.device, dtype: torch.dtype):
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        # +1 block "rác" ở cuối, không bao giờ đưa cho allocator: hàng đệm của CUDA Graph (khối 9)
        # ghi K/V vào đây thay vì đè lên KV của chuỗi thật.
        self.dummy_block = num_blocks
        self.dummy_slot = num_blocks * block_size
        shape = ((num_blocks + 1) * block_size, cfg.num_kv_heads, cfg.head_dim)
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
