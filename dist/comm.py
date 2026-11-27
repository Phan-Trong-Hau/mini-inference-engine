"""All-reduce / all-gather giữa N tiến trình CPU qua một vùng shared memory.

Mỗi rank có một "hộp thư" buf[rank] (float32, n_max phần tử) trong cùng một vùng
`multiprocessing.shared_memory`. Một bước của thuật toán = mỗi rank đọc một khúc của hàng xóm rồi
cùng chờ ở `Barrier` — giống hệt cấu trúc "gửi khúc cho rank kế, đồng bộ" của NCCL ring, chỉ khác
đường truyền là bộ nhớ chung thay vì NVLink/PCIe.

Ring (reduce-scatter + all-gather, mỗi pha N−1 bước, mỗi bước chuyển n/N phần tử):
    reduce-scatter bước s: rank r cộng khúc c = (r − s − 1) mod N của rank r−1 vào khúc c của mình.
        Cùng bước đó rank r−1 đang ghi khúc (r − s − 2) ≠ c → không có race.
        Sau N−1 bước, rank r giữ tổng đủ N rank ở khúc (r + 1) mod N.
    all-gather bước s: rank r chép khúc (r − s) mod N từ rank r−1 (đã đủ từ bước trước).
Tree (reduce về rank 0 theo cây nhị phân, rồi phát lại): 2·⌈log2 N⌉ bước, mỗi bước chuyển cả n.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np


@dataclass
class CommSpec:
    """Thông tin để mỗi tiến trình con nối vào cùng vùng nhớ (truyền được qua pickle)."""
    shm_name: str
    world: int
    n_max: int


def create(world: int, n_max: int) -> tuple[shared_memory.SharedMemory, CommSpec]:
    shm = shared_memory.SharedMemory(create=True, size=world * n_max * 4)
    return shm, CommSpec(shm.name, world, n_max)


def chunk_bounds(n: int, world: int) -> list[tuple[int, int]]:
    """Chia n phần tử thành `world` khúc gần đều (khúc đầu dài hơn 1 nếu không chia hết)."""
    base, rem = divmod(n, world)
    out, lo = [], 0
    for i in range(world):
        hi = lo + base + (1 if i < rem else 0)
        out.append((lo, hi))
        lo = hi
    return out


class Comm:
    def __init__(self, spec: CommSpec, rank: int, barrier):
        self.spec, self.rank, self.world, self.barrier = spec, rank, spec.world, barrier
        self._shm = shared_memory.SharedMemory(name=spec.shm_name)
        self.buf = np.ndarray((spec.world, spec.n_max), dtype=np.float32, buffer=self._shm.buf)
        self.steps = 0  # số lần đồng bộ (để kiểm mô hình α–β)

    def close(self) -> None:
        del self.buf
        self._shm.close()

    def _sync(self) -> None:
        self.barrier.wait()
        self.steps += 1

    def _load(self, x: np.ndarray) -> int:
        n = x.size
        if n > self.spec.n_max:
            raise ValueError(f"tensor {n} phần tử > n_max {self.spec.n_max}")
        self.buf[self.rank, :n] = x.reshape(-1)
        self._sync()  # mọi rank đã nạp xong trước khi ai đọc của ai
        return n

    def all_reduce(self, x: np.ndarray, algo: str = "ring") -> np.ndarray:
        if self.world == 1:
            return x.copy()
        n = self._load(x)
        if algo == "ring":
            self._ring(n)
        elif algo == "tree":
            self._tree(n)
        else:
            raise ValueError(algo)
        out = self.buf[self.rank, :n].copy().reshape(x.shape)
        self._sync()  # không ai ghi đè hộp thư trước khi mọi rank chép xong
        return out

    def _ring(self, n: int) -> None:
        w, r, b = self.world, self.rank, self.buf
        ch = chunk_bounds(n, w)
        left = (r - 1) % w
        for s in range(w - 1):
            lo, hi = ch[(r - s - 1) % w]
            b[r, lo:hi] += b[left, lo:hi]
            self._sync()
        for s in range(w - 1):
            lo, hi = ch[(r - s) % w]
            b[r, lo:hi] = b[left, lo:hi]
            self._sync()

    def _tree(self, n: int) -> None:
        w, r, b = self.world, self.rank, self.buf
        levels = math.ceil(math.log2(w))
        for lv in range(levels):  # reduce: ở mức lv, rank chia hết cho 2^(lv+1) nhận từ r + 2^lv
            step = 1 << lv
            if r % (2 * step) == 0 and r + step < w:
                b[r, :n] += b[r + step, :n]
            self._sync()
        for lv in reversed(range(levels)):  # broadcast ngược cây
            step = 1 << lv
            if r % (2 * step) == step:
                b[r, :n] = b[r - step, :n]
            self._sync()

    def all_gather(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        """Nối phần của mọi rank theo `axis` (mọi rank cùng shape)."""
        if self.world == 1:
            return x.copy()
        n = self._load(x)
        parts = [self.buf[i, :n].copy().reshape(x.shape) for i in range(self.world)]
        self._sync()
        return np.concatenate(parts, axis=axis)
