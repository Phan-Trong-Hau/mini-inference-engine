"""Mô hình chi phí α–β cho all-reduce (Hockney): truyền m byte tốn α + m·β.

ring:  2(N−1)·α + 2·(N−1)/N · n·β      (băng thông tối ưu, độ trễ tuyến tính theo N)
tree:  2·⌈log2 N⌉·(α + n·β)            (độ trễ log N, nhưng mỗi bước chuyển cả n)

Điểm hoà: tree thắng khi n nhỏ (α chiếm ưu thế), ring thắng khi n lớn.
"""

from __future__ import annotations

import math


def ring_time(n_bytes: float, world: int, alpha: float, beta: float) -> float:
    return 2 * (world - 1) * alpha + 2 * (world - 1) / world * n_bytes * beta


def tree_time(n_bytes: float, world: int, alpha: float, beta: float) -> float:
    return 2 * math.ceil(math.log2(world)) * (alpha + n_bytes * beta)


def crossover_bytes(world: int, alpha: float, beta: float) -> float:
    """n mà ring = tree (với N > 2); dưới ngưỡng tree nhanh hơn."""
    L = math.ceil(math.log2(world))
    num = 2 * L * alpha - 2 * (world - 1) * alpha
    den = 2 * (world - 1) / world * beta - 2 * L * beta
    return num / den if den != 0 else math.inf


# Phần cứng tham khảo (spec công bố, một chiều): dùng cho câu hỏi "khi nào TP đáng".
LINKS = {
    "nvlink_a100": {"alpha": 5e-6, "beta": 1 / 300e9},   # ~300 GB/s/chiều (NVLink 3, 12 link)
    "pcie4_x16": {"alpha": 10e-6, "beta": 1 / 25e9},     # ~25 GB/s thực tế
    "pcie3_x8_laptop": {"alpha": 10e-6, "beta": 1 / 7e9},
}


def tp_decode_comm_time(hidden: int, layers: int, batch: int, world: int, link: str,
                        dtype_bytes: int = 2) -> float:
    """Thời gian all-reduce mỗi bước decode của TP kiểu Megatron: 2 all-reduce/layer
    (sau o_proj và sau down_proj), mỗi cái batch·hidden phần tử."""
    p = LINKS[link]
    n = batch * hidden * dtype_bytes
    return 2 * layers * ring_time(n, world, p["alpha"], p["beta"])


def tp_decode_compute_time(weight_bytes: float, world: int, dram_bw: float) -> float:
    """Decode memory-bound: mỗi GPU đọc 1/N trọng số."""
    return weight_bytes / world / dram_bw
