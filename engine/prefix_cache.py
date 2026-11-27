"""Prefix cache dạng radix tree theo block (khối 16).

Ý tưởng (đọc thiết kế RadixAttention của SGLang; code tự viết): nhiều request có chung tiền tố
(system prompt, lịch sử hội thoại, few-shot). K/V của tiền tố chỉ phụ thuộc vào CÁC TOKEN của
tiền tố (attention nhân quả) → tính một lần, các request sau dùng lại đúng các block KV đó.

Cấu trúc: mỗi nút cây = MỘT block đầy (block_size token) của KV. Khoá của cạnh = bộ token của block
đó; đường từ gốc tới nút = tiền tố. Nút giữ một THAM CHIẾU tới block (allocator đếm tham chiếu).

Bất biến an toàn:
1. Chỉ block ĐẦY mới vào cây → không bao giờ có hai chuỗi cùng GHI vào một block: chuỗi dùng lại
   tiền tố chỉ ghi KV ở vị trí ≥ num_computed, tức trong block mới cấp riêng cho nó.
2. Khớp tối đa ⌊(len − 1) / bs⌋ block → luôn còn ≥ 1 token để tính (cần logits của token cuối).
   Hệ quả: không cần copy-on-write cho block cuối (block cuối của prompt luôn được tính lại vào
   block riêng). Cái giá: khi prompt dài đúng bội block_size, tính lại tối đa bs token.
3. Đuổi (evict) chỉ nút LÁ có ref == 1 (chỉ cây giữ) — block đang được chuỗi nào dùng thì ref ≥ 2.
   Thứ tự LRU theo lần truy cập cuối.
"""

from __future__ import annotations

import heapq
import itertools

from engine.kv_cache import BlockAllocator


class _Node:
    __slots__ = ("block", "children", "key", "last", "parent")

    def __init__(self, key: tuple[int, ...] | None, block: int, parent: _Node | None):
        self.key, self.block, self.parent = key, block, parent
        self.children: dict[tuple[int, ...], _Node] = {}
        self.last = 0


class RadixPrefixCache:
    def __init__(self, allocator: BlockAllocator, block_size: int):
        self.alloc = allocator
        self.bs = block_size
        self.root = _Node(None, -1, None)
        self._clock = itertools.count(1)
        self.num_nodes = 0
        self.stats = {"lookups": 0, "hit_tokens": 0, "query_tokens": 0, "evicted": 0,
                      "inserted": 0}

    def _chunks(self, tokens: list[int], n_blocks: int):
        bs = self.bs
        for i in range(n_blocks):
            yield tuple(tokens[i * bs:(i + 1) * bs])

    def match(self, tokens: list[int]) -> list[int]:
        """Block của tiền tố dài nhất đã có trong cây (≤ ⌊(len−1)/bs⌋ block). Tăng tham chiếu
        cho người gọi — người gọi phải `allocator.free` chúng khi xong (như block của riêng nó)."""
        limit = (len(tokens) - 1) // self.bs
        node, out = self.root, []
        now = next(self._clock)
        for key in self._chunks(tokens, limit):
            child = node.children.get(key)
            if child is None:
                break
            child.last = now
            out.append(child.block)
            node = child
        self.alloc.incref(out)
        self.stats["lookups"] += 1
        self.stats["hit_tokens"] += len(out) * self.bs
        self.stats["query_tokens"] += len(tokens)
        return out

    def insert(self, tokens: list[int], blocks: list[int]) -> None:
        """Đưa các block ĐẦY của (tokens, blocks) vào cây. tokens[i·bs:(i+1)·bs] phải đã có KV
        trong blocks[i]. Nút đã tồn tại (chuỗi khác tính trùng cùng lúc) giữ block cũ."""
        n = min(len(tokens) // self.bs, len(blocks))
        node = self.root
        now = next(self._clock)
        for i, key in enumerate(self._chunks(tokens, n)):
            child = node.children.get(key)
            if child is None:
                child = _Node(key, blocks[i], node)
                node.children[key] = child
                self.alloc.incref([blocks[i]])  # tham chiếu của cây
                self.num_nodes += 1
                self.stats["inserted"] += 1
            child.last = now
            node = child

    def evictable(self) -> int:
        return sum(1 for n in self._iter() if not n.children and self.alloc.ref[n.block] == 1)

    def _iter(self):
        st = list(self.root.children.values())
        while st:
            n = st.pop()
            yield n
            st.extend(n.children.values())

    def evict(self, need: int) -> int:
        """Giải phóng tối đa `need` block bằng cách bỏ lá LRU không ai dùng. Trả số đã giải phóng."""
        heap = [(n.last, id(n), n) for n in self._iter()
                if not n.children and self.alloc.ref[n.block] == 1]
        heapq.heapify(heap)
        freed = 0
        while heap and freed < need:
            _, _, n = heapq.heappop(heap)
            if n.children or self.alloc.ref[n.block] != 1:
                continue
            del n.parent.children[n.key]
            self.alloc.free([n.block])
            self.num_nodes -= 1
            freed += 1
            p = n.parent
            if p is not self.root and not p.children and self.alloc.ref[p.block] == 1:
                heapq.heappush(heap, (p.last, id(p), p))  # cha thành lá → ứng viên kế
        self.stats["evicted"] += freed
        return freed

    def clear(self) -> None:
        while self.evict(1 << 30):
            pass

    def check(self) -> None:
        """Kiểm bất biến (test): mọi nút trỏ tới block đang dùng, ref ≥ 1, không block trùng."""
        seen = set()
        for n in self._iter():
            assert 0 <= n.block < self.alloc.num_blocks
            assert not self.alloc._is_free[n.block], f"cây giữ block đã giải phóng {n.block}"
            assert self.alloc.ref[n.block] >= 1
            assert n.block not in seen, f"block {n.block} ở hai nút"
            seen.add(n.block)
