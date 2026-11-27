"""CUDA Graphs cho bước decode (khối 9, tuần 19).

Vấn đề: decode batch 1 tốn ~11 ms/bước nhưng kernel chỉ chiếm ~6 ms; phần còn lại là Python + ~400
lần launch kernel (mỗi lần vài µs phía CPU, GPU ngồi chờ giữa các kernel). CUDA Graph ghi lại cả
chuỗi kernel một lần rồi phát lại bằng MỘT lời gọi `replay()`: không Python, không launch từng cái.

Ràng buộc của graph (và cách xử lý ở đây):
1. Shape cố định → **bucket** theo số chuỗi B ∈ {1, 2, 4, 8, 16, 32} và độ dài ngữ cảnh tối đa
   C ∈ {256, 512, 1024, 2048, 4096}; đệm batch thật lên bucket.
2. Con trỏ cố định → mọi đầu vào nằm trong **tensor tĩnh** cấp một lần, mỗi bước chỉ `copy_` giá trị
   mới vào (bẫy weeks/Q2.md: graph giữ con trỏ cũ nếu tensor bị cấp lại).
3. Không đồng bộ / không shape động trong lúc ghi → attention decode dùng nhánh `decode_only`
   (không boolean-mask indexing), `inv_freq` đã nằm sẵn trên GPU.
4. Hàng đệm (chuỗi giả) phải ghi KV vào đâu đó vô hại → **slot rác** riêng ở cuối pool KV
   (KVCache cấp thêm một block không bao giờ đưa cho allocator).

Khối 11 thay attention gom K/V bằng kernel paged → bỏ được chiều bucket C.
"""

from __future__ import annotations

import torch

from engine.model import AttnMeta, Qwen2

BATCH_BUCKETS = (1, 2, 4, 8, 16, 32)
CTX_BUCKETS = (64, 128, 256, 512, 1024, 2048, 4096)


def bucket(x: int, buckets: tuple[int, ...]) -> int | None:
    for b in buckets:
        if x <= b:
            return b
    return None


class _Graph:
    def __init__(self, model: Qwen2, kv, B: int, C: int, pool, ctx_paged: bool):
        dev = model.device
        self.B, self.C = B, C
        L = torch.long
        dummy = kv.dummy_slot
        self.ids = torch.zeros(B, dtype=L, device=dev)
        self.pos = torch.zeros(B, dtype=L, device=dev)
        self.slot = torch.full((B,), dummy, dtype=L, device=dev)
        self.ctx_paged = ctx_paged
        if ctx_paged:  # khối 11: kernel paged đọc block table + độ dài, không cần C
            nb = C // kv.block_size
            self.block_tables = torch.full((B, nb), kv.dummy_block, dtype=torch.int32, device=dev)
            self.ctx_lens = torch.ones(B, dtype=torch.int32, device=dev)
            meta_kw = {"block_tables": self.block_tables, "ctx_lens": self.ctx_lens,
                       "max_ctx": C}
            self.kv_slots = self.mask = None
        else:
            self.kv_slots = torch.full((B, C), dummy, dtype=L, device=dev)
            self.mask = torch.zeros(B, 1, 1, C, dtype=torch.bool, device=dev)
            self.mask[:, 0, 0, 0] = True
            meta_kw = {}
        ar = torch.arange(B, dtype=L, device=dev)
        self.meta = AttnMeta(slot_mapping=self.slot, q_index=ar.view(B, 1), kv_slots=self.kv_slots,
                             mask=self.mask, q_valid=torch.ones(B, 1, dtype=torch.bool, device=dev),
                             last_index=ar, decode_only=True, block_size=kv.block_size, **meta_kw)
        k, v = kv.k, kv.v
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):  # khởi động ngoài graph: cấp workspace, nạp module lười
            for _ in range(2):
                model.forward(self.ids, self.pos, self.meta, k, v)
        torch.cuda.current_stream().wait_stream(s)
        if ctx_paged:  # khối 17: bộ đệm host pinned, C++ ghi thẳng vào (ops.host)
            # Khối 18: VÒNG 4 bộ đệm, mỗi bộ một event. Chép H2D bất đồng bộ chỉ thực sự đọc bộ
            # đệm khi tới lượt trong stream; nếu CPU ghi lại cùng bộ đệm cho lần phát kế tiếp mà
            # không có đồng bộ ở giữa (speculative: nhiều bước nháp liền, không chờ token), lần
            # chép trước đọc phải dữ liệu MỚI → sai vị trí/slot (bẫy đã gặp: tỷ lệ nhận 0,51 → 0,24).
            pin = {"pin_memory": True}
            nb_ = C // kv.block_size
            self.hsets = [(torch.zeros(B, dtype=L, **pin), torch.zeros(B, dtype=L, **pin),
                           torch.zeros(B, dtype=L, **pin),
                           torch.zeros(B, nb_, dtype=torch.int32, **pin),
                           torch.ones(B, dtype=torch.int32, **pin)) for _ in range(4)]
            self.hevents: list[torch.cuda.Event | None] = [None] * 4
            self.hnext = 0
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool):
            self.logits = model.forward(self.ids, self.pos, self.meta, k, v)


class DecodeGraphs:
    """Bộ chạy decode bằng graph, ghi lười theo bucket (B, C) lần đầu gặp."""

    def __init__(self, model: Qwen2, kv, max_batch: int = 32, max_ctx: int = 4096,
                 ctx_paged: bool = False, host_cpp: bool = True,
                 batch_buckets: tuple[int, ...] = BATCH_BUCKETS):
        self.model, self.kv = model, kv
        self.batch_buckets = batch_buckets  # speculative (khối 18): 1..8 thay vì luỹ thừa 2
        self.max_batch = min(max_batch, batch_buckets[-1])
        self.max_ctx = min(max_ctx, CTX_BUCKETS[-1])
        self.ctx_paged = ctx_paged
        self.graphs: dict[tuple[int, int], _Graph] = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.replays = 0
        self.host_cpp = host_cpp and ctx_paged

    def can_run(self, n: int, max_ctx: int) -> bool:
        return n <= self.max_batch and max_ctx <= self.max_ctx

    def run(self, seqs, ids_dev: torch.Tensor | None = None) -> torch.Tensor:
        """seqs: các chuỗi đang decode (mỗi chuỗi đúng 1 token mới). Trả logits [len(seqs), V]."""
        n = len(seqs)
        bs = self.kv.block_size
        ctx = [s.total_len for s in seqs]
        B = bucket(n, self.batch_buckets)
        C = bucket(max(ctx), CTX_BUCKETS)
        key = (B, C)
        g = self.graphs.get(key)
        if g is None:
            g = self.graphs[key] = _Graph(self.model, self.kv, B, C, self.pool, self.ctx_paged)
        dummy = self.kv.dummy_slot
        if self.host_cpp:  # khối 17: một lời gọi C++ ghi vào bộ đệm pinned, rồi 5 lần chép H2D
            from engine import ops

            i = g.hnext
            g.hnext = (i + 1) % len(g.hsets)
            if g.hevents[i] is not None:
                g.hevents[i].synchronize()  # lần chép trước từ bộ đệm này đã xong (thường: ngay)
            h_ids, h_pos, h_slot, h_bt, h_lens = g.hsets[i]
            ops.host().fill_decode_inputs([s.all_ids[-1] for s in seqs], ctx,
                                          [s.block_table for s in seqs], bs, self.kv.dummy_block,
                                          dummy, h_ids, h_pos, h_slot, h_bt, h_lens)
            g.ids.copy_(h_ids, non_blocking=True)
            g.pos.copy_(h_pos, non_blocking=True)
            g.slot.copy_(h_slot, non_blocking=True)
            g.block_tables.copy_(h_bt, non_blocking=True)
            g.ctx_lens.copy_(h_lens, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            g.hevents[i] = ev
            if ids_dev is not None:  # token nằm sẵn trên GPU (khối 18): chép D2D, không đồng bộ CPU
                g.ids[:n].copy_(ids_dev)
            g.graph.replay()
            self.replays += 1
            return g.logits[:n]
        # dựng đầu vào trên CPU (một tensor mỗi loại) rồi chép một lần vào tensor tĩnh
        ids = torch.tensor([s.all_ids[-1] for s in seqs] + [0] * (B - n), dtype=torch.long)
        pos = torch.tensor([c - 1 for c in ctx] + [0] * (B - n), dtype=torch.long)
        slot = [s.block_table[(c - 1) // bs] * bs + (c - 1) % bs for s, c in zip(seqs, ctx)]
        slot = torch.tensor(slot + [dummy] * (B - n), dtype=torch.long)
        g.ids.copy_(ids, non_blocking=True)
        g.pos.copy_(pos, non_blocking=True)
        g.slot.copy_(slot, non_blocking=True)
        if self.ctx_paged:
            nb = C // bs
            bt = torch.full((B, nb), self.kv.dummy_block, dtype=torch.int32)
            for i, s in enumerate(seqs):
                t = s.block_table[:nb]
                bt[i, :len(t)] = torch.tensor(t, dtype=torch.int32)
            lens = torch.tensor(ctx + [1] * (B - n), dtype=torch.int32)
            g.block_tables.copy_(bt, non_blocking=True)
            g.ctx_lens.copy_(lens, non_blocking=True)
        else:
            kvs = torch.full((B, C), dummy, dtype=torch.long)
            ar = torch.arange(bs, dtype=torch.long)
            for i, (s, c) in enumerate(zip(seqs, ctx)):
                t = torch.tensor(s.block_table, dtype=torch.long)
                kvs[i, :c] = (t[:, None] * bs + ar).flatten()[:c]
            lens = torch.tensor(ctx + [1] * (B - n))
            mask = (torch.arange(C)[None, :] < lens[:, None]).view(B, 1, 1, C)
            g.kv_slots.copy_(kvs, non_blocking=True)
            g.mask.copy_(mask, non_blocking=True)
        g.graph.replay()
        self.replays += 1
        return g.logits[:n]
