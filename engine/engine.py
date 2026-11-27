"""LLMEngine: scheduler continuous batching trên KV cache phân trang.

Mỗi lần `step()`:
  1. Bỏ các request bị huỷ.
  2. Đảm bảo mọi chuỗi đang chạy có chỗ cho token kế tiếp; thiếu block thì preempt
     chuỗi đến sau cùng (giải phóng block, đưa về đầu hàng đợi, sau này tính lại).
  3. Nhận request mới từ hàng đợi nếu còn block, còn chỗ trong batch và ngân sách token.
  4. Một lần forward cho cả prefill (request mới) lẫn decode (request cũ).
  5. Sample, kiểm điều kiện dừng, giải phóng block của chuỗi xong.
"""

from __future__ import annotations

import itertools
import json
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import torch

from engine.config import ModelConfig, model_dir
from engine.kv_cache import KVCache, blocks_needed
from engine.model import AttnMeta, Qwen2
from engine.sampling import SamplingParams, sample
from engine.tokenizer import ChatTokenizer, IncrementalDecoder, StopChecker


class Status(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    req_id: str
    prompt_ids: list[int]
    params: SamplingParams
    arrival: float = field(default_factory=time.perf_counter)
    output_ids: list[int] = field(default_factory=list)
    block_table: list[int] = field(default_factory=list)
    num_computed: int = 0  # số token đã có K/V trong cache
    status: Status = Status.WAITING
    finish_reason: str | None = None
    aborted: bool = False
    num_preemptions: int = 0
    # mốc thời gian để đo TTFT/TPOT
    first_scheduled: float | None = None
    first_token_time: float | None = None
    token_times: list[float] = field(default_factory=list)
    generator: torch.Generator | None = None
    decoder: IncrementalDecoder | None = None
    stopper: StopChecker | None = None
    gpu_seed: int = 0
    priority: int = 0  # nhỏ hơn = ưu tiên hơn (policy "priority")
    client: str = ""  # policy "fair": chia lượt theo client
    n_sched: int = 0  # số token mới được lập lịch ở bước hiện tại
    grammar: object = None  # Grammar (khối 18)
    gstate: int = 0
    cached_tokens: int = 0  # số token prompt lấy từ prefix cache (lần nhận đầu)

    @property
    def text(self) -> str:
        return self.stopper.text if self.stopper else ""

    @property
    def all_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)


@dataclass
class StepOutput:
    seq: Sequence
    new_token: int
    new_text: str
    finished: bool


@dataclass
class EngineConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    device: str = "cuda"
    dtype: str = "float16"
    block_size: int = 16
    num_blocks: int | None = None  # None = tự tính theo VRAM
    max_batch: int = 32
    max_batched_tokens: int = 2048  # ngân sách token prefill mỗi bước
    max_model_len: int = 4096  # bị kẹp xuống dung lượng KV (num_blocks × block_size)
    use_custom_kernels: bool = True  # kernel CUDA tự viết khi chạy GPU (RMSNorm khối 4)
    use_custom_gemv: bool = True  # GEMV tự viết cho linear khi M ≤ 32 (khối 6, cổng tuần 13)
    use_custom_gemm: bool = True  # GEMM tự viết cho linear khi M > 32 (khối 8, cắm ở khối 9)
    use_cuda_graphs: bool = True  # bước decode thuần qua CUDA Graph (khối 9)
    use_custom_attn: bool = True  # attention tự viết đọc pool paged (khối 10, cắm ở khối 11)
    use_fused: bool = True  # kernel gộp qkv/RoPE+KV/residual+norm/SiLU×up (khối 11)
    use_gpu_sampling: bool = True  # sampling cả batch bằng một kernel, Philox theo seed (khối 15)
    host_cpp: bool = True  # dựng đầu vào graph decode bằng C++ (khối 17)
    enable_prefix_cache: bool = False  # radix tree dùng lại KV của tiền tố chung (khối 16)
    chunked_prefill: bool = False  # cắt prompt dài thành khúc trong ngân sách token/bước (khối 16)
    policy: str = "fcfs"  # "fcfs" | "priority" | "fair" (công bằng theo client) — khối 16


def logits_vocab(cfg: ModelConfig) -> int:
    return cfg.vocab_size


class GPUSampler:
    """Sampling cả batch bằng kernel `ops.sample_tokens` (khối 15).

    Tham số từng hàng được ghi vào bộ đệm host **pinned** rồi chép H2D bất đồng bộ (bộ nhớ
    pageable buộc driver chép qua vùng đệm trung gian và chặn CPU). Kết quả B token chép D2H
    vào bộ đệm pinned + một event: CPU chỉ chờ đúng lúc cần token, một lần mỗi bước.
    offset Philox = số token chuỗi đã sinh → tái lập theo seed bất kể batch.
    """

    def __init__(self, max_batch: int, device: torch.device):
        n = max(1, max_batch)
        pin = {"pin_memory": True}
        self.h_temp = torch.zeros(n, dtype=torch.float32, **pin)
        self.h_topk = torch.zeros(n, dtype=torch.int32, **pin)
        self.h_topp = torch.ones(n, dtype=torch.float32, **pin)
        self.h_seed = torch.zeros(n, dtype=torch.int64, **pin)
        self.h_off = torch.zeros(n, dtype=torch.int64, **pin)
        self.h_out = torch.zeros(n, dtype=torch.int64, **pin)
        self.d = [torch.empty_like(t, device=device) for t in
                  (self.h_temp, self.h_topk, self.h_topp, self.h_seed, self.h_off)]
        self.event = torch.cuda.Event()
        # view numpy của bộ nhớ pinned: ghi cả lát bằng một phép gán (ghi từng phần tử tensor
        # torch tốn ~2 µs/lần × 5 tham số × B)
        self.np = [h.numpy() for h in (self.h_temp, self.h_topk, self.h_topp, self.h_seed,
                                       self.h_off)]

    def sample(self, batch: list[Sequence], logits: torch.Tensor) -> list[int]:
        from engine import ops

        b = len(batch)
        t, k, p, sd, off = self.np
        t[:b] = [s.params.temperature for s in batch]
        k[:b] = [s.params.top_k for s in batch]
        p[:b] = [s.params.top_p for s in batch]
        sd[:b] = [s.gpu_seed for s in batch]
        off[:b] = [len(s.output_ids) for s in batch]
        hs = (self.h_temp, self.h_topk, self.h_topp, self.h_seed, self.h_off)
        for h, d in zip(hs, self.d):
            d[:b].copy_(h[:b], non_blocking=True)
        tok = ops.sample_tokens(logits[:b].float().contiguous(), *(d[:b] for d in self.d))
        self.h_out[:b].copy_(tok, non_blocking=True)
        self.event.record()
        self.event.synchronize()  # điểm đồng bộ DUY NHẤT của bước
        return self.h_out[:b].tolist()


class LLMEngine:
    def __init__(self, ec: EngineConfig, model: Qwen2 | None = None):
        self.ec = ec
        path = model_dir(ec.model)
        dtype = getattr(torch, ec.dtype)
        self.model = model or Qwen2.load(path, ec.device, dtype)
        self.cfg: ModelConfig = self.model.cfg
        self.tokenizer = ChatTokenizer(path)
        dev = self.model.device
        n = ec.num_blocks or KVCache.auto_num_blocks(self.cfg, ec.block_size, dtype, dev)
        self.kv = KVCache(self.cfg, n, ec.block_size, dev, dtype)
        # Lỗi #3 (phần 1): một chuỗi dài hơn cả pool KV không bao giờ chạy được, kể cả khi
        # đứng một mình. Kẹp max_model_len theo dung lượng để luôn dừng "length" trước khi
        # chạm trần; bất biến: chuỗi đứng một mình luôn vừa pool.
        self.max_model_len = min(ec.max_model_len, n * ec.block_size, self.cfg.max_position)
        if ec.use_custom_kernels:
            self.model.use_custom_kernels(rmsnorm=True, gemv=ec.use_custom_gemv,
                                          gemm=ec.use_custom_gemm, attn=ec.use_custom_attn,
                                          fused=ec.use_fused)
        self.graphs = None
        if ec.use_cuda_graphs and self.model.device.type == "cuda":
            from engine.graphs import DecodeGraphs

            self.graphs = DecodeGraphs(self.model, self.kv, ec.max_batch, self.max_model_len,
                                       ctx_paged=self.model.custom_attn, host_cpp=ec.host_cpp)
        self.gpu_sampler = None
        if ec.use_gpu_sampling and self.model.device.type == "cuda" and self.model.custom_rmsnorm:
            self.gpu_sampler = GPUSampler(ec.max_batch, self.model.device)
        if ec.policy not in ("fcfs", "priority", "fair"):
            raise ValueError(f"policy không hợp lệ: {ec.policy}")
        self.prefix_cache = None
        if ec.enable_prefix_cache:
            from engine.prefix_cache import RadixPrefixCache

            self.prefix_cache = RadixPrefixCache(self.kv.allocator, ec.block_size)
        self.client_service: dict[str, int] = {}
        self._grammars: dict[str, object] = {}  # schema → Grammar (khối 18), tối đa 64  # token đã phục vụ theo client (policy fair)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self._ids = itertools.count()
        self.stats = {"steps": 0, "preemptions": 0, "prefill_tokens": 0, "decode_tokens": 0,
                      "slots_used_sum": 0, "slots_alloc_sum": 0}

    # ---------- API ----------
    def add_request(self, prompt_ids: list[int], params: SamplingParams,
                    req_id: str | None = None, priority: int = 0, client: str = "") -> Sequence:
        if not prompt_ids:
            raise ValueError("prompt rỗng")
        # Lỗi bảo mật #2: ID ngoài [0, vocab) làm embedding đọc ngoài biên → lỗi CUDA
        # "device-side assert", hỏng context CUDA và sập tiến trình phục vụ mọi người.
        v = self.cfg.vocab_size
        for t in prompt_ids:
            if type(t) is not int or not 0 <= t < v:  # bool là int con: loại luôn
                raise ValueError(f"token ID không hợp lệ: {t!r} (phải là int trong [0, {v}))")
        # Lỗi #3 (phần 3): từ chối ngay request không bao giờ vừa (prompt + ≥1 token output).
        if len(prompt_ids) >= self.max_model_len:
            raise ValueError(f"prompt dài {len(prompt_ids)} ≥ max_model_len {self.max_model_len} "
                             f"(đã kẹp theo dung lượng KV)")
        seq = Sequence(req_id or f"req-{next(self._ids)}", list(prompt_ids), params)
        if params.seed is not None:
            seq.generator = torch.Generator(device=self.model.device).manual_seed(params.seed)
        # seed cho sampler GPU (khối 15): của request (tái lập), hoặc từ nguồn ngẫu nhiên an toàn.
        # KHÔNG dùng generator seed cố định: chuỗi seed sẽ giống hệt sau mỗi lần khởi động lại
        # server → đầu ra "ngẫu nhiên" của mọi người dùng đoán/phát lại được (rà soát bảo mật).
        seq.gpu_seed = params.seed if params.seed is not None else secrets.randbits(62)
        seq.decoder = IncrementalDecoder(self.tokenizer)
        seq.stopper = StopChecker(params.stop)
        seq.priority, seq.client = priority, client
        if params.json_schema is not None:
            from engine.grammar import Grammar

            key = json.dumps(params.json_schema, separators=(",", ":"))
            g = self._grammars.get(key)
            if g is None:
                g = Grammar(params.json_schema)  # ValueError nếu vượt giới hạn (server: 400)
                self._grammars[key] = g
                if len(self._grammars) > 64:
                    self._grammars.pop(next(iter(self._grammars)))
            if params.max_tokens < g.max_chars + 1:
                raise ValueError(f"max_tokens phải ≥ {g.max_chars + 1} cho schema này "
                                 "(mỗi token ≥ 1 ký tự; thiếu thì JSON bị cắt dở)")
            seq.grammar, seq.gstate = g, g.start
        self.waiting.append(seq)
        return seq

    def abort(self, seq: Sequence) -> None:
        seq.aborted = True

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def generate(self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams]
                 ) -> list[Sequence]:
        ps = params if isinstance(params, list) else [params] * len(prompts)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, ps)]
        while self.has_work():
            self.step()
        return seqs

    def kv_waste(self) -> float:
        """Lãng phí KV trung bình theo bước: 1 − slot đang chứa token / slot đã cấp (SPEC N3)."""
        a = self.stats["slots_alloc_sum"]
        return 1 - self.stats["slots_used_sum"] / a if a else 0.0

    # ---------- scheduler ----------
    def _free(self, seq: Sequence) -> None:
        self.kv.allocator.free(seq.block_table)
        seq.block_table = []

    def _cache_insert(self, seq: Sequence) -> None:
        if self.prefix_cache is not None and seq.block_table:
            self.prefix_cache.insert(seq.all_ids[:seq.num_computed], seq.block_table)

    def _finish(self, seq: Sequence, reason: str) -> None:
        seq.status = Status.FINISHED
        seq.finish_reason = reason
        if reason != "abort":
            self._cache_insert(seq)  # cả phần đã sinh: lượt hội thoại sau dùng lại
        self._free(seq)

    def _preempt(self, seq: Sequence) -> None:
        """Recompute: bỏ toàn bộ KV, lần sau prefill lại prompt + phần đã sinh. Với prefix cache:
        đưa phần đã tính vào cây trước — lần nhận lại khớp được (không phải tính lại từ đầu)."""
        self._cache_insert(seq)
        self._free(seq)
        seq.num_computed = 0
        seq.status = Status.WAITING
        seq.num_preemptions += 1
        self.stats["preemptions"] += 1
        self.running.remove(seq)
        self.waiting.appendleft(seq)

    def _alloc(self, n: int) -> list[int] | None:
        a = self.kv.allocator
        if not a.can_allocate(n) and self.prefix_cache is not None:
            self.prefix_cache.evict(n - a.num_free)  # đuổi lá LRU không ai dùng
        return a.allocate(n) if a.can_allocate(n) else None

    def _grow(self, seq: Sequence, num_tokens: int) -> bool:
        need = blocks_needed(num_tokens, self.ec.block_size) - len(seq.block_table)
        if need <= 0:
            return True
        got = self._alloc(need)
        if got is None:
            return False
        seq.block_table += got
        return True

    def _order_key(self, s: Sequence):
        """Thứ tự phục vụ theo chính sách (nhỏ = trước). Dùng cho cả hàng đợi lẫn chọn nạn nhân
        preempt (nạn nhân = lớn nhất)."""
        if self.ec.policy == "priority":
            return (s.priority, s.arrival)
        if self.ec.policy == "fair":
            return (self.client_service.get(s.client, 0), s.arrival)
        return (s.arrival,)

    def _pool_empty(self) -> bool:
        a = self.kv.allocator
        cached = self.prefix_cache.evictable() if self.prefix_cache is not None else 0
        return a.num_free + cached >= a.num_blocks

    def _admit(self, s: Sequence) -> bool:
        """Nhận chuỗi đang chờ: khớp prefix cache (lần đầu hoặc sau preempt)."""
        if self.prefix_cache is not None and s.num_computed == 0 and not s.block_table:
            got = self.prefix_cache.match(s.all_ids)
            s.block_table = got
            s.num_computed = len(got) * self.ec.block_size
            if s.first_scheduled is None:
                s.cached_tokens = s.num_computed
        return True

    def _schedule(self) -> list[Sequence]:
        for s in [s for s in self.running if s.aborted]:
            self.running.remove(s)
            self._finish(s, "abort")
        for s in [s for s in self.waiting if s.aborted]:
            self.waiting.remove(s)
            s.status, s.finish_reason = Status.FINISHED, "abort"
            if s.block_table:
                self._free(s)

        ec = self.ec
        budget = ec.max_batched_tokens
        # 1. chuỗi đang chạy: decode (1 token) hoặc tiếp tục prefill dở (chunked)
        self.running.sort(key=self._order_key)
        preempted = False
        i = 0
        while i < len(self.running):
            s = self.running[i]
            remaining = s.total_len - s.num_computed
            n = remaining
            if remaining > 1 and ec.chunked_prefill:
                n = max(0, min(remaining, budget))
            if n == 0:  # hết ngân sách: prefill dở chờ bước sau (không cần thêm block)
                s.n_sched = 0
                i += 1
                continue
            if self._grow(s, s.num_computed + n):
                s.n_sched = n
                if ec.chunked_prefill:  # chunked: ngân sách tính MỌI token của bước (cả decode);
                    budget -= n         # không chunked: như Q2, ngân sách chỉ cho prefill mới
                i += 1
                continue
            if len(self.running) == 1:
                # Lỗi #3 (phần 2), phòng thủ: đứng một mình mà vẫn không đủ block → kết thúc.
                self.running.remove(s)
                self._finish(s, "length")
                continue
            victim = self.running[-1]  # thứ tự chính sách: phục vụ sau cùng
            self._preempt(victim)
            preempted = True
            if victim is s:
                continue
        # Chống thrashing: bước nào vừa phải preempt thì không nhận thêm chuỗi.
        if not preempted:
            # 2. nhận request mới theo chính sách
            if ec.policy != "fcfs" and len(self.waiting) > 1:
                self.waiting = deque(sorted(self.waiting, key=self._order_key))
            while self.waiting and len(self.running) < ec.max_batch and budget > 0:
                s = self.waiting[0]
                self._admit(s)
                remaining = s.total_len - s.num_computed
                n = remaining
                if ec.chunked_prefill:
                    n = min(remaining, budget)
                elif n > budget and budget < ec.max_batched_tokens:
                    break  # để bước sau; chuỗi rất dài vẫn được nhận khi đứng một mình
                if not self._grow(s, s.num_computed + n):
                    if not self.running and self._pool_empty():
                        self.waiting.popleft()  # không bao giờ vừa → kết thúc
                        self._free(s)
                        s.status, s.finish_reason = Status.FINISHED, "length"
                        continue
                    break
                self.waiting.popleft()
                s.status = Status.RUNNING
                if s.first_scheduled is None:
                    s.first_scheduled = time.perf_counter()
                s.n_sched = n
                self.running.append(s)
                budget -= n
        return [s for s in self.running if s.n_sched > 0]

    def _masker(self):
        if getattr(self, "_tok_masker", None) is None:
            from engine.grammar import TokenMasker

            self._tok_masker = TokenMasker(self.tokenizer, logits_vocab(self.cfg),
                                           self.cfg.eos_token_ids, self.model.device)
        return self._tok_masker

    def _sample_all(self, batch: list[Sequence], logits: torch.Tensor) -> list[int]:
        cons = [i for i, s in enumerate(batch) if s.grammar is not None]
        if cons:  # mask trên GPU: token không đi được trên automaton → −inf
            m = self._masker()
            logits = logits.clone()
            for i in cons:
                s = batch[i]
                logits[i].masked_fill_(~m.mask(s.grammar, s.gstate), float("-inf"))
            toks = self._sample_unconstrained(batch, logits)
            for i in cons:
                s = batch[i]
                nxt = m.advance(s.grammar, s.gstate, toks[i])
                if nxt is None:
                    raise RuntimeError("grammar: token ngoài mask (lỗi logic)")
                s.gstate = nxt
            return toks
        return self._sample_unconstrained(batch, logits)

    def _sample_unconstrained(self, batch: list[Sequence], logits: torch.Tensor) -> list[int]:
        """Greedy của cả batch: MỘT argmax + MỘT lần chép về CPU (bẫy weeks/Q2.md tuần 18: mỗi
        `int(tensor)` là một lần đồng bộ GPU; trước đây B lần mỗi bước). Chuỗi có sampling ngẫu
        nhiên vẫn đi qua sample() riêng (generator theo seed của từng request)."""
        greedy = [i for i, s in enumerate(batch) if s.params.temperature == 0]
        if self.gpu_sampler is not None and len(greedy) < len(batch):
            return self.gpu_sampler.sample(batch, logits)
        out: list[int] = [0] * len(batch)
        if greedy:
            idx = None if len(greedy) == len(batch) else torch.tensor(greedy,
                                                                     device=logits.device)
            am = (logits if idx is None else logits[idx]).argmax(-1).tolist()
            for i, t in zip(greedy, am):
                out[i] = t
        for i, s in enumerate(batch):
            if s.params.temperature != 0:
                out[i] = sample(logits[i], s.params, s.generator)
        return out

    # ---------- một bước ----------
    def step(self) -> list[StepOutput]:
        nv = self.model.nvtx
        if nv:
            torch.cuda.nvtx.range_push("schedule")
        batch = self._schedule()
        if nv:
            torch.cuda.nvtx.range_pop()
        if not batch:
            return []
        if nv:
            torch.cuda.nvtx.range_push(f"forward B={len(batch)}")
        dev = self.model.device
        used = sum(s.total_len for s in batch)
        self.stats["slots_used_sum"] += used
        self.stats["slots_alloc_sum"] += sum(len(s.block_table) for s in batch) * self.ec.block_size
        decode_only = all(s.n_sched == 1 and s.num_computed == s.total_len - 1 for s in batch)
        if (decode_only and self.graphs is not None
                and self.graphs.can_run(len(batch), max(s.total_len for s in batch))):
            self.stats["decode_tokens"] += len(batch)
            logits = self.graphs.run(batch)
        else:
            ids, pos, meta_in = [], [], []
            for s in batch:
                end = s.num_computed + s.n_sched
                new = s.all_ids[s.num_computed:end]
                ids += new
                pos += range(s.num_computed, end)
                meta_in.append((len(new), end, s.block_table))
                if s.num_computed < len(s.prompt_ids):
                    self.stats["prefill_tokens"] += len(new)
                else:
                    self.stats["decode_tokens"] += len(new)
            build = AttnMeta.build_paged if self.model.custom_attn else AttnMeta.build
            meta = build(meta_in, self.ec.block_size, dev)
            logits = self.model.forward(torch.tensor(ids, device=dev),
                                        torch.tensor(pos, device=dev), meta, self.kv.k, self.kv.v)
        # Chunked prefill: chuỗi chưa tính xong prompt ở bước này → không lấy mẫu (logits của
        # token giữa prompt vô nghĩa), chỉ tiến num_computed.
        done = [i for i, s in enumerate(batch) if s.num_computed + s.n_sched == s.total_len]
        for s in batch:
            s.num_computed += s.n_sched
            if self.ec.policy == "fair":
                self.client_service[s.client] = self.client_service.get(s.client, 0) + s.n_sched
            if s.n_sched > 1:
                self._cache_insert(s)  # prefix vừa tính xong dùng được ngay cho request khác
        batch = [batch[i] for i in done]
        if len(done) != logits.shape[0]:
            logits = logits[torch.tensor(done, device=logits.device)] if done else logits[:0]
        if nv:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("sample")
        toks = self._sample_all(batch, logits) if batch else []
        if nv:
            torch.cuda.nvtx.range_pop()
        now = time.perf_counter()
        self.stats["steps"] += 1
        outs = []
        for s, tok in zip(list(batch), toks):
            s.output_ids.append(tok)
            if s.first_token_time is None:
                s.first_token_time = now
            s.token_times.append(now)
            reason = None
            piece = ""
            if (not s.params.ignore_eos or s.grammar is not None) and tok in self.cfg.eos_token_ids:
                reason = "stop"
            else:
                piece, hit = s.stopper.push(s.decoder.push(tok))
                if hit:
                    reason = "stop"
            if reason is None and len(s.output_ids) >= s.params.max_tokens:
                reason = "length"
            if reason is None and s.total_len >= self.max_model_len:
                reason = "length"
            if reason is not None and not s.stopper.stopped:
                piece += s.stopper.flush()  # dừng vì EOS/length: gửi nốt phần đang giữ lại
            if reason:
                self.running.remove(s)
                self._finish(s, reason)
            outs.append(StepOutput(s, tok, piece, reason is not None))
        return outs
