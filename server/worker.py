"""Cầu nối thread-safe giữa server asyncio và engine (khối 7).

    asyncio (nhiều request)                    luồng engine (MỘT luồng duy nhất chạm GPU)
    submit() ──put──▶ queue.Queue (lệnh) ──get──▶ add_request / abort
    asyncio.Queue của request ◀──call_soon_threadsafe── StepOutput sau mỗi step()

Vì sao tách luồng: một bước forward tốn 10–1000 ms. Gọi trong event loop thì trong lúc đó server
không nhận request, không gửi token cho ai, không phát hiện client ngắt. Vì sao chỉ một luồng:
LLMEngine (scheduler, allocator, KV pool) không thread-safe và mọi kernel chạy trên một stream;
một chủ sở hữu duy nhất loại bỏ toàn bộ lớp lỗi race mà không cần khoá.

Mọi thay đổi trạng thái engine đi qua hàng lệnh; luồng asyncio KHÔNG bao giờ đọc/ghi engine trực
tiếp (trừ các số đọc-chỉ dùng cho metrics/429, chấp nhận lệch một bước).
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from engine.engine import LLMEngine, Sequence
from engine.sampling import SamplingParams

log = logging.getLogger("mie.worker")


@dataclass
class Event:
    """Một sự kiện gửi cho request: token mới, kết thúc, hoặc lỗi."""

    text: str = ""
    token: int | None = None
    finished: bool = False
    finish_reason: str | None = None
    error: str | None = None
    # mốc thời gian (perf_counter) để metrics/tracing, chỉ có ở sự kiện cuối
    timing: dict | None = None


@dataclass
class Handle:
    req_id: str
    loop: asyncio.AbstractEventLoop
    out: asyncio.Queue = field(default_factory=asyncio.Queue)
    seq: Sequence | None = None  # chỉ luồng engine gán và dùng
    done: bool = False


class EngineWorker:
    def __init__(self, engine: LLMEngine, idle_wait: float = 0.05):
        self.engine = engine
        self._cmds: queue.Queue = queue.Queue()
        self._live: dict[str, Handle] = {}  # chỉ luồng engine truy cập
        self._idle_wait = idle_wait
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        # số liệu đọc-chỉ cho server (ghi bởi luồng engine, đọc bởi asyncio; int/float là nguyên tử)
        self.num_waiting = 0
        self.num_running = 0
        self.last_batch = 0
        self.last_step_s = 0.0
        self.steps = 0
        self.preemptions = 0
        self.kv_used_blocks = 0
        self.step_hooks: list = []  # gọi trong luồng engine sau mỗi bước: f(worker, outs, dt)
        # Ảnh chụp "bên trong engine" cho UI demo. Chỉ dựng khi có người xem gần đây
        # (inspect_until), để không tốn gì trong các bài đo. Gán cả object một lần: nguyên tử.
        self.inspect_until = 0.0
        self.snapshot: dict = {"seqs": [], "steps": []}
        self._step_log: deque = deque(maxlen=80)

    # ---------- phía asyncio ----------
    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._cmds.put(("noop", None, None))
        self._thread.join(timeout)

    def submit(self, h: Handle, prompt_ids: list[int], sp: SamplingParams, arrival: float) -> None:
        self._cmds.put(("add", h, (prompt_ids, sp, arrival)))

    def abort(self, h: Handle) -> None:
        self._cmds.put(("abort", h, None))

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    # ---------- luồng engine ----------
    def _emit(self, h: Handle, ev: Event) -> None:
        h.loop.call_soon_threadsafe(h.out.put_nowait, ev)

    def _drain(self, block: bool) -> None:
        try:
            cmd = self._cmds.get(timeout=self._idle_wait) if block else self._cmds.get_nowait()
        except queue.Empty:
            return
        while True:
            kind, h, arg = cmd
            if kind == "add":
                prompt_ids, sp, arrival = arg
                try:
                    h.seq = self.engine.add_request(prompt_ids, sp, req_id=h.req_id)
                    h.seq.arrival = arrival  # mốc server nhận request, không phải lúc vào engine
                    self._live[h.req_id] = h
                except Exception as e:
                    # một request lỗi KHÔNG được giết luồng engine (lỗi thật đã gặp: stop=None
                    # làm TypeError, luồng chết lặng lẽ, mọi request sau treo tới timeout)
                    log.exception("add_request lỗi")
                    h.done = True
                    msg = str(e) if isinstance(e, ValueError) else "lỗi nội bộ khi nhận request"
                    self._emit(h, Event(finished=True, finish_reason="error", error=msg))
            elif kind == "abort" and h.seq is not None and not h.done:
                self.engine.abort(h.seq)  # block được trả ở _schedule của bước kế tiếp
            try:
                cmd = self._cmds.get_nowait()
            except queue.Empty:
                return

    def _run(self) -> None:
        eng = self.engine
        while not self._stop.is_set():
            self._drain(block=not eng.has_work())
            if not eng.has_work():
                self._publish()
                if self.snapshot["seqs"]:  # rảnh: xoá chuỗi cũ khỏi ảnh chụp
                    self.snapshot = {**self.snapshot, "seqs": [], "waiting_total": 0,
                                     "kv_used": self.kv_used_blocks}
                continue
            t0 = time.perf_counter()
            try:
                outs = eng.step()
            except Exception as e:
                log.exception("engine step lỗi")
                self._fail_all(f"engine lỗi nội bộ: {type(e).__name__}")
                continue
            dt = time.perf_counter() - t0
            self.last_step_s, self.last_batch = dt, len(outs)
            self.steps += 1
            for o in outs:
                h = self._live.get(o.seq.req_id)
                if h is None:
                    continue
                ev = Event(text=o.new_text, token=o.new_token, finished=o.finished)
                if o.finished:
                    ev.finish_reason = o.seq.finish_reason
                    ev.timing = _timing(o.seq)
                    h.done = True
                    del self._live[h.req_id]
                self._emit(h, ev)
            # chuỗi kết thúc mà không sinh token ở bước này (abort, length khi nhận)
            for rid, h in list(self._live.items()):
                s = h.seq
                if s is not None and s.finish_reason is not None and not h.done:
                    h.done = True
                    del self._live[rid]
                    self._emit(h, Event(finished=True, finish_reason=s.finish_reason,
                                        timing=_timing(s)))
            self._publish()
            if time.monotonic() < self.inspect_until:
                self._snapshot(outs, dt)
            for f in self.step_hooks:
                f(self, outs, dt)

    def _snapshot(self, outs, dt: float) -> None:
        """Dựng ảnh chụp trạng thái cho UI demo (luồng engine, sau một bước). Chi phí vài chục µs."""
        eng = self.engine
        now = time.perf_counter()
        sched = {id(o.seq): o.seq for o in outs}
        sched.update({id(x): x for x in eng.running if x.n_sched > 0})
        prefill_tok = sum(x.n_sched for x in sched.values() if x.n_sched > 1)
        decode = sum(1 for x in sched.values() if x.n_sched == 1)
        self._step_log.append({"step": self.steps, "ms": round(dt * 1000, 2), "batch": len(sched),
                               "prefill_tokens": prefill_tok, "decode": decode,
                               "waiting": len(eng.waiting)})

        def row(x, state: str) -> dict:
            text = x.text
            return {
                "id": x.req_id.removesuffix("-demo")[-6:], "state": state, "prompt": len(x.prompt_ids),
                "computed": x.num_computed, "output": len(x.output_ids),
                "max_tokens": x.params.max_tokens, "kv_blocks": len(x.block_table),
                "preempted": x.num_preemptions, "cached": x.cached_tokens,
                "age_ms": round((now - x.arrival) * 1000),
                "ttft_ms": None if x.first_token_time is None
                else round((x.first_token_time - x.arrival) * 1000),
                # chỉ lộ chữ của request demo tự đánh dấu (server/app.py: DEMO_SUFFIX)
                "tail": text[-90:] if x.req_id.endswith("-demo") else "",
            }

        seqs = [row(x, "prefill" if x.num_computed < len(x.prompt_ids) else "decode")
                for x in eng.running]
        seqs += [row(x, "waiting") for x in list(eng.waiting)[:64]]
        a = eng.kv.allocator
        self.snapshot = {"seqs": seqs, "steps": list(self._step_log),
                         "max_batch": eng.ec.max_batch, "block_size": eng.ec.block_size,
                         "kv_used": a.num_blocks - a.num_free, "kv_total": a.num_blocks,
                         "waiting_total": len(eng.waiting), "step": self.steps}

    def _publish(self) -> None:
        eng = self.engine
        self.num_waiting = len(eng.waiting)
        self.num_running = len(eng.running)
        a = eng.kv.allocator
        self.kv_used_blocks = a.num_blocks - a.num_free
        self.preemptions = eng.stats["preemptions"]

    def _fail_all(self, msg: str) -> None:
        eng = self.engine
        for s in list(eng.running):
            eng.running.remove(s)
            eng._finish(s, "error")
        for s in list(eng.waiting):
            eng.waiting.remove(s)
            s.finish_reason = "error"
        for h in self._live.values():
            h.done = True
            self._emit(h, Event(finished=True, finish_reason="error", error=msg))
        self._live.clear()
        self._publish()


def _timing(s: Sequence) -> dict:
    return {"arrival": s.arrival, "first_scheduled": s.first_scheduled,
            "first_token": s.first_token_time,
            "last_token": s.token_times[-1] if s.token_times else None,
            "prompt_len": len(s.prompt_ids), "output_len": len(s.output_ids),
            "preemptions": s.num_preemptions}
