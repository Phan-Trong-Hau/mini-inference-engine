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
            for f in self.step_hooks:
                f(self, outs, dt)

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
