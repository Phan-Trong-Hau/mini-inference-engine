"""Server HTTP tương thích OpenAI (khối 7): /v1/chat/completions, /v1/completions, /v1/models,
/health, /metrics. Engine chạy ở luồng riêng (server/worker.py); event loop không bao giờ gọi GPU.

    uv run python -m server --port 8000          # xem server/__main__.py

Luồng một request:
  đọc body (giới hạn byte) → kiểm schema (400) → tokenize trong thread pool → kiểm độ dài (400)
  → hàng đợi đầy? (429 + Retry-After) → submit vào luồng engine → nhận Event qua asyncio.Queue
  → SSE hoặc JSON. Client ngắt giữa chừng → abort → engine trả block KV ở bước kế tiếp (F5).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import ValidationError

from engine.engine import LLMEngine
from engine.sampling import SamplingParams
from server.demo_load import DemoLoad
from server.observability import Metrics, Tracer, start_gpu_poller
from server.protocol import ChatRequest, CompletionRequest, UnsupportedParam, error_body
from server.worker import EngineWorker, Event, Handle

log = logging.getLogger("mie.server")

DEFAULT_MAX_TOKENS = 512
# Request do UI demo hoặc người dùng ảo gửi mang header này. Chỉ request có đánh dấu mới bị lộ
# chữ đang viết ở /v1/demo/inside; request của client khác chỉ hiện số liệu, không hiện nội dung.
DEMO_HEADER = "x-mie-demo"
DEMO_SUFFIX = "-demo"


class BodyLimit:
    """Middleware ASGI: chặn body > max_bytes TRƯỚC khi đọc hết vào RAM (413).

    Kiểm cả Content-Length khai báo lẫn số byte thật nhận được (client có thể nói dối hoặc dùng
    chunked transfer không có Content-Length)."""

    def __init__(self, app, max_bytes: int):
        self.app, self.max = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        for k, v in scope.get("headers", []):
            if k == b"content-length":
                try:
                    too_big = int(v) > self.max
                except ValueError:
                    too_big = True
                if too_big:
                    return await _send_json(send, 413, error_body(
                        f"body vượt {self.max} byte", code="body_too_large"))
        # Đọc trọn body (≤ max byte) TRƯỚC khi gọi app rồi phát lại. Không ném ngoại lệ từ
        # bên trong receive(): ServerErrorMiddleware của Starlette sẽ bắt và trả 500 trước.
        chunks, seen = [], 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            seen += len(msg.get("body", b""))
            if seen > self.max:
                return await _send_json(send, 413, error_body(
                    f"body vượt {self.max} byte", code="body_too_large"))
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        body, replayed = b"".join(chunks), False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()  # sau body: chờ http.disconnect thật (phát hiện client ngắt)

        await self.app(scope, replay, send)


async def _send_json(send, status: int, body: dict):
    data = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(data)).encode())]})
    await send({"type": "http.response.body", "body": data})


class DrainRate:
    """Ước lượng tốc độ xả hàng đợi (request xong/giây trong 30 s gần nhất) cho Retry-After."""

    def __init__(self, window: float = 30.0):
        self.t: deque[float] = deque()
        self.window = window

    def add(self) -> None:
        self.t.append(time.monotonic())

    def rate(self) -> float:
        now = time.monotonic()
        while self.t and now - self.t[0] > self.window:
            self.t.popleft()
        return len(self.t) / self.window


def create_app(engine: LLMEngine, model_name: str | None = None, max_queue: int = 256,
               max_body_bytes: int = 1 << 20, otlp_endpoint: str | None = None,
               gpu_metrics: bool = True, demo: bool = False) -> FastAPI:
    """demo=True bật /v1/demo/* và trang /demo (chỉ cho máy cục bộ: xem server/__main__.py)."""
    model_name = model_name or engine.ec.model
    worker = EngineWorker(engine)
    metrics = Metrics()
    metrics.kv_total.set(engine.kv.allocator.num_blocks)
    worker.step_hooks.append(metrics.on_step)
    tracer = Tracer(otlp_endpoint)
    drain = DrainRate()
    state = {"inflight": 0}
    demo_load = DemoLoad()
    recent: deque = deque(maxlen=5000)  # request vừa xong (chỉ event loop ghi/đọc): report động

    @asynccontextmanager
    async def lifespan(_app):
        worker.start()
        gpu_stop = start_gpu_poller(metrics) if gpu_metrics else None
        yield
        await demo_load.stop()
        if gpu_stop:
            gpu_stop.set()
        worker.stop()
        tracer.shutdown()

    app = FastAPI(title="mini-inference-engine", lifespan=lifespan)
    app.state.worker, app.state.metrics, app.state.state = worker, metrics, state

    def err(status: int, msg: str, endpoint: str, param: str | None = None,
            type_: str = "invalid_request_error", headers: dict | None = None):
        metrics.requests.labels(endpoint, str(status)).inc()
        return JSONResponse(error_body(msg, type_, param), status_code=status, headers=headers)

    @app.get("/health")
    async def health():
        ok = worker.alive
        return JSONResponse({"status": "ok" if ok else "dead", "model": model_name},
                            status_code=200 if ok else 503)

    @app.get("/metrics")
    async def prom():
        metrics.refresh(worker)
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    if demo:
        @app.get("/v1/demo/stats")
        async def demo_stats():
            """Ảnh chụp số liệu dạng JSON cho UI demo (demo/): cùng nguồn với /metrics."""
            metrics.refresh(worker)

            def val(c):
                return c._value.get()

            def lab(c):
                return {k[0]: v._value.get() for k, v in c._metrics.items()}

            return {
                "model": model_name, "alive": worker.alive, "time": time.time(),
                "waiting": val(metrics.waiting), "running": val(metrics.running),
                "kv_used": val(metrics.kv_used), "kv_total": val(metrics.kv_total),
                "output_tokens": val(metrics.tokens), "prompt_tokens": val(metrics.prompt_tokens),
                "preemptions": val(metrics.preempt),
                "finished": lab(metrics.finished), "rejected": lab(metrics.rejected),
                "steps": {"sum": metrics.step._sum.get(), "count": _hist_count(metrics.step)},
                "gpu": {k: g._value.get() for k, g in metrics.gpu.items()},
                "load": {"users": demo_load.users, **demo_load.counts},
                "window": _window(recent, 60.0, metrics),
            }

        @app.get("/v1/demo/inside")
        async def demo_inside():
            """Trạng thái từng chuỗi và các bước gần nhất (UI demo, tab Engine Internals).
            Lần gọi đầu bật ảnh chụp trong 5 s; UI hỏi mỗi 300 ms nên ảnh chụp luôn mới."""
            worker.inspect_until = time.monotonic() + 5.0
            return worker.snapshot

        @app.post("/v1/demo/load")
        async def demo_set_load(request: Request):
            """Đặt số người dùng ảo (0 = dừng). Xem server/demo_load.py."""
            # Chống CSRF: bắt buộc application/json. Trang web lạ chỉ gửi được loại này kèm preflight
            # CORS, mà server không bật CORS nên trình duyệt chặn.
            if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
                return JSONResponse(error_body("cần Content-Type: application/json"), status_code=415)
            try:
                n = int((json.loads(await request.body()) or {}).get("users", 0))
            except (ValueError, TypeError, AttributeError, json.JSONDecodeError):
                return JSONResponse(error_body("cần {\"users\": số nguyên}"), status_code=400)
            # Chống SSRF: đích là chính cổng server đang nghe trên loopback, không lấy từ header Host.
            port = request.scope["server"][1]
            await demo_load.set_users(n, f"http://127.0.0.1:{port}", model_name)
            return {"users": demo_load.users}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "created": 0,
                                            "owned_by": "mini-inference-engine",
                                            "max_model_len": engine.max_model_len}]}

    async def handle(request: Request, kind: str):
        endpoint = "/v1/chat/completions" if kind == "chat" else "/v1/completions"
        arrival = time.perf_counter()
        try:
            body = json.loads(await request.body())
        except (json.JSONDecodeError, UnicodeDecodeError):
            return err(400, "body không phải JSON hợp lệ", endpoint)
        if not isinstance(body, dict):
            return err(400, "body phải là object JSON", endpoint)
        try:
            req = (ChatRequest if kind == "chat" else CompletionRequest).model_validate(body)
        except ValidationError as e:
            first = e.errors()[0]
            ctx = first.get("ctx", {}).get("error")
            if isinstance(ctx, UnsupportedParam):
                return err(400, str(ctx), endpoint, ctx.param)
            loc = ".".join(str(x) for x in first["loc"]) or None
            return err(400, f"{loc}: {first['msg']}", endpoint, loc)
        if req.model != model_name:
            return err(404, f"model {req.model!r} không tồn tại; có: {model_name!r}", endpoint,
                       "model", "model_not_found")
        tok = engine.tokenizer
        try:  # tokenize ngoài event loop: chuỗi 200k ký tự tốn vài chục ms CPU
            ids = await asyncio.to_thread(
                tok.encode_chat if kind == "chat" else tok.encode,
                req.as_dicts() if kind == "chat" else req.prompt)
        except ValueError as e:
            return err(400, str(e), endpoint, "messages")
        if not ids:
            return err(400, "prompt rỗng sau khi tokenize", endpoint, "prompt")
        room = engine.max_model_len - len(ids)
        if room < 1:
            return err(400, f"prompt {len(ids)} token ≥ max_model_len {engine.max_model_len}",
                       endpoint, "messages" if kind == "chat" else "prompt",
                       "invalid_request_error")
        mt = req.requested_max_tokens
        if mt is not None and mt > room:
            return err(400, f"max_tokens {mt} + prompt {len(ids)} vượt max_model_len "
                            f"{engine.max_model_len}", endpoint, "max_tokens")
        mt = mt or min(DEFAULT_MAX_TOKENS, room)
        # 429: hàng đợi đầy. Đếm ở event loop (một luồng) nên không race.
        if state["inflight"] - worker.num_running >= max_queue:
            metrics.rejected.labels("queue_full").inc()
            r = drain.rate()
            backlog = state["inflight"] - worker.num_running
            retry = 1 if r <= 0 else max(1, min(60, math.ceil(backlog / r / 4)))
            return err(429, "hàng đợi đầy, thử lại sau", endpoint, type_="rate_limit_exceeded",
                       headers={"Retry-After": str(retry)})
        sp = SamplingParams(max_tokens=mt, temperature=req.temperature, top_p=req.top_p,
                            top_k=req.top_k, seed=req.seed, stop=tuple(req.stop or ()),
                            ignore_eos=req.ignore_eos)
        rid = ("chatcmpl-" if kind == "chat" else "cmpl-") + uuid.uuid4().hex[:24]
        if demo and request.headers.get(DEMO_HEADER) == "1":
            rid += DEMO_SUFFIX  # cho phép tab Engine Internals hiện chữ của request này
        h = Handle(rid, asyncio.get_running_loop())
        state["inflight"] += 1
        worker.submit(h, ids, sp, arrival)
        metrics.requests.labels(endpoint, "200").inc()
        created = int(time.time())
        ctx = _Ctx(rid, kind, model_name, created, len(ids))

        def finish(ev: Event | None):
            state["inflight"] -= 1
            reason = ev.finish_reason if ev else "abort"
            metrics.on_finish(ev.timing if ev else None, reason)
            recent.append(_recent_row(ev.timing if ev else None, reason))
            drain.add()
            tracer.record(rid, endpoint, ev.timing if ev else None, reason, time.perf_counter())

        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)
            return StreamingResponse(_stream(h, worker, ctx, finish, include_usage),
                                     media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache"})
        return await _collect(request, h, worker, ctx, finish)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await handle(request, "chat")

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await handle(request, "completion")

    if demo:
        _mount_demo(app)
        # Chống DNS rebinding: trang lạ đổi DNS tên miền của nó về 127.0.0.1 thì trình duyệt coi
        # là cùng nguồn; header Host vẫn là tên miền lạ, nên chỉ nhận Host là localhost.
        from starlette.middleware.trustedhost import TrustedHostMiddleware

        app.add_middleware(TrustedHostMiddleware,
                           allowed_hosts=["127.0.0.1", "localhost", "[::1]", "::1"])
    return BodyLimit(app, max_body_bytes) if max_body_bytes else app


def _mount_demo(app: FastAPI) -> None:
    """Phục vụ bản build của UI demo (demo/dist) ở /demo nếu đã `npm run build`."""
    from pathlib import Path

    from fastapi.staticfiles import StaticFiles

    dist = Path(__file__).resolve().parent.parent / "demo" / "dist"
    if dist.is_dir():
        app.mount("/demo", StaticFiles(directory=dist, html=True), name="demo")


def _recent_row(timing: dict | None, reason: str) -> dict:
    row = {"t": time.monotonic(), "reason": reason, "ttft": None, "tpot": None, "e2e": None,
           "out": 0}
    if timing and timing.get("first_token") is not None:
        n = timing["output_len"]
        row.update(ttft=timing["first_token"] - timing["arrival"], out=n,
                   e2e=(timing["last_token"] or timing["first_token"]) - timing["arrival"])
        if n > 1 and timing["last_token"] is not None:
            row["tpot"] = (timing["last_token"] - timing["first_token"]) / (n - 1)
    return row


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))]


def _window(recent, seconds: float, metrics: Metrics) -> dict:
    """Report động: các request xong trong `seconds` giây gần nhất."""
    cut = time.monotonic() - seconds
    rows = [r for r in recent if r["t"] >= cut]
    ok = [r for r in rows if r["reason"] in ("stop", "length")]
    span = min(seconds, time.monotonic() - rows[0]["t"]) if rows else seconds
    get = lambda k: [r[k] for r in ok if r[k] is not None]
    ttft, tpot, e2e = get("ttft"), get("tpot"), get("e2e")
    return {
        "seconds": seconds, "finished": len(rows), "ok": len(ok),
        "aborted": sum(r["reason"] == "abort" for r in rows),
        "rejected_total": sum(c._value.get() for c in metrics.rejected._metrics.values()),
        "req_per_s": len(ok) / span if span > 0 else 0.0,
        "ttft_p50": _pct(ttft, 0.5), "ttft_p99": _pct(ttft, 0.99),
        "tpot_p50": _pct(tpot, 0.5), "tpot_p99": _pct(tpot, 0.99),
        "e2e_p50": _pct(e2e, 0.5), "e2e_p99": _pct(e2e, 0.99),
        "out_tokens_mean": (sum(r["out"] for r in ok) / len(ok)) if ok else None,
    }


def _hist_count(h) -> float:
    return sum(b.get() for b in h._buckets)


class _Ctx:
    def __init__(self, rid, kind, model, created, prompt_len):
        self.rid, self.kind, self.model, self.created = rid, kind, model, created
        self.prompt_len = prompt_len
        self.n_out = 0

    def usage(self) -> dict:
        return {"prompt_tokens": self.prompt_len, "completion_tokens": self.n_out,
                "total_tokens": self.prompt_len + self.n_out}

    def chunk(self, text: str | None, finish: str | None, role: bool = False) -> dict:
        if self.kind == "chat":
            delta = {"role": "assistant", "content": ""} if role else (
                {"content": text} if text else {})
            ch = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}
            return {"id": self.rid, "object": "chat.completion.chunk", "created": self.created,
                    "model": self.model, "choices": [ch]}
        ch = {"index": 0, "text": text or "", "logprobs": None, "finish_reason": finish}
        return {"id": self.rid, "object": "text_completion", "created": self.created,
                "model": self.model, "choices": [ch]}


def _sse(obj) -> bytes:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()


async def _stream(h: Handle, worker: EngineWorker, ctx: _Ctx, finish, include_usage: bool):
    """Generator SSE. Client ngắt → Starlette huỷ task này (CancelledError tại `await get()`);
    `finally` gửi abort. KHÔNG nuốt CancelledError (bẫy weeks/Q2.md): để nó lan lên cho
    Starlette dọn dẹp."""
    last: Event | None = None
    try:
        if ctx.kind == "chat":
            yield _sse(ctx.chunk(None, None, role=True))
        while True:
            ev: Event = await h.out.get()
            if ev.error:
                last = ev
                yield _sse(error_body(ev.error, "server_error"))
                return  # đóng stream, không gửi [DONE]: client biết là không trọn
            if ev.token is not None:
                ctx.n_out += 1
            if ev.finished:
                last = ev
                if ev.text:
                    yield _sse(ctx.chunk(ev.text, None))
                fr = _finish_reason(ev.finish_reason)
                yield _sse(ctx.chunk(None, fr))
                if include_usage:
                    u = ctx.chunk(None, None)
                    u["choices"], u["usage"] = [], ctx.usage()
                    yield _sse(u)
                yield b"data: [DONE]\n\n"
                return
            if ev.text:
                yield _sse(ctx.chunk(ev.text, None))
    finally:
        if last is None:
            worker.abort(h)
        finish(last)


async def _collect(request: Request, h: Handle, worker: EngineWorker, ctx: _Ctx, finish):
    """Không stream: chờ đủ, đồng thời canh client ngắt. Starlette không tự huỷ handler khi
    client ngắt, và `request.is_disconnected()` (receive trong cancel scope đã huỷ) không bắt
    được trên uvicorn ở đây (lỗi thật đã gặp: request tiếp tục chạy 900 token sau khi client
    bỏ đi). Nên giữ một task chờ `receive()` thật: nó chỉ trả khi có `http.disconnect`."""
    parts: list[str] = []
    last: Event | None = None
    watch = asyncio.ensure_future(request.receive())
    try:
        while True:
            get = asyncio.ensure_future(h.out.get())
            done, _ = await asyncio.wait({get, watch}, return_when=asyncio.FIRST_COMPLETED)
            if get not in done:
                get.cancel()
                return Response(status_code=499)  # client đã đi; finally gửi abort
            ev: Event = get.result()
            if ev.token is not None:
                ctx.n_out += 1
            parts.append(ev.text)
            if ev.finished:
                last = ev
                break
    finally:
        watch.cancel()
        if last is None:
            worker.abort(h)
        finish(last)
    if last.error:
        return JSONResponse(error_body(last.error, "server_error"), status_code=500)
    text = "".join(parts)
    fr = _finish_reason(last.finish_reason)
    if ctx.kind == "chat":
        choice = {"index": 0, "message": {"role": "assistant", "content": text},
                  "logprobs": None, "finish_reason": fr}
        obj = "chat.completion"
    else:
        choice = {"index": 0, "text": text, "logprobs": None, "finish_reason": fr}
        obj = "text_completion"
    return JSONResponse({"id": ctx.rid, "object": obj, "created": ctx.created,
                         "model": ctx.model, "choices": [choice], "usage": ctx.usage()})


def _finish_reason(r: str | None) -> str:
    return r if r in ("stop", "length") else "stop"
