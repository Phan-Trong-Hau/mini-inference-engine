"""Khối 7: server OpenAI (F4), client ngắt → giải phóng KV (F5), 400/413/429 (F6), dùng client
`openai` chính thức. Engine thật (Qwen 0.5B fp32 CPU), uvicorn thật trên cổng ngẫu nhiên."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import httpx
import openai
import pytest
import uvicorn

from engine.sampling import SamplingParams
from server.app import create_app
from tests.conftest import MODEL


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Running:
    def __init__(self, eng, **kw):
        self.eng = eng
        self.asgi = create_app(eng, model_name=MODEL, gpu_metrics=False, **kw)
        self.app = self.asgi.app if hasattr(self.asgi, "max") else self.asgi
        self.worker = self.app.state.worker
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.server = uvicorn.Server(uvicorn.Config(self.asgi, port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                break
            time.sleep(0.05)
        return self

    def __exit__(self, *a):
        self.server.should_exit = True
        self.thread.join(10)

    def client(self) -> openai.OpenAI:
        return openai.OpenAI(base_url=self.url + "/v1", api_key="x", max_retries=0, timeout=120)

    def wait_idle(self, timeout=60.0) -> None:
        t = time.time()
        while time.time() - t < timeout:
            w = self.worker
            if (self.app.state.state["inflight"] == 0 and w.num_running == 0
                    and w.num_waiting == 0 and not self.eng.has_work()):
                return
            time.sleep(0.05)
        raise AssertionError("server không về trạng thái rỗi")


@pytest.fixture(scope="module")
def server(cpu_model):
    from engine.engine import EngineConfig, LLMEngine

    eng = LLMEngine(EngineConfig(model=MODEL, device="cpu", dtype="float32", num_blocks=256,
                                 max_batch=64, max_model_len=1024), model=cpu_model)
    with Running(eng, max_queue=512, demo=True) as r:
        yield r


MSG = [{"role": "user", "content": "Thủ đô của Việt Nam là gì?"}]


# ---------- F4: API đúng định dạng, client OpenAI chính thức ----------
def test_models(server):
    ms = server.client().models.list()
    assert [m.id for m in ms.data] == [MODEL]


def test_chat_matches_engine(server):
    c = server.client()
    r = c.chat.completions.create(model=MODEL, messages=MSG, max_tokens=12, temperature=0)
    ids = server.eng.tokenizer.encode_chat(MSG)
    # cùng engine, greedy: kết quả HTTP = kết quả gọi engine trực tiếp
    ref = server.eng.tokenizer.decode(_direct(server, ids, 12))
    assert r.choices[0].message.content.strip() == ref.strip()
    assert r.usage.prompt_tokens == len(ids)
    assert r.choices[0].finish_reason in ("stop", "length")
    assert r.object == "chat.completion"


def _direct(server, ids, n):
    # chạy qua worker (không chạm engine từ luồng test khi server đang sống)
    c = server.client()
    r = c.completions.create(model=MODEL, prompt="x", max_tokens=1)  # đảm bảo worker sống
    assert r.choices
    out = []

    async def go():
        from server.worker import Handle

        h = Handle("direct", asyncio.get_running_loop())
        server.worker.submit(h, ids, SamplingParams(max_tokens=n), time.perf_counter())
        while True:
            e = await h.out.get()
            if e.token is not None:
                out.append(e.token)
            if e.finished:
                return

    asyncio.run(go())
    return [t for t in out if t not in server.eng.cfg.eos_token_ids]


def test_chat_stream_sse(server):
    c = server.client()
    chunks = list(c.chat.completions.create(model=MODEL, messages=MSG, max_tokens=12,
                                            temperature=0, stream=True,
                                            stream_options={"include_usage": True}))
    assert chunks[0].choices[0].delta.role == "assistant"
    text = "".join(ch.choices[0].delta.content or "" for ch in chunks if ch.choices)
    finals = [ch.choices[0].finish_reason for ch in chunks if ch.choices]
    assert finals[-1] in ("stop", "length") and all(f is None for f in finals[:-1])
    assert chunks[-1].usage.completion_tokens >= 1
    r = c.chat.completions.create(model=MODEL, messages=MSG, max_tokens=12, temperature=0)
    assert text == r.choices[0].message.content


def test_completions_stream_and_done(server):
    with httpx.stream("POST", server.url + "/v1/completions", json={
            "model": MODEL, "prompt": "1, 2, 3,", "max_tokens": 5, "stream": True,
            "temperature": 0}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [ln for ln in r.iter_lines() if ln]
    assert all(ln.startswith("data: ") for ln in lines)
    assert lines[-1] == "data: [DONE]"
    objs = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert all(o["object"] == "text_completion" for o in objs)
    assert objs[-1]["choices"][0]["finish_reason"] == "length"


def test_stop_and_seed(server):
    c = server.client()
    a = c.completions.create(model=MODEL, prompt="Count: 1, 2, 3,", max_tokens=20,
                             temperature=0.9, seed=7)
    b = c.completions.create(model=MODEL, prompt="Count: 1, 2, 3,", max_tokens=20,
                             temperature=0.9, seed=7)
    assert a.choices[0].text == b.choices[0].text
    s = c.completions.create(model=MODEL, prompt="1, 2, 3, 4,", max_tokens=30, temperature=0,
                             stop=["7"])
    assert "7" not in s.choices[0].text and s.choices[0].finish_reason == "stop"


# ---------- 400 / 404 / 413 ----------
@pytest.mark.parametrize("extra,param", [
    ({"n": 2}, "n"), ({"logprobs": True}, "logprobs"),
    ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
    ({"presence_penalty": 0.5}, "presence_penalty"),
    ({"response_format": {"type": "json_object"}}, "response_format"),
    ({"temperature": 3}, "temperature"), ({"top_p": 0}, "top_p"),
    ({"max_tokens": 0}, "max_tokens"), ({"max_tokens": 10**9}, "max_tokens"),
    ({"seed": -1}, "seed"), ({"stop": ["a"] * 5}, "stop"), ({"stop": [""]}, "stop"),
    ({"bogus_field": 1}, "bogus_field"), ({"stream_options": {"include_usage": True}},
                                          "stream_options"),
])
def test_unsupported_or_invalid_400(server, extra, param):
    r = httpx.post(server.url + "/v1/chat/completions",
                   json={"model": MODEL, "messages": MSG, **extra})
    assert r.status_code == 400, r.text
    e = r.json()["error"]
    assert e["type"] == "invalid_request_error"
    assert param in (e["param"] or "") or param in e["message"]


def test_openai_client_gets_400(server):
    with pytest.raises(openai.BadRequestError):
        server.client().chat.completions.create(model=MODEL, messages=MSG, n=2)


@pytest.mark.parametrize("body", [b"not json", b"[1,2]", b'{"model": 1}',
                                  json.dumps({"model": MODEL, "messages": []}).encode(),
                                  json.dumps({"model": MODEL, "messages": [
                                      {"role": "tool", "content": "x"}]}).encode(),
                                  json.dumps({"model": MODEL, "messages": [
                                      {"role": "user", "content": [{"type": "image_url"}]}]}
                                  ).encode()])
def test_malformed_400(server, body):
    r = httpx.post(server.url + "/v1/chat/completions", content=body,
                   headers={"content-type": "application/json"})
    assert r.status_code == 400, r.text


def test_completion_token_id_prompt_rejected(server):
    # prompt dạng mảng token ID: không hỗ trợ → 400 (không bao giờ đưa ID thô vào embedding)
    r = httpx.post(server.url + "/v1/completions",
                   json={"model": MODEL, "prompt": [1, 2, 10**9]})
    assert r.status_code == 400


def test_prompt_too_long_400(server):
    r = httpx.post(server.url + "/v1/completions",
                   json={"model": MODEL, "prompt": "hello " * 1100, "max_tokens": 1})
    assert r.status_code == 400 and "max_model_len" in r.json()["error"]["message"]


def test_wrong_model_404(server):
    r = httpx.post(server.url + "/v1/completions", json={"model": "gpt-4", "prompt": "x"})
    assert r.status_code == 404


def test_body_too_large_413(server):
    big = json.dumps({"model": MODEL, "prompt": "a" * (2 << 20)})
    r = httpx.post(server.url + "/v1/completions", content=big,
                   headers={"content-type": "application/json"})
    assert r.status_code == 413

    def chunks():  # chunked, không có Content-Length: vẫn phải chặn theo byte thật
        for _ in range(40):
            yield b"a" * 65536

    r = httpx.post(server.url + "/v1/completions", content=chunks(),
                   headers={"content-type": "application/json"})
    assert r.status_code == 413


# ---------- F5: client ngắt → abort, không rò block ----------
def test_disconnect_1000_no_leak(server):
    server.wait_idle()
    alloc = server.eng.kv.allocator
    assert alloc.num_free == alloc.num_blocks

    async def one(client: httpx.AsyncClient, i: int):
        body = {"model": MODEL, "prompt": f"Story {i}:", "max_tokens": 200, "stream": True,
                "ignore_eos": True}
        async with client.stream("POST", server.url + "/v1/completions", json=body) as r:
            assert r.status_code == 200
            n = 0
            async for line in r.aiter_lines():  # đọc 0–2 token rồi ngắt giữa chừng
                if line.startswith("data: "):
                    n += 1
                    if n > i % 3:
                        break

    async def main():
        lim = httpx.Limits(max_connections=64)
        async with httpx.AsyncClient(limits=lim, timeout=120) as client:
            sem = asyncio.Semaphore(48)

            async def guarded(i):
                async with sem:
                    await one(client, i)

            await asyncio.gather(*(guarded(i) for i in range(1000)))

    asyncio.run(main())
    server.wait_idle(120)
    assert alloc.num_free == alloc.num_blocks, "rò block KV sau 1000 lần ngắt"
    assert not server.eng.running and not server.eng.waiting
    m = httpx.get(server.url + "/metrics").text
    assert 'mie_finished_total{reason="abort"}' in m


def test_abort_frees_within_one_step(server):
    """F5 chặt: từ lúc lệnh abort tới lúc block về pool ≤ 1 bước engine."""
    server.wait_idle()
    w = server.worker
    from server.worker import Handle

    async def go():
        h = Handle("abort-test", asyncio.get_running_loop())
        w.submit(h, server.eng.tokenizer.encode("Once upon a time"),
                 SamplingParams(max_tokens=500, ignore_eos=True), time.perf_counter())
        for _ in range(3):
            await h.out.get()
        assert w.kv_used_blocks > 0
        s0 = w.steps
        w.abort(h)
        ev = await h.out.get()
        while not ev.finished:
            ev = await h.out.get()
        return ev, w.steps - s0

    ev, steps = asyncio.run(go())
    assert ev.finish_reason == "abort"
    # bước đang chạy khi abort tới (có thể sinh thêm 1 token) + bước dọn = tối đa 2 lần step,
    # nhưng block được trả NGAY ở đầu bước kế tiếp sau khi lệnh được đọc: ≤ 1 bước forward.
    assert steps <= 2
    server.wait_idle()
    assert w.kv_used_blocks == 0


def test_non_stream_disconnect_aborts(server):
    server.wait_idle()

    async def go():
        async with httpx.AsyncClient() as c:
            try:
                await asyncio.wait_for(c.post(server.url + "/v1/completions", json={
                    "model": MODEL, "prompt": "Long story:", "max_tokens": 900,
                    "ignore_eos": True}), timeout=1.0)
            except TimeoutError:
                pass

    asyncio.run(go())
    server.wait_idle(30)  # nếu không abort, 900 token CPU sẽ mất ≫ 30 s
    assert server.eng.kv.allocator.num_free == server.eng.kv.allocator.num_blocks


# ---------- F6: hàng đợi đầy → 429 + Retry-After ----------
def test_queue_full_429(cpu_model):
    from engine.engine import EngineConfig, LLMEngine

    eng = LLMEngine(EngineConfig(model=MODEL, device="cpu", dtype="float32", num_blocks=64,
                                 max_batch=1, max_model_len=512), model=cpu_model)
    with Running(eng, max_queue=2) as r:
        async def go():
            async with httpx.AsyncClient(timeout=180) as c:
                body = {"model": MODEL, "prompt": "Tell me a story", "max_tokens": 120,
                        "ignore_eos": True}
                post = lambda: asyncio.create_task(c.post(r.url + "/v1/completions", json=body))

                async def until(cond):
                    for _ in range(500):
                        if cond():
                            return
                        await asyncio.sleep(0.02)
                    raise AssertionError("hết giờ chờ trạng thái")

                tasks = [post()]  # 1 vào batch (max_batch = 1)
                await until(lambda: r.worker.num_running == 1)
                tasks += [post(), post()]  # 2 chờ = hàng đợi đầy (max_queue = 2)
                await until(lambda: r.app.state.state["inflight"] == 3)
                extra = await c.post(r.url + "/v1/completions", json=body)

                def via_openai():  # client OpenAI chính thức nhận RateLimitError (429)
                    try:
                        r.client().completions.create(model=MODEL, prompt="x", max_tokens=1)
                    except openai.RateLimitError as e:
                        return e
                    return None

                oe = await asyncio.to_thread(via_openai)
                done = await asyncio.gather(*tasks)
                return extra, oe, done

        extra, oe, done = asyncio.run(go())
        assert extra.status_code == 429
        assert int(extra.headers["Retry-After"]) >= 1
        assert extra.json()["error"]["type"] == "rate_limit_exceeded"
        assert oe is not None and oe.status_code == 429
        assert all(d.status_code == 200 for d in done)
        r.wait_idle()
        assert eng.kv.allocator.num_free == eng.kv.allocator.num_blocks


def test_metrics_no_request_id_labels(server):
    m = httpx.get(server.url + "/metrics").text
    assert "mie_ttft_seconds_bucket" in m and "mie_tpot_seconds_bucket" in m
    assert "chatcmpl-" not in m and "cmpl-" not in m  # không label theo request id


def test_health(server):
    assert httpx.get(server.url + "/health").json()["status"] == "ok"


def test_demo_stats(server):
    """UI demo đọc /v1/demo/stats: đếm token tăng sau một request, KV về 0 khi rảnh."""
    import httpx

    before = httpx.get(f"{server.url}/v1/demo/stats").json()
    server.client().chat.completions.create(model=MODEL, messages=MSG, max_tokens=8,
                                            temperature=0)
    server.wait_idle()
    after = httpx.get(f"{server.url}/v1/demo/stats").json()
    assert after["alive"] and after["model"] == MODEL
    assert after["output_tokens"] >= before["output_tokens"] + 8
    assert after["kv_used"] == 0 and after["kv_total"] > 0
    assert after["steps"]["count"] > before["steps"]["count"]
    w = after["window"]
    assert w["ok"] >= 1 and w["ttft_p50"] > 0 and w["tpot_p50"] > 0


def test_demo_load(server):
    """Người dùng ảo chạy trong server đi trọn đường HTTP; đặt 0 thì dừng và KV về 0."""
    import time as _t

    import httpx

    assert httpx.post(f"{server.url}/v1/demo/load", json={"users": 4}).json() == {"users": 4}
    deadline = _t.time() + 60
    while _t.time() < deadline:
        s = httpx.get(f"{server.url}/v1/demo/stats").json()
        if s["load"]["ok"] >= 4:
            break
        _t.sleep(0.5)
    assert s["load"]["ok"] >= 4 and s["load"]["failed"] == 0
    assert httpx.post(f"{server.url}/v1/demo/load", json={"users": 0}).json() == {"users": 0}
    server.wait_idle()
    assert httpx.get(f"{server.url}/v1/demo/stats").json()["kv_used"] == 0
    assert httpx.post(f"{server.url}/v1/demo/load", json={"users": "x"}).status_code == 400


def test_demo_load_rejects_non_json(server):
    """Form/text (gửi được từ trang web lạ không cần preflight) bị từ chối: chống CSRF."""
    import httpx

    r = httpx.post(f"{server.url}/v1/demo/load", content='{"users": 4}',
                   headers={"Content-Type": "text/plain"})
    assert r.status_code == 415
    assert httpx.get(f"{server.url}/v1/demo/stats").json()["load"]["users"] == 0


def test_demo_inside(server):
    """Ảnh chụp bên trong engine: thấy chuỗi đang chạy và bước gần nhất khi có tải."""
    import time as _t

    import httpx

    httpx.get(f"{server.url}/v1/demo/inside")  # bật ảnh chụp
    httpx.post(f"{server.url}/v1/demo/load", json={"users": 3})
    seen_seq, snap = False, {}
    deadline = _t.time() + 30
    while _t.time() < deadline and not seen_seq:
        snap = httpx.get(f"{server.url}/v1/demo/inside").json()
        seen_seq = any(x["state"] in ("prefill", "decode") for x in snap["seqs"])
        _t.sleep(0.2)
    httpx.post(f"{server.url}/v1/demo/load", json={"users": 0})
    assert seen_seq and snap["steps"] and snap["max_batch"] >= 1
    s = snap["steps"][-1]
    assert s["batch"] >= 1 and s["ms"] > 0
    server.wait_idle()


def test_demo_inside_hides_other_clients_text(server):
    """Chữ của request không đánh dấu demo (client thật) không bị lộ qua /v1/demo/inside."""
    import threading as _th

    import httpx

    httpx.get(f"{server.url}/v1/demo/inside")
    snaps = []

    def poll():
        for _ in range(40):
            snaps.append(httpx.get(f"{server.url}/v1/demo/inside").json())
            time.sleep(0.05)

    t = _th.Thread(target=poll)
    t.start()
    server.client().chat.completions.create(model=MODEL, messages=MSG, max_tokens=24, temperature=0)
    t.join()
    rows = [x for s in snaps for x in s["seqs"]]
    assert rows and all(x["tail"] == "" for x in rows)


def test_demo_endpoints_off_by_default(cpu_model):
    import httpx

    from engine.engine import EngineConfig, LLMEngine

    eng = LLMEngine(EngineConfig(model=MODEL, device="cpu", dtype="float32", num_blocks=64,
                                 max_batch=4, max_model_len=256), model=cpu_model)
    with Running(eng) as r:
        assert httpx.get(f"{r.url}/v1/demo/inside").status_code == 404
        assert httpx.post(f"{r.url}/v1/demo/load", json={"users": 1}).status_code == 404
        assert httpx.get(f"{r.url}/demo/").status_code == 404


def test_demo_rejects_foreign_host(server):
    """DNS rebinding: request tới đúng 127.0.0.1 nhưng Host là tên miền lạ bị từ chối."""
    import httpx

    r = httpx.get(f"{server.url}/v1/demo/inside", headers={"Host": "evil.example"})
    assert r.status_code == 400
    assert httpx.get(f"{server.url}/v1/demo/inside").status_code == 200
