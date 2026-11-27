# Khối 7 (tuần 14–15): Server OpenAI và quan sát

> Mục tiêu khối: biến engine thành một **dịch vụ**: API giống OpenAI (để AIP-01 Gateway và mọi client OpenAI dùng được), stream từng token, huỷ khi client bỏ đi, từ chối sớm khi quá tải; rồi nhìn được bên trong lúc chạy thật (metrics, trace từng request, nhiệt và xung GPU) để trả lời câu hỏi “vì sao request này chậm”.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `server/worker.py` | Luồng engine duy nhất + cầu nối thread-safe (lệnh vào: `queue.Queue`; token ra: `asyncio.Queue` mỗi request) |
| `server/app.py` | FastAPI: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`; SSE; huỷ; 400/404/413/429; giới hạn body |
| `server/protocol.py` | Schema pydantic `extra="forbid"`, giới hạn độ dài, danh sách tham số không hỗ trợ → 400 |
| `server/observability.py` | Metrics Prometheus (không label theo request), trace OTel dựng sau khi request xong, đọc nvidia-smi ở luồng nền |
| `server/__main__.py` | `uv run python -m server --port 8000 [--otlp http://127.0.0.1:4318]` |
| `deploy/docker-compose.yml` | Prometheus, Grafana (+ image renderer), Jaeger, nvidia_gpu_exporter |
| `deploy/grafana/dashboards/mie.json` | Dashboard (sinh bằng `uv run python -m tools.make_dashboard`) |
| `bench/http_load.py` | Bộ tải open-loop qua HTTP, stream SSE, đo phía client |
| `tests/test_server.py` | 36 test: client `openai` chính thức, SSE, 1 000 lần ngắt, abort ≤ 1 bước, 400/404/413/429 |

---

## 1. Một luồng sở hữu GPU, event loop không bao giờ chờ GPU

### Hình dung
Nhà hàng có một bếp trưởng (engine) và nhiều bồi bàn (coroutine asyncio). Bồi bàn nhận order, chuyển phiếu vào khe (hàng lệnh), rồi đứng chờ ở quầy của **bàn mình** (asyncio.Queue). Bếp trưởng không bao giờ ra sảnh; bồi bàn không bao giờ vào bếp. Nếu bồi bàn tự nấu (gọi GPU trong event loop), trong 200 ms nấu món đó không ai được phục vụ, không ai biết khách nào đã bỏ về.

### Cơ chế
- `EngineWorker._run` (`server/worker.py:121`): vòng lặp của luồng `engine`. Rảnh thì **chặn** trên hàng lệnh tối đa 50 ms (`_drain(block=True)`, không quay tròn đốt CPU); có việc thì rút hết lệnh (`get_nowait`) rồi `engine.step()`.
- Token về: `h.loop.call_soon_threadsafe(h.out.put_nowait, ev)` (`worker.py:92`). `asyncio.Queue` **không** thread-safe; gọi `put_nowait` trực tiếp từ luồng khác có thể làm hỏng trạng thái loop. `call_soon_threadsafe` xếp lời gọi vào loop và đánh thức nó qua self-pipe.
- Tokenize: `await asyncio.to_thread(...)` (`server/app.py:181`). Prompt 200 000 ký tự tốn vài chục ms CPU; trong event loop thì chặn mọi stream khác.
- Engine **không** thread-safe (scheduler, allocator, KV pool, generator). Chỉ một luồng chạm vào nó → không cần khoá. Phía asyncio chỉ đọc vài số nguyên do luồng engine công bố (`num_running`, `num_waiting`, `kv_used_blocks`), chấp nhận lệch một bước.

### Vì sao không làm đơn giản hơn
- *Gọi `engine.step()` trong handler async*: mỗi bước 15–1 500 ms (đo bên dưới) → event loop đứng hình.
- *`run_in_executor(engine.step)` từ nhiều request*: nhiều luồng cùng gọi engine → race trên allocator (hai chuỗi cùng nhận một block = ghi đè KV của nhau; khối 5 đã thấy cái giá của lỗi kiểu này).
- *Nhiều tiến trình*: một GPU 4 GB không chứa nổi hai bản model + KV.

### Kiểm chứng
`uv run pytest tests/test_server.py -k "chat_matches or stream"` — kết quả qua HTTP trùng từng token với chạy engine trực tiếp (greedy).

---

## 2. Định dạng OpenAI và SSE

### Cơ chế
- Stream = `text/event-stream`; mỗi sự kiện một dòng `data: {json}\n\n`, kết thúc bằng `data: [DONE]`. Chat: chunk đầu `delta: {"role": "assistant", "content": ""}`, các chunk sau `delta: {"content": ...}`, chunk cuối `delta: {}` + `finish_reason` (`server/app.py:268`). `stream_options.include_usage` → thêm một chunk `choices: []` có `usage`.
- Chữ gửi đi là **phần mới đã giải mã trọn** (IncrementalDecoder khối 3) và đã qua bộ kiểm chuỗi dừng (giữ lại phần có thể là đầu của chuỗi dừng). Một token có thể cho 0 ký tự (nửa ký tự UTF-8 tiếng Việt) → không gửi chunk rỗng.
- Lỗi giữa stream: gửi `data: {"error": ...}` rồi **đóng, không gửi `[DONE]`** (SPEC mục 5) — client biết câu trả lời không trọn.
- `finish_reason`: `stop` (EOS hoặc chuỗi dừng), `length` (max_tokens hoặc max_model_len).

### Kiểm chứng
`uv run pytest tests/test_server.py -k "sse or done or stop_and_seed"`: chunk đầu có role, mọi `finish_reason` trước chunk cuối là `null`, ghép chunk = câu trả lời không stream, cùng seed cùng chữ, `stop=["7"]` không lộ “7”.

---

## 3. Client ngắt → abort → trả KV (F5)

### Hình dung
Khách bỏ về giữa bữa: bồi bàn phải báo bếp **ngay** để bếp thôi nấu và dọn bàn (block KV) cho khách khác. Nếu không báo, bếp nấu tiếp cho cái bàn trống tới khi xong món (max_tokens), giữ chỗ trong batch và KV suốt thời gian đó.

### Cơ chế
- **Stream**: Starlette chạy generator SSE song song với một task nghe `http.disconnect`; khi client ngắt, nó **huỷ** generator → `CancelledError` bay ra tại `await h.out.get()`. Khối `finally` (`app.py:300`) gửi lệnh `abort`. **Không bắt và nuốt `CancelledError`** (bẫy trong weeks/Q2.md): nuốt nó thì task không kết thúc đúng, Starlette không dọn kết nối.
- **Không stream**: Starlette **không** tự huỷ handler. `request.is_disconnected()` (receive trong cancel scope đã huỷ sẵn) **không bắt được** trên uvicorn ở đây — lỗi thật đã gặp: client bỏ đi, request vẫn chạy 900 token. Cách đúng: một task chờ `request.receive()` thật (`app.py:311`), task này chỉ xong khi có `http.disconnect`; `asyncio.wait({get, watch}, FIRST_COMPLETED)`.
- Phía engine: `abort` chỉ đặt cờ `seq.aborted`; `_schedule` ở **đầu bước kế tiếp** (`engine/engine.py:186`) bỏ chuỗi và trả block. Chuỗi bị huỷ khi đang ở hàng đợi cũng được dọn ở đó. Worker phát hiện chuỗi kết thúc mà không sinh token (abort) và gửi sự kiện cuối cho handle.

### Kiểm chứng (đo thật)
| Test | Kết quả |
|---|---|
| `test_disconnect_1000_no_leak`: 1 000 stream, 48 đồng thời, ngắt sau 0–2 chunk | 42–45 s (CPU fp32), sau đó **0 block rò**, `running`/`waiting` rỗng |
| `test_abort_frees_within_one_step` | abort → block về pool trong ≤ 1 bước forward |
| `test_non_stream_disconnect_aborts` | request 900 token bị bỏ sau 1 s → về rỗi trong < 30 s (không abort thì ≫ 30 s) |

---

## 4. Kiểm đầu vào: 400, 404, 413, 429

### Cơ chế
- **Schema** (`server/protocol.py`): `extra="forbid"` → trường lạ = 400. Các trường OpenAI có mà ta chưa làm (`n>1`, `logprobs`, `tools`, penalty ≠ 0, `response_format` khác text, `best_of`, `echo`, `suffix`…) được **khai báo riêng** để báo lỗi đúng tên tham số (`_unsupported`, `protocol.py:103`). Khoảng giá trị: `temperature ∈ [0, 2]`, `top_p ∈ (0, 1]`, `max_tokens ≥ 1`, `seed ∈ [0, 2⁶³)`, ≤ 4 chuỗi dừng mỗi chuỗi 1–64 ký tự, ≤ 256 message, mỗi nội dung ≤ 200 000 ký tự.
- **Prompt dạng mảng token ID** ở `/v1/completions` → 400 (chỉ nhận chuỗi). Lý do bảo mật: ID thô ngoài `[0, vocab)` từng làm sập tiến trình (lỗi #2 khối 3); engine vẫn kiểm lần hai (phòng thủ nhiều lớp).
- **Độ dài**: sau tokenize, `prompt ≥ max_model_len` → 400; `max_tokens + prompt > max_model_len` → 400 (giống OpenAI: báo lỗi, không lặng lẽ cắt). Không truyền `max_tokens` → `min(512, chỗ còn lại)`.
- **Body** (`BodyLimit`, `app.py:39`): chặn theo `Content-Length` **và** theo số byte thật (client dùng chunked transfer không khai báo độ dài). Bẫy đã gặp: ném ngoại lệ từ bên trong `receive()` thì `ServerErrorMiddleware` của Starlette bắt trước và trả **500**, rồi middleware của ta gửi tiếp → “response already completed”. Cách đúng: middleware đọc trọn body (≤ 1 MiB) **trước** khi gọi app, rồi phát lại.
- **429** (`app.py:199`): `inflight − running ≥ max_queue` (số đang chờ, đếm ở event loop — một luồng nên không race). `Retry-After` = ước lượng backlog / tốc độ xả hàng 30 s gần nhất, kẹp [1, 60] s. Gateway thấy 429 thì fallback ngay thay vì chờ timeout.
- Model sai tên → 404 `model_not_found`.

### Bẫy thật: luồng engine chết lặng lẽ
`stop` mặc định `None` không đi qua validator (pydantic không validate giá trị mặc định) → `StopChecker(None)` ném `TypeError` **trong luồng engine** → luồng chết, mọi request sau treo tới timeout 600 s của client OpenAI. Sửa hai lớp: chuẩn hoá `stop or ()`, và `_drain` bắt **mọi** ngoại lệ của một request (`worker.py:107`) để một request hỏng không giết dịch vụ; `/health` trả 503 nếu luồng chết.

### Kiểm chứng
`uv run pytest tests/test_server.py -k "400 or malformed or 404 or 413 or 429 or token_id"`; client OpenAI nhận `BadRequestError` và `RateLimitError` đúng kiểu.

---

## 5. Quan sát: metrics, trace, GPU

### Hình dung
Metrics là đồng hồ trên bảng điều khiển ô tô (tốc độ, nhiệt nước); trace là hộp đen của **một** chuyến đi cụ thể. Dashboard cho biết “hệ thống đang chậm”; trace cho biết “request này chậm vì chờ 27 s trong hàng đợi”.

### Cơ chế
- **Không label theo request id** (bẫy weeks/Q2.md): mỗi giá trị label là một chuỗi thời gian riêng trong Prometheus; label theo id = hàng triệu chuỗi, Prometheus hết RAM. Label chỉ có `endpoint`, `code`, `reason` (tập nhỏ cố định). Test `test_metrics_no_request_id_labels`.
- Histogram có thang theo độ lớn **đo thật** ở Q1: TTFT 10 ms–64 s, TPOT 5 ms–1 s, step 5 ms–5 s.
- Hook trong luồng engine (`Metrics.on_step`, `observability.py:62`) chỉ vài phép cộng — không đồng bộ GPU, không I/O.
- **Trace dựng sau** (`Tracer.record`, `observability.py:144`): engine đã ghi các mốc `perf_counter` (arrival, first_scheduled, first_token, last_token). Khi request xong, tạo span `request` với ba con `queue → prefill → decode` bằng `start_time`/`end_time` tường minh. Đổi đồng hồ: `off = time_ns() − perf_counter_ns()` lúc khởi động. Không thêm việc vào đường nóng; `BatchSpanProcessor` gửi OTLP ở luồng nền.
- GPU: hai nguồn — `nvidia_gpu_exporter` (container) và gauge `mie_gpu_*` do server tự đọc nvidia-smi mỗi 2 s ở luồng riêng (không dùng event loop, không dùng luồng engine).
- Docker trên máy này **không có nvidia runtime** (chỉ `runc`), nên `gpus: all` không chạy. Cách làm: gắn thẳng `/dev/nvidia0`, `/dev/nvidiactl`, `nvidia-smi` và `libnvidia-ml.so.1` của host vào container exporter — chạy được (`nvidia_smi_temperature_gpu` có số).
- Máy không có trình duyệt → chụp dashboard bằng `grafana-image-renderer` (`/render/d/mie`).

### Kiểm chứng (đo thật, 2026-11-27, GPU fp16, commit khối 7)
```
sudo docker compose -f deploy/docker-compose.yml up -d
uv run python -m server --port 8000 --otlp http://127.0.0.1:4318 &
uv run python -m bench.http_load --rate 4 --n 64 --seed 0 --tag=-block7
uv run python -m bench.http_load --rate 8 --n 96 --seed 1 --tag=-block7
curl -o docs/img/khoi7-dashboard.png "http://127.0.0.1:3000/render/d/mie/mie?width=1600&height=1500&kiosk"
sudo docker compose -f deploy/docker-compose.yml down
```

| Tải (open-loop, HTTP) | Thông lượng | TTFT p50 / p99 | TPOT p50 / p99 | ITL p50 / p99 | 429 |
|---|---|---|---|---|---|
| 4 req/s, 64 request | 127,7 tok/s | 1,99 / 17,6 s | 218 / 284 ms | 105 / 1 022 ms | 0 |
| 8 req/s, 96 request | 136,8 tok/s | 13,6 / 38,1 s | 218 / 264 ms | | 0 |

GPU 47 → 57 °C, xung 1 785 MHz. Ảnh: `docs/img/khoi7-dashboard.png`.

### Từ dashboard chỉ ra vì sao một request chậm (nghiệm thu tuần 15)
Request chậm nhất trong Jaeger: **45,2 s** = queue **27,4 s** + prefill 0,36 s + decode **17,5 s** (118 token → 148 ms/token). Đọc dashboard cùng khoảng thời gian:
1. *Queue time p99 ~60 s, hàng đợi lên 40, batch đứng ở 32* (= `max_batch`): tải đưa vào (4 req/s × ~80 token ≈ 320 tok/s) **lớn hơn** khả năng (~130 tok/s). Hệ thống bão hoà; request đến sau xếp hàng. Đây là phần lớn nhất (27 s).
2. *Thời gian một bước p50 ~100 ms nhưng p99 ~1,5 s*: bước có prefill nhiều prompt cùng lúc (M > 64 token) đi qua **cuBLAS fp16 (HMMA chậm 33×)**. Mỗi bước như vậy làm **mọi** chuỗi đang decode khựng 1,5 s → ITL p99 1 s, TPOT 218 ms.
3. *Batch 32*: decode mỗi bước đọc W 4 lần (GEMV nhóm 8) + attention gom K/V của 32 chuỗi.
4. Preempt = 0, 429 = 0 (max_queue 256 chưa chạm), nhiệt/xung ổn định → không phải throttle.

Kết luận dẫn sang khối sau: (2) sửa bằng GEMM tự viết cho prefill (khối 8–9), (3) bằng attention paged + CUDA Graphs (khối 9–11). (1) là bản chất của quá tải — lời giải là 429 sớm hơn (giảm `max_queue`) để gateway fallback.

---

## 6. Bẫy đã gặp thật

1. **Luồng engine chết vì `stop=None`** (mục 4) — mọi request sau treo 600 s. Bài học: luồng nền phải bắt mọi ngoại lệ theo từng đơn vị việc, và `/health` phải phản ánh luồng sống.
2. **`is_disconnected()` không bắt được ngắt** ở request không stream (mục 3).
3. **413 thành 500** khi ném ngoại lệ trong `receive()` (mục 4).
4. **Test 429 sai thứ tự**: gửi 3 request cùng lúc vào hàng `max_queue = 2` — request thứ ba tự nhận 429 trước khi request đầu vào batch. Hành vi đúng, test sai; sửa bằng cách chờ từng trạng thái (`running == 1` rồi mới gửi tiếp).
5. **Benchmark xếp hàng hàng nghìn launch** (khối 8 nhưng gặp lúc này): khởi động “chạy 0,3 s” không đồng bộ với kernel 100 ms → CPU xếp ~1 000 launch, GPU chạy backlog 20 phút.

## 7. Bài tập cho bạn

1. Viết lại `EngineWorker` không nhìn code (hàng lệnh, `call_soon_threadsafe`, sự kiện cuối khi abort). Kiểm: `uv run pytest tests/test_server.py -k "disconnect or abort"`.
2. Đổi `max_queue` xuống 16 rồi chạy lại `bench.http_load --rate 8`: bao nhiêu 429? TTFT p99 của request được nhận giảm bao nhiêu? Đó là đánh đổi gateway muốn.
3. Thêm metric `mie_prefill_tokens_per_step` (histogram) và panel; dùng nó chứng minh câu “bước chậm là bước prefill lớn”.
4. Thử thay `call_soon_threadsafe` bằng `h.out.put_nowait` trực tiếp từ luồng engine, chạy test 1 000 lần ngắt vài lần — quan sát (và giải thích) vì sao có lúc treo.
5. Mở Jaeger (`http://127.0.0.1:16686`), tìm request có `preemptions > 0` khi chạy với `--max-batch 64` và pool KV nhỏ; span prefill của nó trông thế nào?

## 8. Câu hỏi phỏng vấn

1. **Vì sao engine chạy ở luồng riêng mà không trong event loop?** — Forward 15–1 500 ms chặn loop; engine không thread-safe → đúng một chủ sở hữu.
2. **Làm sao chuyển dữ liệu từ luồng thường vào asyncio an toàn?** — `loop.call_soon_threadsafe`; `asyncio.Queue` không thread-safe.
3. **Client ngắt thì giải phóng tài nguyên thế nào, trong bao lâu?** — Huỷ task → `finally` gửi abort → cờ → `_schedule` bước sau trả block; ≤ 1 bước. Đừng nuốt `CancelledError`.
4. **429 khác 503 thế nào, Retry-After tính ra sao?** — 429: client nên giảm tốc/thử lại sau; tính theo backlog / tốc độ xả; gateway dùng để fallback.
5. **Vì sao không label metrics theo request id?** — Bùng số chuỗi thời gian (cardinality); dùng trace cho từng request.
6. **Từ dashboard, phân biệt “chậm vì hàng đợi” và “chậm vì từng bước” thế nào?** — Queue time vs step time/ITL; batch đứng ở trần = bão hoà.
7. **Những đầu vào nào phải kiểm ở một inference server?** — Kích thước body, độ dài text, max_tokens + prompt ≤ ngữ cảnh, số chuỗi dừng, token ID (hoặc cấm), khoảng giá trị sampling, trường lạ.
8. **Vì sao trace dựng sau khi request xong thay vì mở span trực tiếp trong engine?** — Không thêm việc/khoá vào đường nóng; engine đã có mốc thời gian.
