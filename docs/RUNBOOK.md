# RUNBOOK: vận hành mini-inference-engine (khối 22)

> Mọi hành vi dưới đây đã được **kích hoạt thật** trên GTX 1650 (tools/fault_inject.py, tools/soak.py, tools/thermal.py, llm-gateway bench/gameday_mini_engine.py); số đo ở docs/PERF.md và guide khối 22. Một tiến trình, một GPU, không HA.

## Khởi động / dừng
```bash
uv run python -m server --port 8000 [--max-batch 32] [--max-queue 256] [--max-model-len 4096]
curl -s localhost:8000/health            # 200 khi sẵn sàng (~3 s sau khi model đã có trong cache đĩa)
kill -TERM <pid>                         # dừng; stream đang chạy bị cắt (client thấy thiếu [DONE])
```
Trước khi chạy: `nvidia-smi` — Ollama/app khác giữ VRAM thì `ollama stop <model>`. Server **cấp trước** pool KV (~2,4 GB) → tổng ~3,4 GB; không chạy chung GPU 4 GB với engine khác.

## Tín hiệu (`/metrics`)
| Metric | Bình thường | Bất thường → mục |
|---|---|---|
| `mie_queue_waiting` | ≈ 0 ở tải thường | tăng mãi → **qua-tai** |
| `mie_rejected_total{reason}` | 0 | tăng → **qua-tai** (429) hoặc **request-xau** (400/413) |
| `mie_kv_blocks_used` | về 0 khi rảnh | > 0 khi không còn request → **ro-kv** |
| `mie_preemptions_total` | 0 | tăng → **thieu-kv** |
| `mie_step_seconds` p99 | 6–60 ms (B 1–32) | vọt lên ~1 s → **prefill-dai** |
| `mie_gpu_*` nhiệt độ / xung | ≤ 80 °C | xung SM giảm, throttle 0x20/0x40 → **nhiet** |

## qua-tai
Triệu chứng: 429 + `Retry-After`, `mie_queue_waiting` cao. Đây là **thiết kế** (admission control), không phải lỗi. Phía trước có AIP-01 gateway: nó fallback trước byte đầu (đã kiểm: 40 request vào hàng đợi 2 → 37 fallback, 40/40 ok). Xử lý: tăng `--max-queue` chỉ khi TTFT p99 còn trong SLO; nếu không, thêm bản sao (một GPU một bản sao).

## request-xau
Prompt ≥ `max_model_len` → **400 ngay** (`prompt 9030 token ≥ max_model_len 4096`), không chạm GPU. Body > `--max-body-bytes` → 413. Trường lạ (tools, logprobs, n > 1…) → 400. Không cần xử lý phía server; báo client.

## thieu-kv
Pool 11 028 block × 16 token (0.5B, mặc định) **lớn hơn** `max_batch × max_model_len` = 32 × 4 096 → với cấu hình mặc định không thể hết KV (đã thử 64 prompt ~3 700 token đồng thời: 64/64 xong, 0 preempt, block về 0). Nếu đổi model lớn hơn hoặc tăng `--max-batch`: preempt sẽ xuất hiện (recompute, ADR-0003) — chậm nhưng đúng. Preempt liên tục → giảm `--max-batch`.

## ro-kv
`mie_kv_blocks_used` > 0 khi không có request: rò block. Đã kiểm 1 000 lần ngắt (test_server) và soak 8 giờ với 2 849 client bỏ đi giữa stream (results/soak/) → về 0.

## vram-tang
VRAM tăng ~90 MiB trong vài giờ đầu rồi phẳng (soak 8 giờ: 3 460 → 3 552 MiB, 4 giờ cuối không đổi) là caching allocator của PyTorch gặp shape mới — bình thường. Tăng **không dừng** → nghi rò tensor; so `torch.cuda.memory_allocated` với `memory_reserved`. Nếu gặp: lấy `/metrics` + log, khởi động lại (mất request đang chạy), mở issue kèm thứ tự sự kiện.

## engine-chet
SIGKILL / OOM của tiến trình / lỗi CUDA: client đang stream thấy kết nối đóng **không có `[DONE]`** (đã kiểm: `RemoteProtocolError` sau 451 token). Gateway: stream đã có nội dung → `stream_interrupted` (không đổi model giữa câu); request mới → fallback. Khởi động lại: ~2,6 s. Kiểm `dmesg | grep -i nvrm` nếu là lỗi driver.

## client-cham
Engine **không chờ** client đọc: token xếp vào hàng đợi asyncio của request. 4 client đọc 2 dòng/s cùng 8 client thường: TPOT client thường 16,7 ms (đối chứng 12 client thường: 24,0 ms) — không bị kéo theo; block trả đủ khi xong. Rủi ro còn lại: client cực chậm với `max_tokens` lớn giữ RAM (vài KB/token) đến khi xong — chấp nhận.

## prefill-dai
Prompt rất dài làm một bước kéo dài → ITL của mọi chuỗi khựng. Chunked prefill (khối 16) giới hạn: ITL p99 0,14 s với prompt 3 000 token. Nếu vẫn cao: giảm ngân sách chunk.

## nhiet
Laptop: GPU bị giới hạn công suất (throttle 0x4, ~49 W) trước khi tới giới hạn nhiệt. Thông lượng theo nhiệt độ: results/thermal.json, guide khối 22. Đặt laptop trên đế thoáng; đừng so số đo lúc máy lạnh với lúc nóng.

## laptop-ngu
Soak dài: tắt suspend (`systemd-inhibit --what=sleep:idle uv run python -m tools.soak ...`) và cắm sạc. Khoảng trống > 120 s giữa hai mẫu được `tools.soak --summarize` báo là `gaps_over_120s`.
