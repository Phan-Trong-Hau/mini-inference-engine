# Đặc tả kỹ thuật: Mini Inference Engine

Bản thiết kế ban đầu. Ngưỡng là giả thuyết, phải kiểm chứng ở tuần tương ứng ([PLAN.md](PLAN.md)). Con số nào chưa đo thì ghi “chưa đo”, không đoán.

## 1. Bài toán

Một model ngôn ngữ sinh chữ **từng token một**. Mỗi token mới cần đọc lại **toàn bộ trọng số** model (khoảng 1 GB với 0.5B fp16) và toàn bộ ngữ cảnh trước đó. Phục vụ một người thì GPU gần như ngồi chờ bộ nhớ. Phục vụ nhiều người cùng lúc thì vướng ba việc: bộ nhớ KV cache, lập lịch, và độ trễ của từng người.

Engine này giải ba việc đó, đo từng bước, và giải thích được vì sao nhanh hay chậm.

## 2. Người dùng

| Ai | Cần gì |
|---|---|
| AIP-01 Gateway | API giống OpenAI, lỗi rõ ràng, báo quá tải sớm (429 + Retry-After) để fallback |
| Lập trình viên ứng dụng | Streaming, huỷ được, kết quả tái lập khi có seed |
| Người vận hành | Metrics, giới hạn tài nguyên, không sập khi quá tải |
| Chính mình (người học) | Mỗi tối ưu có số đo và lý do |

## 3. Yêu cầu

| Mã | Yêu cầu | Kiểm bằng | Tuần |
|---|---|---|---|
| F1 | Greedy ra token giống HF transformers | Test khớp token, fp32 CPU | 2, 5 |
| F2 | Batch, paged KV, preemption, chunked prefill không đổi kết quả | Test so với chạy một mình | 9–10, 22, 34 |
| F3 | Sampling đúng phân phối; cùng seed cùng kết quả | Chi-square, test seed | 5 |
| F4 | `/v1/chat/completions`, `/v1/completions`, `/v1/models`, stream SSE | Client OpenAI chính thức | 14 |
| F5 | Client ngắt → giải phóng KV trong ≤1 bước | Test ngắt 1.000 lần | 14 |
| F6 | Quá tải → 429 + Retry-After, không OOM, không treo | Tải 3× khả năng | 10, 14, 46 |
| F7 | Structured output JSON hợp lệ 100% | Test grammar | 38 |
| N1 | Thông lượng: continuous batching ≥3× tuần tự | bench/throughput | 10 |
| N2 | Trễ: p99 TPOT ≤100 ms (0.5B, tải danh nghĩa) | Open-loop | 10, 34 |
| N3 | Bộ nhớ: lãng phí KV ≤10% | Đếm slot dùng/cấp | 9 |
| N4 | Kernel: decode attention ≥60% băng thông đỉnh đo được (khối 10: 56,0%, chưa đạt) | Roofline | 21 |
| N5 | Không rò VRAM khi chạy dài | Soak 8 giờ, bộ nhớ phẳng | 47 |

## 4. Model và phần cứng

| Mục | Giá trị |
|---|---|
| Model chính | Qwen2.5-0.5B-Instruct: 24 layer, hidden 896, 14 head Q, 2 head KV (GQA), head_dim 64, vocab 151.936, trọng số gắn embedding |
| Model phụ | Qwen2.5-1.5B-Instruct: 28 layer, hidden 1536, 12 head Q, 2 head KV, head_dim 128 |
| dtype | fp16 trên GPU (Turing không có bf16); fp32 trên CPU để test đúng |
| GPU | GTX 1650 4 GB, Turing sm_75, không Tensor Core fp16 dạng Ampere, không FlashAttention-2 |
| KV mỗi token (0.5B, fp16) | 2 × 24 × 2 × 64 × 2 byte = **12 KiB** |
| KV mỗi token (1.5B, fp16) | 2 × 28 × 2 × 128 × 2 byte = **28 KiB** |

Ước lượng trần (đo thật ở tuần 4): mỗi bước decode phải đọc ~1 GB trọng số. Với băng thông cỡ 100–190 GB/s, batch 1 bị chặn quanh **5–10 ms/token**. Tăng batch thì đọc trọng số một lần cho nhiều chuỗi, nên continuous batching là đòn bẩy lớn nhất.

## 5. API

| API | Ghi chú |
|---|---|
| POST /v1/chat/completions | messages, max_tokens, temperature, top_p, top_k*, seed, stop, stream, response_format* |
| POST /v1/completions | prompt dạng chuỗi |
| GET /v1/models | model đang nạp |
| GET /health | sống / sẵn sàng |
| GET /metrics | Prometheus |

`*` là mở rộng. Tham số không hỗ trợ (n>1, logprobs, tools) → **400**, không lặng lẽ bỏ qua.

| Lỗi | HTTP | Ý nghĩa |
|---|---|---|
| Tham số sai, không hỗ trợ | 400 | Sửa request |
| Prompt quá dài | 400 | Vượt max_model_len |
| Hàng đợi đầy | 429 + Retry-After | Gateway nên fallback |
| Engine lỗi nội bộ | 500 | Ghi log kèm request id |
| Lỗi giữa stream | sự kiện `error` trong SSE rồi đóng | Không gửi nửa câu như thể xong |

`finish_reason`: `stop` (EOS hoặc chuỗi dừng), `length` (max_tokens hoặc max_model_len), `abort` (client ngắt).

## 6. Định nghĩa số đo

| Số đo | Định nghĩa |
|---|---|
| TTFT | Từ lúc server nhận request tới lúc token đầu sẵn sàng gửi |
| TPOT | (thời điểm token cuối − token đầu) / (số token − 1) |
| ITL | Khoảng cách giữa hai token liên tiếp (lấy cả phân phối, không chỉ trung bình) |
| Queue time | Từ lúc nhận tới lúc được xếp vào batch lần đầu |
| Throughput | Token đầu ra / giây trên toàn hệ thống |
| Goodput | Throughput chỉ tính request đạt SLO (TTFT ≤ X và TPOT ≤ Y) |
| KV waste | 1 − slot đang chứa token / slot đã cấp |
| MBU | Byte đọc mỗi bước / thời gian bước / băng thông đỉnh đo được |

Cách đo chi tiết: [BENCHMARK.md](BENCHMARK.md).

## 7. Cấu hình

| Tham số | Mặc định | Ảnh hưởng |
|---|---|---|
| block_size | 16 | Nhỏ: ít lãng phí, bảng block dài hơn |
| num_blocks | tự tính theo VRAM còn trống | Số token tối đa đồng thời |
| max_batch | 32 | Trần số chuỗi mỗi bước |
| max_batched_tokens | 2048 | Ngân sách token prefill mỗi bước; chặn prefill dài làm khựng decode |
| max_model_len | 4096 | Prompt + output tối đa |
| max_queue | 256 | Vượt → 429 |
| preemption | recompute | Xem [ADR-0003](adr/0003-preemption-recompute.md) |

## 8. Ngoài phạm vi

Nhiều GPU / tensor parallel, FP8, LoRA, tool calling, vision, model khác Qwen2. Có thể thêm sau v1.0.
