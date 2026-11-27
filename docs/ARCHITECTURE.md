# Kiến trúc

## 1. Tổng thể

```
 client / AIP-01 Gateway
        │ HTTP (OpenAI API, SSE)
        ▼
 ┌──────────────── server (asyncio, FastAPI) ────────────────┐
 │ kiểm tham số → tokenize → hàng đợi vào (giới hạn → 429)  │
 │ mỗi request có asyncio.Queue nhận token, ngắt → abort     │
 └───────────────▲───────────────────────────┬───────────────┘
                 │ token, finish             │ add_request / abort (thread-safe)
 ┌───────────────┴──── engine loop (1 luồng riêng) ──────────┴──┐
 │ Scheduler: waiting ─▶ running, preempt, ngân sách token      │
 │ Block manager: pool block, block table, (prefix cache Q3)     │
 │ Model runner: dựng batch phẳng + AttnMeta → forward → sample  │
 └───────────────┬───────────────────────────────────────────────┘
                 ▼
 GPU: trọng số fp16/INT8/INT4 · KV pool [slots, kv_heads, head_dim] mỗi layer · kernel CUDA C++ tự viết
```

Engine chạy **một luồng duy nhất** gọi GPU. Server asyncio không bao giờ chạm GPU, nên vòng lặp sự kiện không bị chặn bởi forward dài.

## 2. Vòng đời một request

| Bước | Ở đâu | Ghi chú |
|---|---|---|
| 1. Nhận, kiểm tham số | server | Sai → 400 ngay |
| 2. Tokenize | server (thread pool) | Không làm trong engine loop |
| 3. Vào hàng `waiting` | scheduler | Đầy → 429 |
| 4. Được nhận | scheduler | Đủ block cho prompt + 1, còn chỗ batch, còn ngân sách token |
| 5. Prefill | model runner | Cả prompt một lần (Q3: chia khúc) → token đầu (TTFT) |
| 6. Decode | model runner | Mỗi bước 1 token, chung batch với chuỗi khác |
| 7. Hết block | scheduler | Preempt chuỗi đến sau cùng, đưa về đầu hàng |
| 8. Dừng | engine | EOS / stop / length / abort → trả block |
| 9. Gửi | server | Giải mã tăng dần, SSE |

## 3. Bố trí bộ nhớ KV

- Mỗi layer có một pool `K` và `V` kích thước `[num_blocks × block_size, kv_heads, head_dim]`.
- Một **slot** = một vị trí token. Token thứ `p` của chuỗi nằm ở slot `table[p // B] * B + p % B`.
- **Batch phẳng:** token mới của mọi chuỗi nối liền thành `[T]`. Prefill góp nhiều token, decode góp 1. `AttnMeta` chứa `slot_mapping` (chỗ ghi), `kv_slots` (chỗ đọc), mask causal và chỉ số token cuối. Meta dựng một lần mỗi bước, dùng cho mọi layer.
- Bản tham chiếu (Q1) gom K/V thành tensor đệm rồi gọi SDPA. Từ khối 11, kernel CUDA tự viết (`attn_prefill`, `attn_decode`) đọc thẳng theo block table (`AttnMeta.build_paged`), không gom; decode thuần chạy qua CUDA Graph (`engine/graphs.py`).

## 4. Scheduler

- Ưu tiên chuỗi đang chạy (decode) trước, rồi mới nhận chuỗi mới (prefill).
- Thiếu block cho decode → preempt chuỗi **đến sau cùng** (LIFO), để chuỗi cũ không bị đói.
- Prefill mỗi bước giới hạn bởi `max_batched_tokens`. Prompt dài hơn ngân sách vẫn được nhận khi đứng một mình (Q3 chuyển sang chunked prefill).

## 5. Module

| Thư mục | Nội dung | Quý |
|---|---|---|
| engine/model.py | Qwen2 thuần PyTorch, AttnMeta | Q1 |
| engine/kv_cache.py | Block allocator, KV pool | Q1 |
| engine/engine.py | Scheduler + vòng bước | Q1 |
| engine/sampling.py, tokenizer.py | Sampling, ChatML, giải mã tăng dần | Q1 |
| server/ | FastAPI, SSE, metrics | Q1 |
| csrc/kernels/ | CUDA C++: reduction, softmax, RMSNorm, GEMV, GEMM, attention, dequant-GEMV, sampling | Q1–Q3 |
| csrc/bench/ | Microbenchmark bộ nhớ, FLOPS, độ trễ | Q1 |
| engine/ops.py | Gắn kernel vào Python (PyTorch extension) | Q1– |
| kernels_triton/ | Bản Triton để so sánh | Q2 |
| dist/ | All-reduce, tensor parallel mô phỏng | Q4 |
| quant/ | INT8, INT4 | Q3 |
| bench/ | throughput, loadgen open-loop, roofline, so sánh | Q1–Q4 |
| tests/ | khớp HF, batching, sampling, server | mọi quý |

## 6. Nguyên tắc tối ưu

1. Có test khớp token trước khi tối ưu.
2. Profile trước, đoán sau.
3. Mỗi tối ưu một commit, một dòng trong PERF.md (trước / sau / vì sao).
4. Tối ưu không có lợi đo được thì gỡ.
