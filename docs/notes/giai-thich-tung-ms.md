# Giải thích từng ms của một request (cổng Q1, v0.1)

Tái tạo: `uv run python -m tools.profile_step` → `results/step_breakdown.json` (torch.profiler/CUPTI; GPU 58 → 57 °C, 1785 MHz). Prompt chat 37 token, Qwen2.5-0.5B fp16, RMSNorm + GEMV tự viết bật.

## 1. Một request đứng một mình: 37 token prompt, 128 token output

| Giai đoạn | Thời gian | Lấy từ đâu |
|---|---|---|
| Tokenize + vào hàng đợi | < 1 ms | `encode_chat` (CPU) |
| Prefill (37 token, 1 bước) | ~36–42 ms | profiler: kernel 36,6 ms + host 5,8 ms |
| → **TTFT** (không tải) | **~40 ms** | |
| Decode 127 bước × 14,6 ms | ~1,86 s | đo tường không profiler: trung vị 14,6 ms [14,1; 15,5] |
| → **TPOT** | **14,6 ms** (bench.throughput tuần tự: 11,4 ms ở ngữ cảnh ngắn hơn) | |

## 2. Một bước decode batch 1 (14,6 ms) đi đâu

| Thành phần | ms | % bước | Ghi chú |
|---|---|---|---|
| GEMV (169 lần: 24 × 7 + lm_head) | **5,69** | 39% | khớp dự đoán khối 6 (5,75 ms); = 93% trần đọc trọng số 5,27 ms |
| Attention (SDPA, 24 lần, gom K/V) | 1,46 | 10% | 61 µs/layer cho ngữ cảnh ~100: chặn bởi độ trễ |
| Elementwise (RoPE, SiLU, nhân, cộng residual, ép kiểu) | 0,82 | 6% | ~500 kernel nhỏ |
| Gom/ghi KV (index, scatter) | 0,51 | 3% | gom K/V thành tensor đệm (khối 11 bỏ) |
| RMSNorm (49 lần) | 0,09 | 0,6% | kernel khối 4 |
| Sampling (argmax) | 0,04 | 0,3% | |
| Khác | 0,20 | 1% | |
| **Tổng kernel GPU** | **8,81** | **60%** | 1 174 kernel |
| **Host (Python, dựng AttnMeta, launch, sync)** | **~5,8** | **40%** | 14,6 − 8,8 |

**Cách trần bao xa:** trần roofline 5,27 ms/bước (đọc 994 MB ở 188,5 GB/s). Bước thật 14,6 ms → **MBU 36%** (BASELINE: 28%). Riêng GEMV đã ở 93% trần; khoảng cách còn lại là (a) **host 5,8 ms** — 1 174 lần launch × ~5 µs; lời giải: CUDA Graphs (khối 9), (b) **attention + gom KV 2 ms** — lời giải: paged decode attention đọc thẳng block table (khối 10–11), (c) elementwise 0,8 ms — fusion RoPE + ghi KV (khối 11).

## 3. Batch 8 decode (23,8 ms cho 8 token → 2,98 ms/token)

| Thành phần | ms |
|---|---|
| Attention (SDPA) | **9,96** (42%) |
| GEMV M=8 | 8,55 |
| Elementwise | 0,97 |
| Gom/ghi KV | 0,74 |
| Host | ~3,2 (bước không profiler 23,8 − kernel 20,6) |

Ở batch 8, nút thắt chuyển sang **attention**: SDPA với mask bool trên K/V đã gom và đệm, 8 chuỗi × 24 layer. Đây là mục tiêu chính của khối 10–11.

## 4. Prefill batch 8 (296 token) — điểm nghẽn ẩn

957 ms, trong đó **cuBLAS GEMM 920 ms**: M = 296 > ngưỡng 64 nên linear đi qua cuBLAS fp16 → HMMA chậm (ADR-0002). Đó là nguồn ITL p99 ~1 s ở tải 4 req/s (bước có prefill làm khựng mọi chuỗi đang decode). Lời giải: GEMM tự viết (khối 8–9) và chunked prefill (khối 16). Ghi nhận, chưa sửa ở Q1.

## 5. Câu hỏi tự phỏng vấn (cho người làm — trả lời to, bấm giờ 2 phút mỗi câu)

1. Từ lúc request tới tới token đầu tiên, 40 ms đi đâu? Vì sao prefill 37 token tốn gấp ~3 lần một bước decode dù chỉ một lần forward?
   *Gợi ý: GEMV chia nhóm 8 → đọc trọng số 5 lần.*
2. Vì sao TPOT 14,6 ms mà trần là 5,27 ms? Kể 3 phần chênh lệch theo thứ tự lớn → nhỏ, mỗi phần nêu khối sẽ sửa.
3. Nếu băng thông DRAM tăng gấp đôi, TPOT batch 1 giảm bao nhiêu? (Gợi ý: chỉ phần GEMV ~5,7 ms giảm một nửa; host không đổi → ~11,7 ms.)
4. Vì sao batch 8 chỉ tốn 1,6× thời gian batch 1 cho 8× số token? Phần nào tăng tuyến tính theo batch?
5. MBU là gì, tính MBU của engine hiện tại. Vì sao MBU của riêng GEMV là 93% mà của cả bước chỉ 36%?
6. Continuous batching được 3,46× tuần tự offline nhưng chỉ 2,2× dưới tải 4 req/s. Vì sao? (Gợi ý: prefill > 64 token qua cuBLAS làm khựng.)
7. Nếu phải giảm TTFT p99 ở 4 req/s từ 1,9 s xuống 0,5 s, bạn làm gì trước?
8. Vì sao cuBLAS — thư viện của chính NVIDIA — lại thua kernel tự viết trên máy này?
