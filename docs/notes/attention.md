# Attention tự viết (khối 10)

Code: `csrc/kernels/attn_prefill.cu`, `csrc/kernels/attn_decode.cu`. Test: `uv run pytest tests/test_attention.py` (104 test). Bench: `uv run python -m bench.bench_attn` → `results/attn.json` (H = 14, KVH = 2, D = 64 như Qwen 0.5B; GPU 44 → 52 °C, 1 785 MHz, không throttle).

## 1. Prefill (một chuỗi n token, causal)

FLOP cần thiết (causal) = 4·H·D·n(n+1)/2. Tính fp32 không Tensor Core → trần 3 156 GFLOP/s.

| n | ours (µs) | GFLOP/s | SDPA causal, K/V liền (µs) | SDPA kiểu engine Q1: gom + mask (µs) | Bộ nhớ thêm: ours / engine Q1 |
|---|---|---|---|---|---|
| 128 | **55** | 538 | 109 | 128 | 0,2 / 0,3 MiB |
| 256 | **167** | 705 | 373 | 452 | 0,4 / 0,8 |
| 512 | **566** | 832 | 1 096 | 1 690 | 0,9 / 1,9 |
| 1 024 | **2 056** | 915 | 3 811 | 6 651 | 1,8 / 5,2 |
| 2 048 | **7 804** | 964 | 14 162 | 26 403 | 3,5 / 17,0 |
| 4 096 | **30 605** | 983 (31% trần) | 53 948 | 105 473 | **7,8 / 57,8** |

Bộ nhớ thêm của ours = đúng tensor đầu ra [n, H, D] fp16 (7,3 MiB ở n = 4 096): không có ma trận n×n. Bản engine Q1 cấp mask bool n×n (16 MiB ở 4 096) + K/V gom. Nhanh hơn SDPA (kernel mem-efficient cutlass của PyTorch trên sm_75) 1,8–2×.

## 2. Decode paged (B chuỗi × 1 query)

Byte tối thiểu = K + V của mọi chuỗi + q + o. Xoay vòng 8 pool (như 8 layer) để K/V không nằm sẵn trong L2.

| B | ctx | ours tự chọn split (µs) | GB/s | % trần 188,5 | không split | SDPA kiểu engine Q1 |
|---|---|---|---|---|---|---|
| 1 | 256 | 14,1 | 9,6 | 5,1% | 14,1 | 132 |
| 1 | 4 096 | 30,7 | 68,4 | 36,3% | 191 (5,8%) | 1 898 |
| 8 | 1 024 | 56,7 | 74,5 | 39,5% | 66,0 | 3 398 |
| 8 | 4 096 | 183,6 | 91,6 | 48,6% | 247 | 13 628 |
| 32 | 1 024 | 182,3 | 92,6 | 49,1% | 186 | 13 566 |
| 32 | 4 096 | **637** | **105,5** | **56,0%** | 713 | 54 122 (85× chậm hơn) |

**N4 (≥ 60% băng thông đỉnh): CHƯA ĐẠT — 56,0% ở shape lớn nhất.** Ngữ cảnh ngắn (≤ 256) bị chặn bởi độ trễ (dữ liệu chỉ 130 KB–4 MB).

## 3. Các bước tối ưu decode (B = 32, ctx = 4 096)

| Bước | µs | % trần | Bằng chứng |
|---|---|---|---|
| Bản đầu: V nạp trong vòng không unroll, tra block table mỗi token, mục tiêu lưới 56 block | 857 | 41,6% | ncu: DRAM 42%, SM 42% — không cái nào bão hoà |
| + nạp V của 32 token trước khi tính điểm, hàng lấy bằng shuffle | 814 | 43,8% | |
| + mục tiêu lưới 224 block (4 đợt): B·KVH = 64 block = 1,14 đợt → đuôi gần trống | 731 | 48,8% | |
| + đọc p 4 token/lệnh (LDS.128) thay vì 224 LDS vô hướng/tile | **637** | **56,0%** | ncu trước đó: stall `short_scoreboard` 81 K (đứng đầu), LSU 53% |
| **Âm:** `__launch_bounds__(128, 5)` để 5 block/SM | 734 | 48,6% | ép ≤ 96 thanh ghi → spill (STACK 48 byte) |

Còn lại: điểm Q·K mỗi lane đọc q từ shared (112 LDS.128 cho 448 FFMA mỗi token). Bước tiếp theo đề xuất: mỗi lane 2 token (dùng mỗi lần đọc q cho 2 khoá), hoặc chia D giữa 8 lane/token để q nằm trong thanh ghi.

## 4. Split-K (flash-decoding)

- Đúng: test ép S ∈ {1, 3, 8} và tự chọn, kể cả S > số token (đoạn rỗng: m = −∞ được bỏ qua khi gộp).
- Có ích khi lưới nhỏ: B = 1, ctx 4 096: 191 → 30,7 µs (6,2×).
- Bẫy “ngữ cảnh ngắn mà vẫn split”: tự chọn S = 1 khi ctx ≤ 256 (B = 1 ctx 256: 14,1 µs cả hai).
- S chọn từ `max_ctx` phía host, không đọc `ctx_lens` từ GPU (không đồng bộ, và lưới cố định để CUDA Graph ghi được).
