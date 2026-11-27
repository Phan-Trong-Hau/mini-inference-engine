# BASELINE (khối 3, tuần 6) — 2026-11-27

Mốc trước mọi tối ưu. Máy: GTX 1650 4 GB GDDR6 (trần đo 188,5 GB/s, [notes/roofline.md](notes/roofline.md)), Qwen2.5-0.5B-Instruct fp16, engine PyTorch thuần (bản nháp đã sửa lỗi #1, #2), torch 2.15+cu132. Ollama không chạy (VRAM trước đo: 2 MiB).

## 1. Một chuỗi: KV cache so với không cache

`uv run python -m bench.kv_scaling --steps 256` → `results/kv_scaling.json` (prompt 32 token, 5 lần lặp, trung vị theo từng bước).

| Bước thứ (độ dài ngữ cảnh) | Không cache (ms/bước) | KV cache (ms/bước) |
|---|---|---|
| 1 (33) | 152,7 | 16,0 |
| 64 (96) | 296,7 | 17,8 |
| 128 (160) | 581,9 | 17,9 |
| 255 (287) | 954,9 | 19,0 |
| **Tổng 256 token** | **128,7 s** [128,7; 129,9] | **4,83 s** [4,67; 5,13] |

Không cache: mỗi bước tốn thời gian tỉ lệ độ dài (tổng O(n²)); KV cache: gần như hằng (tăng nhẹ vì attention đọc thêm KV). GPU 58 → 85 °C, 1785 MHz, không throttle.

**Phát hiện phụ (quan trọng cho khối 5, 6):** bước không cache chậm bất thường (953 ms cho 287 token prefill) vì **cuBLAS fp16 trên GTX 1650 cực chậm khi M ≥ 2**. Đo `F.linear` [M, 896] × [4864, 896]ᵀ:

| M | fp16 | fp32 |
|---|---|---|
| 1 | 0,070 ms (124 GB/s) | 0,101 ms |
| 8 | **2,344 ms** | 0,236 ms |
| 64 | 2,295 ms | 0,389 ms |
| 256 | 7,234 ms (308 GFLOP/s) | 1,325 ms (1 684 GFLOP/s) |

Profiler cho thấy cuBLAS chọn kernel `volta_fp16_s884gemm_*` (lệnh HMMA của Tensor Core). TU117 (GTX 1650) **không có Tensor Core thật**; HMMA chạy ở tốc độ rất thấp. Đổi `allow_fp16_reduced_precision_reduction` hay cuBLASLt không đỡ (2,07–2,34 ms). Hệ quả: batch fp16 qua cuBLAS **chậm hơn** chạy tuần tự. Đây là lý do GEMV/“GEMV dày” tự viết (khối 6) và GEMM tự viết (khối 8) có giá trị thật trên máy này.

## 2. Độ khớp GPU fp16

`uv run python -m tools.gpu_agreement --n 16 --tokens 32` → `results/gpu_agreement.json`: engine GPU fp16 so với HF fp32 CPU, greedy: **16/16 prompt khớp trọn** (một số dừng sớm ở EOS; khớp trung bình 23,9 token, tối thiểu 7 = dừng ở EOS cả hai bên). Lệch logits prefill lớn nhất 0,049.

## 3. Tải open-loop: tuần tự và batch tĩnh

Lệnh (cùng lịch Poisson seed 0, 1 req/s, 16 request, output 32–128 token theo seed, `ignore_eos`):
```
uv run python -m bench.loadgen --mode sequential --rate 1 --n 16 --seed 0 --repeats 5
uv run python -m bench.loadgen --mode static --static-batch 8 --rate 1 --n 16 --seed 0 --repeats 5
```
Kết quả: `results/loadgen-sequential-r1-n16-s0.json`, `results/loadgen-static-r1-n16-s0.json`; JSONL thô trong `results/raw/` (không commit). Trung vị [min, max] qua 5 lần. SLO goodput: TTFT ≤ 1 s, TPOT ≤ 100 ms.

| Số đo | Tuần tự | Batch tĩnh (≤8, padding output) |
|---|---|---|
| Throughput (tok/s) | **45,2** [44,3; 46,7] | **19,7** [19,7; 19,7] |
| Goodput (tok/s) | 3,4 [3,3; 7,7] | 1,5 |
| Request đạt SLO | 12,5% | 12,5% |
| TTFT p50 / p99 (s) | 3,52 / 5,89 | 5,91 / 29,6 |
| TPOT p50 / p99 (ms) | 19 / 20 | 209 / 216 |
| ITL p99 (ms) | 28 | 221 |
| Queue p50 / p99 (s) | 3,25 / 5,60 | 4,23 / 29,0 |
| E2E p50 / p99 (s) | 5,13 / 8,27 | 33,2 / 45,7 |
| GPU trước → sau | 80 → 86 °C, sau 1680 MHz | 85 → 84 °C, 1785 MHz |

Commit khi đo: `ec15b6a-dirty` (code khối 3 chưa commit; code đo trùng commit khối 3).

## 4. So với trần roofline

- Trần decode batch 1 (khối 2): 5,27 ms/token (đọc 994 MB ở 188,5 GB/s). Đo: TPOT 19 ms → **MBU ≈ 28%**. Phần còn lại là chi phí host: 24 layer × ~15 lần gọi kernel + dựng `AttnMeta` bằng Python + `sample()` đồng bộ CPU mỗi bước. Khối 9 (CUDA Graphs) và khối 15 (bỏ sync) nhắm vào đây.
- Batch tĩnh tệ hơn tuần tự (19,7 < 45,2 tok/s) vì (a) cuBLAS fp16 M ≥ 2 chậm (mục 1), (b) chuỗi ngắn bị giữ tới khi chuỗi dài nhất xong (padding), (c) request mới phải chờ cả batch → TTFT p99 29,6 s.

## 5. Hiệu chỉnh mục tiêu (ghi vào PLAN.md)

- Mục tiêu “continuous batching ≥3× tuần tự” (khối 5) **không đạt được nếu decode batch vẫn đi qua cuBLAS fp16**. Khối 5 sẽ đo cả đường fp16 cuBLAS và đường thay thế (linear fp32 cho batch > 1, hoặc GEMV dày tự viết của khối 6), ghi trung thực.
- p99 TPOT ≤ 100 ms (0.5B) đạt ở batch 1 (20 ms); ở batch fp16 qua cuBLAS thì không (216 ms).

---

# Đo lại ở cổng Q1 (v0.1, tuần 13) — 2026-11-27

Thay đổi so với mốc trên: RMSNorm CUDA (khối 4), paged KV + scheduler đã sửa (khối 5), GEMV tự viết cho linear M ≤ 64 (khối 6, ADR-0002). Cùng máy, Ollama không chạy.

## Offline (`bench.throughput`, 16 prompt × 128 token, 5 lần)

| Cấu hình | Tuần tự tok/s | TPOT | Continuous (16) tok/s | TPOT | Tăng tốc |
|---|---|---|---|---|---|
| Khối 5: RMSNorm CUDA, linear cuBLAS | 69,1 | 13,4 ms | 70,3 | 218 ms | 1,02× |
| **v0.1: + GEMV tự viết** | **86,1** [85,6; 86,2] | **11,4 ms** | **297,6** [297,5; 297,9] | **43,7 ms** | **3,46×** |

`results/throughput.json`, `results/throughput_gemv.json`. GPU 52 → 67 °C, 1785 MHz, không throttle.

## Open-loop (`bench.loadgen --tag=-gate`, seed 0, 5 lần)

| | 1 req/s tuần tự | 1 req/s continuous | 4 req/s tuần tự | 4 req/s continuous |
|---|---|---|---|---|
| Throughput (tok/s) | 53,2 | 57,8 | 69,9 | **153,7** |
| Goodput (TTFT ≤1 s, TPOT ≤100 ms) | 15,8 tok/s (31%) | **57,8 (100%)** | 1,9 (3%) | 45,2 (25%) |
| TTFT p50 / p99 | 1,62 / 2,41 s | **0,29 / 0,60 s** | 11,0 / 25,9 s | 0,92 / 1,94 s |
| TPOT p50 / p99 | 12 / 12 ms | 15 / 24 ms | 12 / 12 ms | 93 / 190 ms |
| ITL p99 | 19 ms | 26 ms | 17 ms | **1 031 ms** |
| E2E p50 / p99 | 2,59 / 3,83 s | 1,54 / 2,08 s | 12,3 / 26,9 s | 8,3 / 12,1 s |

(1 req/s: tải nhẹ, throughput bị giới hạn bởi tốc độ đến, không phải engine.) ITL p99 1 s ở 4 req/s: bước có prefill nhiều prompt (M > 64) đi qua cuBLAS fp16 → ~0,9 s (docs/notes/giai-thich-tung-ms.md mục 4).

## So với mốc đầu (khối 3)

| | Khối 3 | v0.1 | |
|---|---|---|---|
| TPOT batch 1 | 19 ms | 11,4 ms (offline) / 14,6 ms (ngữ cảnh ~100) | trần 5,27 ms; MBU 28% → 36–46% |
| Throughput 1 req/s | 45,2 (tuần tự) | 57,8 (continuous) | |
| TTFT p99 1 req/s | 5,89 s | 0,60 s | |
| Độ khớp GPU fp16 vs HF fp32 | 16/16 | 15/16 trọn 32 token (1 lệch từ token 12) | `results/gpu_agreement_custom.json` |
