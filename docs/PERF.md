# PERF: mọi tối ưu, có trước/sau và lệnh tái tạo

Trần đo được (khối 2): DRAM 188,5 GB/s, fp32 3 156 GFLOP/s, fp16x2 6 390 GFLOP/s. Cách đo: [BENCHMARK.md](BENCHMARK.md). Kết quả âm cũng ghi.

## Kernel (microbenchmark)

| Ngày | Commit | Thay đổi | Trước | Sau | Vì sao | Lệnh |
|---|---|---|---|---|---|---|
| 2026-11-27 | 26e7a6e+khối 4 | Reduction v2 (cây shared) → v3 (shuffle, nhiều phần tử/luồng) | 43,4 GB/s (23%) | 134,3 GB/s (71%) | ít lệnh 11×, không `__syncthreads` mỗi phần tử | `build/bench/reduce` |
| 2026-11-27 | 26e7a6e+khối 4 | Reduction v3 → v4 (`float4`) | 134,3 GB/s | **188,0 GB/s (99,7%)** | 16 B/lệnh nạp → đủ byte đang bay | `build/bench/reduce` |
| 2026-11-27 | 26e7a6e+khối 4 | RMSNorm: PyTorch nhiều kernel → kernel CUDA một lượt, fp16 vào, tích luỹ fp32 | [4096,896]: 837 µs (9,3%) | 87 µs (**89,5%**) | 1 kernel thay ~6; đọc x hai lần nhưng lần hai trúng cache | `uv run python -m bench.bench_kernels` |
| 2026-11-27 | 26e7a6e+khối 4 | Softmax 3 lượt (CUDA) so với torch.softmax | [4096,4096]: 957 µs (37%) | 426 µs (**83,6%**) | một block một hàng, vector 16 B | như trên |
| 2026-11-27 | 26e7a6e+khối 4 | **Âm:** softmax online (1 lượt max+tổng) so với 3 lượt | 3 lượt [4096,4096]: 426 µs | online 584 µs (61%) | hàng 8 KB nằm trong L1/L2 nên đọc lại gần như miễn phí; online tốn 2 `expf` + nhánh mỗi phần tử → thành compute-bound. Giữ cả hai; mặc định 3 lượt cho hàng ngắn | như trên |

| 2026-11-27 | 4fee8d6+khối 6 | GEMV fp16 v0 (một luồng/hàng) → v3 (warp/hàng, vector 16 B, split-K) | gate/up M=1: 402 µs (12%) | **49,4 µs (93,7%)**; cuBLAS 64,1 µs | coalesce + đủ warp; xem docs/notes/gemv.md | `uv run python -m bench.bench_gemv` |
| 2026-11-27 | 4fee8d6+khối 6 | GEMV dày M=8 so với cuBLAS fp16 | cuBLAS gate M=8: 1 792 µs | **89,5 µs (20×)**, nhưng chỉ 52% trần | cuBLAS rơi HMMA; GEMV của ta bị chặn bởi lệnh (8 lần nạp x/đoạn W) | như trên |
| 2026-11-27 | 4fee8d6+khối 6 | **Âm:** split-K cho k/v 128×896 | S=1: 4,77 µs | S=4: 4,43 µs (28%) | 229 KB: chặn bởi độ trễ, không phải số warp; lời giải là gộp qkv (khối 11) | như trên |
| 2026-11-27 | cbb1edb+khối 8 | GEMM v1 (tile shared) → v2 (register 4×4) | gate/up M=512: 330 GFLOP/s (10%) | 1 412 (45%) | 16 FFMA mỗi 2 LDS thay vì 1; v1 chặn bởi LSU 89% | `uv run python -m bench.bench_gemm` |
| 2026-11-27 | cbb1edb+khối 8 | v2 → v3 (8×8, nạp 16 B, ghi shared chuyển vị) | 1 412 | **2 271 (72%)**; cuBLAS fp32 1 506, fp16 311 | 0 xung đột ghi (v2: 2,31 M), FMA bận 81% | như trên |
| 2026-11-27 | cbb1edb+khối 8 | **Âm:** v3 → v4 double buffering | 2 271 | 2 268 | đủ warp che độ trễ nạp; FMA đã là nút thắt | như trên |
| 2026-11-27 | cbb1edb+khối 8 | v4 → v5 HFMA2 (tích fp16 từng đoạn 8, cộng fp32) | 2 268 | **3 079 (98% trần FFMA)** | 2 phép/lệnh; sai số trung bình 2,7× (3,9e-4) | như trên |
Kết quả đầy đủ: `results/reduce.json`, `results/gemm.json`, `results/kernels_block4.json`, `results/gemv.json`. GPU khi đo kernel: 71 → 82 °C; cuối lượt xung 1365 MHz, throttle 0x4 (giới hạn công suất phần mềm, 48 W) — các dòng cuối (softmax lớn) có thể thấp hơn vài %.

## Engine

| Ngày | Commit | Thay đổi | Trước | Sau | Vì sao | Lệnh |
|---|---|---|---|---|---|---|
| 2026-11-27 | d5544f5+khối 5 | RMSNorm CUDA (khối 4) vào forward | tuần tự 53,4 tok/s, TPOT 17,7 ms | **65,6 tok/s, 14,2 ms (−20%)** | ~340 → 49 lần launch mỗi bước; decode batch 1 bị chặn bởi host | `uv run python -m bench.throughput --modes sequential --n 8 --max-tokens 128 [--no-custom-kernels]` |
| 2026-11-27 | d5544f5+khối 5 | **Âm:** continuous batching (16 chuỗi) so với tuần tự | 69,1 tok/s | 70,3 tok/s (**1,02×**, mục tiêu ≥3× chưa đạt) | cuBLAS fp16 M ≥ 2 → HMMA trên GPU không Tensor Core, ~2 ms/ma trận; bước batch 16 = 218 ms thay vì ~6 ms theo roofline | `uv run python -m bench.throughput --n 16 --max-tokens 128` |
| 2026-11-27 | d5544f5+khối 5 | Continuous batching dưới tải open-loop 1 req/s | TTFT p99 5,89 s, TPOT p99 20 ms, 45,2 tok/s | TTFT p99 **0,76 s**, TPOT p99 231 ms, 32,0 tok/s | không chờ hàng đợi (lợi), mỗi bước batch chậm (hại, như trên) | `uv run python -m bench.loadgen --mode continuous --rate 1 --n 16 --seed 0` |
| 2026-11-27 | 3287458+cổng | GEMV tự viết vào mọi linear M ≤ 64 (ADR-0002) | tuần tự 69,1 tok/s (13,4 ms); CB 70,3 tok/s | tuần tự **86,1** (11,4 ms); CB **297,6 tok/s** → **3,46×** tuần tự | cuBLAS fp16 M ≥ 2 = HMMA chậm; GEMV dày đọc W một lần cho 8 chuỗi | `uv run python -m bench.throughput --n 16 --max-tokens 128 [--no-gemv]` |
| 2026-11-27 | 3287458+cổng | Như trên, open-loop 4 req/s | tuần tự: 69,9 tok/s, TTFT p99 25,9 s | CB: **153,7 tok/s**, TTFT p99 1,94 s; ITL p99 1,03 s (âm: prefill M>64 qua cuBLAS) | | `uv run python -m bench.loadgen --mode {sequential,continuous} --rate 4 --n 32 --seed 0 --tag=-gate` |
| 2026-11-27 | 641e4a4+khối 7 | Đo qua HTTP (server + SSE, open-loop) — mốc mới, không phải tối ưu | (in-process 4 req/s n=32: 153,7 tok/s) | 4 req/s n=64: **127,7 tok/s**, TTFT p99 17,6 s, TPOT p50 218 ms, ITL p99 1,02 s | quá tải (≈320 tok/s đưa vào > ~130 khả năng); bước prefill M > 64 qua cuBLAS fp16 p99 1,5 s làm khựng decode (dashboard khối 7) | `uv run python -m bench.http_load --rate 4 --n 64 --seed 0 --tag=-block7` |
