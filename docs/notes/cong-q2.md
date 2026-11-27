# Cổng Q2 (tuần 26): đo lại toàn bộ, % trần roofline của mọi kernel

Ngày 2026-11-27, commit 9188da2 (+ tool bảng). GTX 1650, GPU 65 → 73 °C trong lượt engine, cuối lượt xung 1 515 MHz (giới hạn công suất 49 W). Kernel đo lại bằng `bench.bench_kernels`, `bench.bench_gemv`; GEMM/attention/Triton đo cùng ngày (`results/gemm.json`, `attn.json`, `triton.json`).

## 1. % trần của từng kernel (`uv run python -m tools.roofline_table`)

| Kernel | Shape | Thời gian | Đạt | % trần | Giới hạn bởi |
|---|---|---|---|---|---|
| reduce_v4 | [67108864] | 1430.9 µs | 187.6 GB/s | 99.5% DRAM | băng thông |
| rmsnorm_cuda | [1, 896] | 4.8 µs | 1.1 GB/s | 0.6% DRAM | độ trễ/launch |
| rmsnorm_cuda | [32, 896] | 5.2 µs | 22.3 GB/s | 11.9% DRAM | độ trễ/launch |
| rmsnorm_cuda | [4096, 896] | 87.1 µs | 168.6 GB/s | 89.5% DRAM | băng thông |
| rmsnorm_cuda | [16384, 4096] | 1544.8 µs | 173.8 GB/s | 92.2% DRAM | băng thông |
| softmax_cuda_3pass | [1, 151936] | 25.7 µs | 23.6 GB/s | 12.5% DRAM | độ trễ/launch |
| softmax_cuda_3pass | [8, 151936] | 59.1 µs | 82.3 GB/s | 43.7% DRAM | băng thông |
| softmax_cuda_3pass | [4096, 4096] | 407.3 µs | 164.8 GB/s | 87.4% DRAM | băng thông |
| softmax_cuda_3pass | [7168, 512] | 86.8 µs | 169.2 GB/s | 89.8% DRAM | băng thông |
| gemv_v3 q/o_proj | M=1 | 11.3 µs | 142.9 GB/s | 75.8% DRAM | băng thông |
| gemv_v3 q/o_proj | M=8 | 21.8 µs | 74.9 GB/s | 39.7% DRAM | lệnh (issue) |
| gemv_v3 k/v_proj | M=1 | 4.4 µs | 52.6 GB/s | 27.9% DRAM | băng thông |
| gemv_v3 k/v_proj | M=8 | 5.5 µs | 44.5 GB/s | 23.6% DRAM | lệnh (issue) |
| gemv_v3 gate/up | M=1 | 49.5 µs | 176.5 GB/s | 93.6% DRAM | băng thông |
| gemv_v3 gate/up | M=8 | 88.1 µs | 100.0 GB/s | 53.0% DRAM | lệnh (issue) |
| gemv_v3 down | M=1 | 49.6 µs | 176.1 GB/s | 93.4% DRAM | băng thông |
| gemv_v3 down | M=8 | 86.9 µs | 101.3 GB/s | 53.7% DRAM | lệnh (issue) |
| gemv_v3 lm_head | M=1 | 1461.5 µs | 186.5 GB/s | 98.9% DRAM | băng thông |
| gemv_v3 lm_head | M=8 | 2742.2 µs | 100.2 GB/s | 53.1% DRAM | lệnh (issue) |
| gemm_v3 q/o_proj | M=128 | 161 µs | 1278 GFLOP/s | 40.5% FFMA | tính / lưới |
| gemm_v5 q/o_proj | M=128 | 128 µs | 1607 GFLOP/s | 50.9% FFMA | tính / lưới |
| gemm_v3 q/o_proj | M=2048 | 1406 µs | 2340 GFLOP/s | 74.1% FFMA | tính / lưới |
| gemm_v5 q/o_proj | M=2048 | 1020 µs | 3224 GFLOP/s | 102.2% FFMA | tính / lưới |
| gemm_v3 gate/up | M=128 | 546 µs | 2042 GFLOP/s | 64.7% FFMA | tính / lưới |
| gemm_v5 gate/up | M=128 | 399 µs | 2798 GFLOP/s | 88.7% FFMA | tính / lưới |
| gemm_v3 gate/up | M=2048 | 7738 µs | 2307 GFLOP/s | 73.1% FFMA | tính / lưới |
| gemm_v5 gate/up | M=2048 | 5685 µs | 3140 GFLOP/s | 99.5% FFMA | tính / lưới |
| attn_prefill | n=512 | 565 µs | 832 GFLOP/s | 26.4% FFMA | shared memory |
| attn_prefill | n=4096 | 30605 µs | 983 GFLOP/s | 31.1% FFMA | shared memory |
| attn_decode | B=1 ctx=256 | 14.1 µs | 9.6 GB/s | 5.1% DRAM | độ trễ |
| attn_decode | B=1 ctx=4096 | 30.7 µs | 68.4 GB/s | 36.3% DRAM | shared/lệnh |
| attn_decode | B=32 ctx=4096 | 637.0 µs | 105.5 GB/s | 56.0% DRAM | shared/lệnh |

Đọc bảng: kernel băng thông ở shape lớn 87–99,5%; GEMV M = 1 ở lớp lớn 93–99%; GEMM HFMA2 89–102% trần FFMA ở M ≥ 128 (lớp rộng). Chỗ yếu: (1) shape decode nhỏ — chặn bởi độ trễ/launch, lời giải là gộp kernel (khối 11) và graph, không phải tối ưu kernel; (2) GEMV M = 8 53% (issue-bound); (3) attention prefill 31% FFMA và decode attention 56% DRAM (N4 chưa đạt).

## 2. Engine (Qwen2.5-0.5B fp16)

| Đo | Cổng Q1 (v0.1) | **Cổng Q2 (v0.2)** | Lệnh |
|---|---|---|---|
| Tuần tự 16 × 128 token | 86,1 tok/s, TPOT 11,4 ms | **154,4 tok/s, 6,27 ms** (MBU 83%) | `uv run python -m bench.throughput --n 16 --max-tokens 128 --out results/throughput_q2gate.json` |
| Continuous batching 16 chuỗi | 297,6 tok/s (3,46×) | **690,0 tok/s (4,47×)** | như trên |
| Open-loop 4 req/s, tuần tự | 69,9 tok/s, TTFT p99 25,9 s | 148,6 tok/s, TTFT p99 7,3 s | `bench.loadgen --mode sequential --rate 4 --n 32 --seed 0 --tag=-q2gate` |
| Open-loop 4 req/s, CB | 153,7 tok/s; TTFT p99 1,94 s; ITL p99 1,03 s | **261,4 tok/s (= tải đưa vào); TTFT p99 0,119 s; TPOT p99 12,5 ms; ITL p99 50 ms** | `--mode continuous --rate 4 --n 32` |
| Open-loop 8 req/s, CB | — | 445,9 tok/s; TTFT p99 0,48 s; TPOT p99 56,2 ms | `--rate 8 --n 64` |
| HTTP (server + SSE) 4 req/s, 64 req | 127,7 tok/s; TTFT p99 17,6 s; TPOT p50 218 ms (khối 7) | **290,6 tok/s; TTFT p99 0,094 s; TPOT p99 13,7 ms**; 0 lỗi 429 | `bench.http_load --rate 4 --n 64 --seed 0 --tag=-q2gate` |
| HTTP 8 req/s, 96 req | 136,8 tok/s; TTFT p99 38,1 s | **470,5 tok/s; TTFT p99 1,39 s; TPOT p99 57,1 ms** | `--rate 8 --n 96 --seed 1` |
| Prefill 2 048 token | ~5 s (cuBLAS fp16) | **658 ms** | `bench.step_time` |
| Độ khớp HF fp32, 16 × 32 token | 15/16 | **16/16** (toàn engine) | `tools.gpu_agreement --custom-kernels --engine` |

N1 (≥ 3×) đạt 4,47×; N2 (TPOT p99 ≤ 100 ms ở tải danh nghĩa) đạt — 12,5 ms ở 4 req/s, 56 ms ở 8 req/s.

## 3. “Kernel này nhanh hơn bao nhiêu trong hệ thống, và vì sao” — đáp án tham khảo cho tự phỏng vấn

| Kernel | Trong microbenchmark | Trong hệ thống | Vì sao khác |
|---|---|---|---|
| GEMM v5 (khối 8) | 9× cuBLAS fp16 | Prefill 2 048: 7,6×; TTFT p99 4 req/s 16× | Prefill gồm cả attention, norm; TTFT còn chứa hàng đợi — giảm mạnh vì bước prefill không còn chặn decode |
| Paged decode attention (khối 10) | 85× SDPA kiểu engine (B=32 ctx 4096) | Bước B=32 ctx 200: 120 → 45,6 ms (2,6×) | Ngữ cảnh ngắn: attention chỉ là một phần; phần còn lại là GEMV đọc W 4 lần |
| Fusion (khối 11) | — | 788 → 237 kernel; B=1 7,54 → 6,33 ms | Mỗi kernel nhỏ ~4 µs + một vòng DRAM |
| CUDA Graph (khối 9) | — | −18% (khi còn ~1 000 kernel) → −4% (khi còn 237) | Lợi ích tỉ lệ với số launch còn lại |
| Triton (khối 12) | ngang CUDA ở shape lớn | Không dùng | Shape engine nhỏ: launch Python 20 µs |
