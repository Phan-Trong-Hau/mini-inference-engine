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
| 2026-11-27 | bb3c320+khối 10 | Prefill attention tự viết (online softmax, paged) vs SDPA | n=4096: SDPA causal 53,9 ms; engine Q1 (gom+mask) 105,5 ms, +57,8 MiB | **30,6 ms**, +7,8 MiB (31% trần FFMA) | không ma trận n×n; K tile dùng cho 32 query | `uv run python -m bench.bench_attn` |
| 2026-11-27 | bb3c320+khối 10 | Decode attention paged: bản đầu → nạp V sớm → lưới 4 đợt → p float4 | B=32 ctx=4096: 857 µs (41,6%) | **637 µs (56,0%)**; engine Q1 54 122 µs | che độ trễ V; đuôi đợt; stall short_scoreboard | như trên |
| 2026-11-27 | bb3c320+khối 10 | **Âm:** `__launch_bounds__(128, 5)` | 637 µs | 734 µs | spill 48 byte | như trên |
| 2026-11-27 | c332487+khối 12 | **So sánh (không vào engine):** Triton vs CUDA | softmax [4096,4096] CUDA 404 µs; decode attn B=32 ctx=4096 CUDA 639 µs | Triton 391 µs; 2 372 µs (3,7× chậm) | Triton ngang ở kernel băng thông lớn, thua ở shape nhỏ (launch Python) và attention (tl.dot sm_75) | `uv run python -m bench.bench_triton` |
| 2026-11-27 | khối 13 | GEMV INT8 per-channel (x fp16) vs fp16 | 3B gate_up M=1: fp16 486,5 µs | **247,5 µs (1,97×)**, 96,8% trần DRAM (byte thật) | đọc nửa số byte; giải nén bằng PRMT + HSUB2 | `uv run python -m bench.bench_qgemv` |
| 2026-11-27 | khối 13 | GEMV INT4 g128, warp/hàng (bản đầu) | fp16 486,5 µs | 293,7 µs (43% trần); M=8: 1 921 vs fp16 819 (**âm**) | nạp x (64 B mỗi 16 B trọng số × M) nghẽn LSU: ncu mio/lg_throttle | như trên |
| 2026-11-27 | khối 13 | **Âm:** nạp trước đoạn W kế (software pipelining) INT4 | 281,9 µs | 281,9 µs | không phải độ trễ DRAM; đã gỡ | như trên |
| 2026-11-27 | khối 13 | INT4: R = 4 hàng/warp (tái dùng x) + HFMA2 | 293,7 µs; M=8 1 921 | **140,9 µs (90,4% trần, 3,45× fp16)**; M=8 **628,7 (1,3× fp16)**; 0.5B lm_head M=1 1 462 → 475,8 | nạp x một lần cho 4 hàng | như trên |
| 2026-11-27 | khối 13 | INT8 dp4a (W8A8) | M=8 x fp16 1 123,5 µs | **448,6 µs** | không đổi kiểu, 4 MAC/lệnh; đổi số học (activation int8) | như trên |
Kết quả đầy đủ: `results/qgemv.json`, `results/triton.json`, `results/attn.json`, `results/reduce.json`, `results/gemm.json`, `results/kernels_block4.json`, `results/gemv.json`. GPU khi đo kernel: 71 → 82 °C; cuối lượt xung 1365 MHz, throttle 0x4 (giới hạn công suất phần mềm, 48 W) — các dòng cuối (softmax lớn) có thể thấp hơn vài %.

## Engine

| Ngày | Commit | Thay đổi | Trước | Sau | Vì sao | Lệnh |
|---|---|---|---|---|---|---|
| 2026-11-27 | d5544f5+khối 5 | RMSNorm CUDA (khối 4) vào forward | tuần tự 53,4 tok/s, TPOT 17,7 ms | **65,6 tok/s, 14,2 ms (−20%)** | ~340 → 49 lần launch mỗi bước; decode batch 1 bị chặn bởi host | `uv run python -m bench.throughput --modes sequential --n 8 --max-tokens 128 [--no-custom-kernels]` |
| 2026-11-27 | d5544f5+khối 5 | **Âm:** continuous batching (16 chuỗi) so với tuần tự | 69,1 tok/s | 70,3 tok/s (**1,02×**, mục tiêu ≥3× chưa đạt) | cuBLAS fp16 M ≥ 2 → HMMA trên GPU không Tensor Core, ~2 ms/ma trận; bước batch 16 = 218 ms thay vì ~6 ms theo roofline | `uv run python -m bench.throughput --n 16 --max-tokens 128` |
| 2026-11-27 | d5544f5+khối 5 | Continuous batching dưới tải open-loop 1 req/s | TTFT p99 5,89 s, TPOT p99 20 ms, 45,2 tok/s | TTFT p99 **0,76 s**, TPOT p99 231 ms, 32,0 tok/s | không chờ hàng đợi (lợi), mỗi bước batch chậm (hại, như trên) | `uv run python -m bench.loadgen --mode continuous --rate 1 --n 16 --seed 0` |
| 2026-11-27 | 3287458+cổng | GEMV tự viết vào mọi linear M ≤ 64 (ADR-0002) | tuần tự 69,1 tok/s (13,4 ms); CB 70,3 tok/s | tuần tự **86,1** (11,4 ms); CB **297,6 tok/s** → **3,46×** tuần tự | cuBLAS fp16 M ≥ 2 = HMMA chậm; GEMV dày đọc W một lần cho 8 chuỗi | `uv run python -m bench.throughput --n 16 --max-tokens 128 [--no-gemv]` |
| 2026-11-27 | 3287458+cổng | Như trên, open-loop 4 req/s | tuần tự: 69,9 tok/s, TTFT p99 25,9 s | CB: **153,7 tok/s**, TTFT p99 1,94 s; ITL p99 1,03 s (âm: prefill M>64 qua cuBLAS) | | `uv run python -m bench.loadgen --mode {sequential,continuous} --rate 4 --n 32 --seed 0 --tag=-gate` |
| 2026-11-27 | 641e4a4+khối 7 | Đo qua HTTP (server + SSE, open-loop) — mốc mới, không phải tối ưu | (in-process 4 req/s n=32: 153,7 tok/s) | 4 req/s n=64: **127,7 tok/s**, TTFT p99 17,6 s, TPOT p50 218 ms, ITL p99 1,02 s | quá tải (≈320 tok/s đưa vào > ~130 khả năng); bước prefill M > 64 qua cuBLAS fp16 p99 1,5 s làm khựng decode (dashboard khối 7) | `uv run python -m bench.http_load --rate 4 --n 64 --seed 0 --tag=-block7` |
| 2026-11-27 | 695951d+khối 9 | Linear M > 32 qua GEMM v5 thay cuBLAS fp16 (ADR-0005) | prefill M=512: 1 189 ms; loadgen 4 req/s TTFT p99 1,94 s, ITL p99 1,03 s | **168 ms (7,1×)**; TTFT p99 **0,20 s**, ITL p99 0,12 s, TPOT p99 88,8 ms, 172,5 tok/s | HMMA không Tensor Core → GEMM HFMA2 98% trần FFMA | `uv run python -m bench.step_time`; `uv run python -m bench.loadgen --mode continuous --rate 4 --n 32 --seed 0 --tag=-b9` |
| 2026-11-27 | 695951d+khối 9 | Bỏ đồng bộ ẩn: boolean indexing → gather chỉ số; sample batch một `.tolist()` | 24 `cub::DeviceSelect` + sync mỗi bước eager | 0 | thấy trong Nsight Systems | `nsys profile ... -m tools.nsys_step --no-graphs` |
| 2026-11-27 | 695951d+khối 9 | CUDA Graph cho decode thuần | B=1: 12,67 ms; tuần tự 86,1 tok/s; CB 297,6 | B=1 **10,36 ms (−18%, mục tiêu −30% chưa đạt)**; tuần tự **105,8**; CB **339,9** | bỏ ~1 170 launch + Python; phần còn lại GPU-bound (attention SDPA 2,7 ms) | `uv run python -m bench.step_time [--no-graphs]`; `uv run python -m bench.throughput --n 16 --max-tokens 128` |
| 2026-11-27 | 695951d+khối 9 | **Âm (đã sửa):** graph chỉ bucket C ≥ 256 | CB 297,6 | 258,4 | chuỗi ngắn đệm lên 256 → SDPA thừa việc; thêm bucket 64/128 → 339,9 | như trên |
| 2026-11-27 | 80297eb+khối 11 | Attention tự viết (paged) vào engine | B=1 10,36 ms, B=32 120,4 ms; 1 054 kernel/bước | B=1 7,54, B=32 45,6 ms; 788 kernel | SDPA đệm 1 query lên tile 64, gom K/V mỗi layer | `uv run python -m bench.step_time --no-fused`; `uv run python -m tools.count_kernels` |
| 2026-11-27 | 80297eb+khối 11 | Fusion: qkv/gate_up gộp, RoPE+ghi KV, residual+RMSNorm, SiLU×up | B=1 7,54 ms, 788 kernel | **6,33 ms (MBU 83%), 237 kernel**; tuần tự 153,3 tok/s; CB **687,4 (4,48×)**; loadgen TPOT p99 12,4 ms | ít launch; k/v trong GEMV 1 152 hàng | `uv run python -m bench.step_time`; `bench.throughput --n 16 --max-tokens 128`; `bench.loadgen --rate 4 --n 32 --tag=-b11` |
| 2026-11-27 | 80297eb+khối 11 | CUDA Graph (đo lại với kernel mới) | eager 6,60 ms | graph 6,33 ms (−4%) | còn 237 kernel: launch không còn là nút thắt | `uv run python -m bench.step_time --no-graphs` |
| 2026-11-27 | 9188da2 (cổng Q2) | Đo lại toàn bộ | Cổng Q1: tuần tự 86,1 tok/s, CB 297,6, HTTP 4 req/s 127,7 tok/s TTFT p99 17,6 s | tuần tự **154,4**, CB **690,0 (4,47×)**, HTTP 4 req/s **290,6 tok/s, TTFT p99 0,094 s, TPOT p99 13,7 ms** | GEMM prefill, attention paged, fusion, graph | docs/notes/cong-q2.md |
| 2026-11-27 | khối 14 | 0.5B INT8 per-channel (weight-only) | fp16: ppl 15,790, B=1 6,38 ms, 942 MiB | ppl 15,757 (−0,2%), **3,78 ms (1,69×)**, 472 MiB; B=8 **âm** 11,0 → 14,5 ms | byte ÷2; GEMV INT8 M ≥ 4 issue-bound | `uv run python -m bench.quant_eval --variants fp16,int8,int4` |
| 2026-11-27 | khối 14 | 0.5B INT4 AWQ + lm_head INT8 | RTN INT4: ppl 20,82 (+31,9%) | **18,11 (+14,7%)**, 2,91 ms (2,19× fp16), 312 MiB | AWQ giảm sai số đầu ra 2,75×; head nhạy nhất | `uv run python -m quant.awq` rồi `bench.quant_eval --variants int4-awq-head8 --awq results/raw/awq-Qwen2.5-0.5B-Instruct-int4.pt` |
| 2026-11-27 | khối 14 | 3B INT4 trong 4 GB | fp16/INT8: không vừa (tính trước + OOM thật) | **chạy được**: 1 564 MiB, 11,89 ms/token (84 tok/s, MBU 74%), ppl 11,39 (+20,5% vs bf16 CPU trên 4 khúc); head INT8: 10,78 | lượng tử khi nạp, từng khúc 4 096 hàng | `bench.quant_eval --model Qwen/Qwen2.5-3B-Instruct --variants int4-head8,int4 --ref int4-head8`; `bench.quant_ref_cpu --chunks 4` |
| 2026-11-27 | khối 15 | Sampling GPU một kernel (radix select, khối lượng số nguyên, Philox) vs Python từng hàng | B=32 top-p 0,9: 13,7 ms; B=1: 503 µs | **1,08 ms (12,7×)**; B=1 321 µs | không sort, không sync mỗi chuỗi | `uv run python -m bench.bench_sampling` |
| 2026-11-27 | khối 15 | Kernel sampling: histogram nhân bản ×8, atomic u32 (đếm) / hai u32 có nhớ (khối lượng), khối lượng u32 | B=1 top-k 2 832 µs, temp 205 | **243 µs, 113–131 µs** | atomic dồn một ngăn; atomic u64 shared = vòng CAS; F2I.U64 đắt | như trên |
| 2026-11-27 | khối 15 | **Âm:** nạp float4 trong kernel sampling | top-k 797 µs | 731 µs (≈ nhiễu) | không phải độ trễ nạp | như trên |
| 2026-11-27 | khối 15 | Sampling GPU trong engine (decode, temp 0,8/top_p 0,9) | B=1 6,68 ms; B=16 27,29 ms; 86 sync/9 bước (B=8) | **6,51 (−2,5%)**; **22,14 ms (−19%)**; 1 sync/bước decode | | `bench.bench_sampling`; `nsys ... tools.nsys_step --batch 8 --sample [--no-gpu-sampling]` |
| 2026-11-27 | khối 15 | **Âm (đã gỡ):** đầu vào CUDA Graph qua bộ đệm pinned | 14 sync, H2D pageable 33,5 µs | 14 sync, 30,4 µs | mảng vài chục byte | như trên |

