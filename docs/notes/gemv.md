# Ghi chú: GEMV fp16 — trái tim của decode

Nộp của khối 6. Mã: `csrc/kernels/gemv.cu`. Test: `uv run pytest tests/test_gemv.py` (113 ca). Đo: `uv run python -m bench.bench_gemv` → `results/gemv.json`. 2026-11-27, GPU 46 → 65 °C; cuối lượt 1455 MHz, throttle 0x4 (giới hạn công suất 49 W).

## 1. Vì sao decode là GEMV; byte/FLOP từng lớp (Qwen 0.5B, mỗi layer)

Decode batch M: `y[M, N] = x[M, K] · W[N, K]ᵀ`. Byte tối thiểu ≈ `2·N·K` (trọng số, đọc một lần), FLOP = `2·M·N·K` → cường độ ≈ **M FLOP/byte**. Với M ≤ 8 ≪ điểm gãy 16,7 (fp32) / 33,9 (fp16x2): **memory-bound**, trần = băng thông DRAM.

| Lớp | N × K | Byte W (fp16) | Thời gian tối thiểu ở 188,5 GB/s |
|---|---|---|---|
| q_proj, o_proj | 896 × 896 | 1,61 MB | 8,5 µs |
| k_proj, v_proj | 128 × 896 | 0,23 MB | 1,2 µs (thực tế chặn bởi độ trễ ~4 µs) |
| gate, up | 4864 × 896 | 8,72 MB | 46,2 µs |
| down | 896 × 4864 | 8,72 MB | 46,2 µs |
| lm_head (1 lần/bước) | 151 936 × 896 | 272 MB | 1 444 µs |

## 2. Kết quả (µs, trung vị 7 lần; W xoay vòng qua các bản sao ≥16 MiB để không trúng L2)

### Batch 1: từng phiên bản và coalescing

| Lớp | v0 một luồng/hàng | col-major một luồng/cột | v1 warp/hàng | v2 + vector 16 B | **v3 (split-K tự chọn)** | cuBLAS fp16 |
|---|---|---|---|---|---|---|
| q/o 896×896 | 77,9 (11%) | 28,3 (30%) | 11,3 (76%) | 11,2 (77%) | **11,1 (77%)** | 14,2 (60%) |
| k/v 128×896 | 76,7 (2%) | 26,2 (5%) | 4,4 (28%) | 4,6 | **4,4 (28%)** | 10,4 (12%) |
| gate/up 4864×896 | 402 (12%) | 51,1 (91%) | 49,6 (93%) | 49,5 | **49,4 (93,7%)** | 64,1 (72%) |
| down 896×4864 | 415 (11%) | 145 (32%) | 50,7 (91%) | 49,3 | **49,1 (94,4%)** | 62,6 (74%) |
| lm_head 151936×896 | — | — | 1 461 (99%) | 1 460 | **1 460 (99,1%)** | 1 883 (77%) |

(% = % trần DRAM 188,5 GB/s.)

### Batch 2–8 (“GEMV dày”): tái dùng trọng số

| Lớp | M=2 v3 / cuBLAS | M=4 v3 / cuBLAS | M=8 v3 / cuBLAS |
|---|---|---|---|
| q/o | 11,5 / 305 | 13,7 / 305 | 21,9 / 304 |
| k/v | 4,4 / 48 | 4,4 / 48 | 5,5 / 48 |
| gate/up | 50,9 (91%) / 1 792 | 55,4 (84%) / 1 795 | 89,5 (52%) / 1 792 |
| down | 49,9 (93%) / 1 624 | 53,7 (87%) / 1 626 | 85,3 (55%) / 1 629 |
| lm_head | 1 475 (98%) / 50 481 | 1 621 (90%) / 50 593 | 2 756 (53%) / 50 470 |

GEMV dày nhanh hơn cuBLAS fp16 **20–35×** ở M ≥ 2 (cuBLAS rơi vào HMMA, BASELINE mục 1).

## 3. Vì sao đạt hoặc không đạt trần

- **v0 (11%)**: luồng t đọc `W[t, k]`, luồng t+1 đọc `W[t+1, k]` cách K·2 = 1 792 byte → mỗi lệnh nạp của warp chạm 32 dòng cache khác nhau, mỗi dòng 32 byte chỉ dùng 2 byte. Không coalesce.
- **col-major (W chuyển vị [K, N])**: luồng liền nhau đọc `Wt[k, n..n+31]` liền nhau → coalesce hoàn hảo. Đạt 91% ở gate (N = 4864 luồng = đủ song song) nhưng chỉ 30% ở q/o và down (N = 896 luồng: quá ít warp để che độ trễ, Little's law). Bài học: coalescing là điều kiện cần, chưa đủ.
- **v1 (warp/hàng)**: 32 lane đọc 32 half liền nhau (64 byte) → coalesce, và số warp = N (896 warp với q/o). Đạt 93% ở lớp lớn.
- **v2 vector 16 byte**: gần như bằng v1 ở đây — vì lớp lớn đã gần trần; giảm số lệnh (ncu: M=1 gate 1,48 M lệnh, issue 36%, long-scoreboard 16 = chờ DRAM).
- **Split-K cho k/v (128×896)**: chỉ 128 hàng → 128 warp (≈ 9 warp/SM). Chia 4 warp/hàng → 512 warp. Nhưng thời gian không đổi (4,4 µs) vì cả ma trận chỉ 229 KB: 1,2 µs truyền + ~3 µs độ trễ launch/DRAM. **Kết quả âm có giải thích**: ma trận nhỏ bị chặn bởi độ trễ, không phải song song. Lời giải thật: gộp q/k/v thành một GEMV (1 152 × 896) — để dành khối 11 (fusion).
- **M = 8 (52–55%)**: ncu (gate, M=8): lệnh 4,04 M (2,7× M=1), long-scoreboard chỉ 1,2, issue active 57% → kernel **không còn chờ DRAM mà chờ chính nó**: mỗi đoạn W 16 byte kéo theo 8 lần nạp x (từ L1) và 8 lần chuyển half→float của W. Cải tiến (bài tập): chuyển W sang float một lần cho cả M; giữ x trong shared memory; hoặc tích luỹ `half2` (`__hfma2`) rồi đổ ra fp32 định kỳ.

## 4. Nghiệm thu
- Khớp số với `F.linear`: 113 test (13 shape gồm K không chia hết 8, N lẻ, con trỏ lệch; M = 1, 2, 3, 8; có/không bias). Sai số công bố: atol 2e-3 + rtol 1e-2 so với tích fp32.
- **≥75% DRAM ở batch 1: đạt** cho q/o (77%), gate/up (93,7%), down (94,4%), lm_head (99,1%) — các lớp chiếm 98% byte mỗi bước. **Không đạt** cho k/v (28%, chặn bởi độ trễ, giải thích trên).
- Nhanh hơn hoặc ngang cuBLAS ở batch 1: **nhanh hơn ở mọi shape** (1,2–2,3×).
