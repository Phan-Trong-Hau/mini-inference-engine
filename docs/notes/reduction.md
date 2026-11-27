# Ghi chú: Reduction (tổng một mảng) — 5 phiên bản

Nộp của khối 4, tuần 7. Mã: `csrc/kernels/reduce.cu`. Tái tạo: `make -C csrc && build/bench/reduce` (→ `results/reduce.json`); Nsight Compute: lệnh ở cuối.

Mảng 64 M float = 256 MiB (≫ L2 1 MiB), dữ liệu khác 0. Trần DRAM đo được 188,5 GB/s (khối 2). 7 lần lặp, trung vị.

| Phiên bản | Ý tưởng | ms | GB/s | % trần | Lệnh (warp-level) | DRAM % (ncu) | Stall chính (chu kỳ/lệnh) |
|---|---|---|---|---|---|---|---|
| v0_atomic | mỗi luồng atomicAdd vào 1 ô | 117,9 | 2,3 | 1,2% | — | — | atomic tuần tự hoá ở L2 (1,76 ns/atomic) |
| v1_tree_divergent | cây shared, `tid % (2s) == 0` | 9,43 | 28,5 | 15% | 523 M | 12,7% | short scoreboard 2,2 (shared), barrier 1,7 |
| v2_tree_sequential | cây shared, `tid < s` | 6,18 | 43,4 | 23% | 215 M | 19,1% | barrier 4,6, long scoreboard 4,0 |
| v3_shuffle | grid-stride, nhiều phần tử/luồng, warp shuffle | 2,00 | 134,3 | 71% | 18,9 M | 68,7% | long scoreboard 64,8 (chờ DRAM) |
| v4_vec4 | như v3 + nạp `float4` | **1,43** | **188,0** | **99,7%** | 6,3 M | 97,9% | long scoreboard 145 (chờ DRAM) |
| torch.sum | (đối chiếu) | 1,44 | 186,7 | 99% | | | |

Đọc bảng:
- **v1 → v2**: số lệnh giảm 2,4× (bỏ `%`, warp làm/nghỉ đồng loạt). `thread_inst_per_inst` của v1 vẫn ~31,9/32: phân kỳ chỉ ở các bước cuối, nên cái giá chính của v1 là **số lệnh** (`%` là phép chia số nguyên đắt) chứ không phải phân kỳ.
- **v2 → v3**: v2 dùng một luồng cho một phần tử, nửa số luồng rảnh ngay bước đầu, mỗi phần tử phải qua shared + `__syncthreads` 8 lần. v3 cộng trong thanh ghi rồi chỉ rút gọn một lần mỗi block: lệnh giảm 11×.
- **v3 → v4**: khi đã ít lệnh, giới hạn là số byte “đang bay”. `float4` (lệnh `LDG.E.128`) mang 16 byte/lệnh thay vì 4 → đủ yêu cầu chờ DRAM để bão hoà bus (Little's law ~48 KB đang bay, khối 2). Stall “long scoreboard” tăng (145) nghĩa là warp gần như chỉ còn **chờ bộ nhớ** — đúng trạng thái mong muốn của kernel memory-bound.
- Occupancy: v3/v4 đạt 98–100% warp hoạt động (4 block × 256 luồng/SM, 16–20 thanh ghi/luồng).
- Bank conflict shared: 0 ở mọi phiên bản.

Sai số: tổng fp32 lệch tuyệt đối 0,08–1,5 so với tổng double (−33 552,444) — tổng của 64 M số dồn vào fp32 mất chính xác theo thứ tự cộng; v3/v4 cộng theo cây nên lệch ít hơn v0.

Lệnh Nsight Compute (cần sudo, ADR-0001):
```
sudo /usr/local/cuda-13.2/bin/ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio -k v4_vec4 -c 1 build/bench/reduce
```
File `.ncu-rep` đầy đủ: `results/raw/reduce.ncu-rep` (không commit).
