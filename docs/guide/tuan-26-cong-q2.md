# Tuần 26: Cổng Q2 (v0.2)

> Đo lại toàn bộ, đặt mọi kernel lên roofline, chuẩn bị tự phỏng vấn “kernel này nhanh hơn bao nhiêu trong hệ thống, và vì sao”, tag v0.2. Số đầy đủ: [docs/notes/cong-q2.md](../notes/cong-q2.md).

## 1. Toàn cảnh một bước decode batch 1, từ Q1 tới Q2

| Mốc | ms/bước | Kernel/bước | Đã đổi gì |
|---|---|---|---|
| Cổng Q1 | 11,4 | ~1 170 | GEMV tự viết, RMSNorm tự viết |
| Khối 9 | 9,24–10,36 | ~1 050 (eager) / 1 graph | bỏ đồng bộ ẩn, CUDA Graph |
| Khối 11 | **6,27–6,33** | 237 (eager) / 1 graph | attention paged tự viết, gộp kernel |
| Trần (đọc 988 MB / 188,5 GB/s) | 5,24 | | |

Còn cách trần 1,06 ms (MBU 83%). Thời gian GPU một bước 6,09 ms (`tools.count_kernels`), nên phần host chỉ còn ~0,2 ms; phần còn lại nằm trong GPU: GEMV k/v-cỡ-nhỏ, norm, rope, attention ngắn (chặn bởi độ trễ), lm_head + chép logits.

## 2. Nghiệm thu Q2 — bảng thật

| Khối | Nghiệm thu | Kết quả |
|---|---|---|
| 7 | F4, F5, F6; giải thích request chậm từ dashboard | Đạt (36 test; dashboard + trace) |
| 8 | ≥ 70% cuBLAS fp16 → hiệu chỉnh ADR-0004 | 72–75% (v3), 92–102% (v5) trần FFMA; **chưa** ≥ cuBLAS fp32 ở shape hẹp |
| 9 | TTFT giảm; −30% bước decode B=1 nhờ graph | TTFT p99 ÷16; **graph chỉ −18% → −4%** (xem khối 11) |
| 10 | Khớp số; bộ nhớ không n²; ≥ 60% băng thông | Khớp (104 test); O(n); **56,0%** |
| 11 | TPOT giảm + MBU; số kernel giảm | 9,24 → 6,31 ms, MBU 83%; 788 → 237 |
| 12 | Bảng so sánh trung thực | ADR-0006 |

## 3. Tự phỏng vấn (CHO NGƯỜI LÀM — máy không làm thay được)
Trả lời thành lời, không nhìn tài liệu, rồi đối chiếu `docs/notes/cong-q2.md` mục 3:
1. GEMM v5 nhanh hơn cuBLAS fp16 9× trong microbenchmark. TTFT p99 ở 4 req/s giảm 16×. Vì sao hệ số trong hệ thống lại **lớn hơn**?
2. Decode attention nhanh hơn 85× nhưng bước B = 32 chỉ nhanh hơn 2,6×. Phần còn lại của bước là gì? Tính bằng số.
3. Vì sao CUDA Graph từ −18% xuống −4% mà không có gì sai?
4. MBU 83% ở batch 1 — liệt kê ba thứ chiếm 1,06 ms còn lại và cách đo từng thứ.
5. Vì sao MBU ở batch 32 chỉ 13% mà throughput vẫn cao nhất? MBU có còn là chỉ số đúng?
6. Nếu chỉ được làm một việc tiếp theo để tăng throughput ở 8 req/s, đó là gì? (Gợi ý: GEMV nhóm 8 đọc W ⌈B/8⌉ lần; TPOT p99 56 ms.)

## 4. Bài tập
1. Chạy lại `uv run python -m tools.roofline_table` sau khi tự tối ưu một kernel; bảng phải đổi đúng một dòng.
2. Viết lại từ đầu, bấm giờ 45 phút mỗi bài: GEMM tiled + register tiling (khối 8), online softmax decode attention (khối 10).
