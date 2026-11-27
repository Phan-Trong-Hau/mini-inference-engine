# ADR-0004: Hiệu chỉnh mục tiêu GEMM: so với cuBLAS fp32 và trần FFMA đo được, không so cuBLAS fp16

Ngày: 2026-11-27 (khối 8). Trạng thái: đã áp dụng (PLAN.md mục 3, weeks/Q2.md tuần 17).

## Bối cảnh
- Mục tiêu gốc: “GEMM ≥ 70% tốc độ cuBLAS fp16 ở cỡ ma trận của model”.
- Trên GTX 1650 (TU117, **không có Tensor Core**), cuBLAS fp16 với M ≥ 2 chọn kernel HMMA và chỉ đạt **~310–345 GFLOP/s** ở mọi shape prefill (`results/gemm.json`) — 10% trần FFMA. 70% của con số đó = 240 GFLOP/s: bản tile shared ngây thơ (v1, 330 GFLOP/s) đã “đạt”. Mục tiêu như vậy không đo gì cả.
- Đường tốt nhất cuBLAS có trên máy này cho phép tính fp16-vào là SGEMM fp32 (đổi kiểu x, W sang fp32): **1 500–1 540 GFLOP/s** ở M ≥ 128 (48–49% trần FFMA 3 156 GFLOP/s đo ở khối 2). Không có thuật toán cuBLAS nào khác dùng được (cuBLASLt cũng rơi HMMA — ADR-0002).

## Quyết định
Mục tiêu khối 8 đổi thành hai vạch, cả hai đo ở shape prefill 0.5B (M = 64…2 048):
1. **≥ 70% trần FFMA đo được (≥ 2 209 GFLOP/s)** ở shape lớn (M ≥ 512) cho bản tích luỹ fp32 — vạch theo roofline, không phụ thuộc thư viện.
2. **≥ cuBLAS fp32 (SGEMM, không tính đổi kiểu)** ở mọi shape có N ≥ 896 — vạch “không thua thư viện”.
cuBLAS fp16 vẫn được đo và ghi để thấy khoảng cách, nhưng không làm mục tiêu.

## Hệ quả (đo, `uv run python -m bench.bench_gemm`)
- v4 (fp32, double buffer) M = 512–2 048: 2 268–2 364 GFLOP/s = **72–75% trần** → vạch 1 đạt; nhanh hơn cuBLAS fp32 **1,5×**, cuBLAS fp16 **6,7×**.
- v5 (HFMA2, tích fp16 từng đoạn 8 rồi cộng fp32): 2 966–3 224 GFLOP/s = **94–102% trần FFMA** (vượt được vì HFMA2 làm 2 phép/lệnh; trần half2 là 6 390). Sai số trung bình lớn hơn v4 2,7× (3,9e-4 so với 1,4e-4 trên |y| ≈ 0,8).
- Vạch 2 **chưa đạt** ở shape hẹp: k/v_proj (N = 128) mọi M (v4: 229–1 290 so với cuBLAS fp32 840–1 725) và M = 64–256 với N = 896 (q/o, down) — lưới chỉ 7–28 block cho 14 SM; tile 64×64 (4×4 mỗi luồng) có cường độ thấp. Ghi NOT DONE, hướng xử lý: split-K hoặc tile chữ nhật 128×64; trong engine, k/v được gộp với q (khối 11) nên shape N = 128 biến mất.
