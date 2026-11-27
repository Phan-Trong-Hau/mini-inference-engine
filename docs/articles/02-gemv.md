# GEMV: viết lại phép nhân ma trận–vector và thắng cuBLAS 20–35×

*Bài chủ đề 2/4. Mã: `csrc/kernels/gemv.cu`; test `uv run pytest tests/test_gemv.py`; đo `uv run python -m bench.bench_gemv`.*

## Vì sao phải tự viết
Ở tuần 6, engine dùng `F.linear` (cuBLAS). Continuous batching cho **1,02×** — gần như không lợi gì. Profile cho thấy với batch M ≥ 2, cuBLAS fp16 chậm **33×** so với M = 1. Lý do (xác nhận ở khối 19): cuBLAS chọn kernel Tensor Core, mà GTX 1650 không có Tensor Core thật. Thay vì chờ phần cứng mới, ta viết GEMV riêng.

## Bài toán
Decode: `y[M, N] = x[M, K] · W[N, K]ᵀ`, M ≤ 8. Byte ≈ 2·N·K (đọc W một lần), FLOP = 2·M·N·K → cường độ ≈ M FLOP/byte ≪ 34: **memory-bound**. Mục tiêu duy nhất: đọc W ở tốc độ gần 188,5 GB/s.

## Bốn phiên bản, mỗi bản một bài học

| Bản | Ý | gate/up 4864×896 (M=1) | Bài học |
|---|---|---|---|
| v0 | một luồng một hàng | 402 µs (12%) | luồng liền nhau đọc cách nhau 1 792 byte → mỗi dòng cache 32 byte chỉ dùng 2 byte |
| col-major | W chuyển vị, một luồng một cột | 51 µs (91%) nhưng q/o chỉ 30% | coalescing đủ, nhưng N = 896 luồng quá ít warp để che độ trễ (định luật Little) |
| v1 | **một warp một hàng** | 49,6 µs (93%) | 32 lane đọc liền nhau, số warp = N |
| v2/v3 | nạp 16 byte, split-K tự chọn | **49,4 µs (93,7%)** | giảm lệnh; split-K không giúp ma trận nhỏ (kết quả âm) |

lm_head (151 936 × 896, 272 MB) đạt **99,1%**.

## Batch nhỏ: đọc một lần, dùng M lần
Với M = 2..8, mỗi warp đọc một đoạn W một lần rồi nhân với M vector x (nằm trong L1). Thời gian gần như không đổi đến M = 4: gate/up 49,4 → 55,4 µs, trong khi cuBLAS là 1 795 µs. Đến M = 8 chỉ còn 52–55% trần: ncu cho thấy kernel không còn chờ DRAM (long-scoreboard 1,2) mà **chờ chính nó** (issue active 57%) — mỗi 16 byte W kéo theo 8 lần nạp x và 8 lần đổi half→float. Cách sửa (khối 13/18): mỗi warp xử lý R = 4 hàng để tái dùng x.

## Giới hạn thật: ma trận quá nhỏ
k/v_proj 128 × 896 = 229 KB. Truyền hết mất 1,2 µs, nhưng kernel tốn 4,4 µs: độ trễ khởi chạy + một vòng DRAM (~460 chu kỳ) không che được khi chỉ có 128 warp. Chia K cho 4 warp/hàng (split-K) không đổi gì. Lời giải thật là **gộp** k và v với q (fusion, khối 11): một GEMV 1 152 × 896 thay vì ba.

## Kết quả trong hệ thống
GEMV vào engine ở cổng Q1: continuous batching **1,02× → 3,46×** (mục tiêu ≥ 3× đạt), cuối cùng 4,57× sau attention và fusion.

## Bài học
1. Coalescing là điều kiện cần, **đủ song song** là điều kiện đủ.
2. Khi kernel ngừng chờ DRAM, đếm lệnh (ncu `inst_executed`, issue active) — bạn đã thành issue-bound.
3. Thư viện tối ưu cho phần cứng "điển hình"; trên phần cứng lệch chuẩn, một kernel 60 dòng có thể thắng 20×.

*Đọc tiếp: [Paged attention](03-paged-attention.md) · ghi chú gốc: [notes/gemv.md](../notes/gemv.md), [ADR-0002](../adr/0002-gemv-tu-viet-cho-linear-batch-nho.md).*
