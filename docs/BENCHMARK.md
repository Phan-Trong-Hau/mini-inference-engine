# Phương pháp đo

Một con số không có cách tái tạo thì không được ghi vào PERF.md.

## 1. Trước khi đo
- Tắt Ollama và app dùng GPU khác; kiểm `nvidia-smi` còn trống VRAM.
- Cắm sạc, chế độ hiệu năng; ghi nhiệt độ, xung SM, xung bộ nhớ, công suất trước và sau.
- Khởi động (warm-up) rồi mới đo; lặp ≥5 lần, báo trung vị và khoảng [min, max].
- Ghi commit, model, dtype, cấu hình engine.

## 1b. Trần đo được của máy (khối 2, 2026-11-27)

Nguồn: `results/roofline.json`, tái tạo `make -C csrc && uv run python -m bench.roofline`. Mọi “% trần” chia cho các số này, **không** dùng thông số quảng cáo.

| Trần | Giá trị |
|---|---|
| DRAM đọc | **188,5 GB/s** (GDDR6, 98% của 192 lý thuyết) |
| DRAM chép (đọc+ghi) | 170,7 GB/s |
| L2 | 381 GB/s |
| FP32 | 3 156 GFLOP/s |
| FP16 half2 | 6 390 GFLOP/s |

- Khởi động ≥1 s trước khi đo (GPU cần ~1 s để từ P8 lên xung tối đa).
- Nsight Compute cần `sudo` (ADR-0001).

## 2. Đo kernel (khối C)
- Đo bằng cudaEvent quanh nhiều lần gọi; xoá L2 giữa các lần nếu đo DRAM.
- Báo **GB/s** (byte cần đọc/ghi tối thiểu / thời gian) hoặc **GFLOPS**, kèm **% trần đo được** ở tuần 4 (không dùng thông số quảng cáo).
- Test đúng so với PyTorch trước khi đo; nhiều shape, cả shape lẻ.
- Nsight Compute cho kernel chính: lưu file `.ncu-rep` vào results/raw/ (không commit), ghi các chỉ số chính vào notes.

## 3. Đo engine (khối E)
- **Offline:** bench/throughput.py: tokens/s, TPOT trung bình; cùng số token output giữa các bên (`ignore_eos`).
- **Online:** bench/loadgen.py, **open-loop**: thời điểm gửi lấy từ phân phối Poisson theo seed, không chờ request trước. Quét tốc độ đến để vẽ đường throughput–latency.
- Báo p50/p90/p99 của TTFT, TPOT, ITL, queue time; goodput theo SLO.
- Định nghĩa từng số: SPEC.md mục 6.

## 4. Ghi kết quả
- JSON thô vào results/ (kèm thông tin máy); tóm tắt vào PERF.md:

| Ngày | Commit | Thay đổi | Trước | Sau | Vì sao | Lệnh |
|---|---|---|---|---|---|---|

- Kết quả âm (chậm hơn, không có lợi) vẫn ghi, rồi gỡ thay đổi.
