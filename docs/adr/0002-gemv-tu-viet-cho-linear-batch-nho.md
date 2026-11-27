# ADR-0002: Linear với M ≤ 64 đi qua GEMV tự viết, không qua cuBLAS fp16

Ngày: 2026-11-27 (cổng Q1). Trạng thái: đã áp dụng (`EngineConfig.use_custom_gemv = True`).

## Bối cảnh
- BASELINE (khối 3): trên GTX 1650 (TU117, không có Tensor Core thật), cuBLAS fp16 với M ≥ 2 chọn kernel HMMA `volta_fp16_s884gemm_*` và mất ~1,8–2,3 ms cho [M, 896] × [896, 4864] bất kể M (M = 1: 0,07 ms). Cờ `allow_fp16_reduced_precision_reduction` và cuBLASLt không đổi được.
- Hệ quả khối 5: continuous batching 16 chuỗi chỉ 1,02× tuần tự (bước 218 ms).
- Khối 6: GEMV tự viết đạt 93–99% trần DRAM ở các lớp lớn với M = 1 và nhanh hơn cuBLAS 20–35× ở M = 2–8.

## Quyết định
`Qwen2._linear` (`engine/model.py`): nếu model fp16 trên GPU, extension có, và M ≤ 64 → `ops.gemv`; M > 8 chia nhóm 8 (mỗi nhóm đọc W một lần). M > 64 (prefill dài) → `F.linear` (cuBLAS) như cũ.

## Hệ quả (đo, `results/throughput_gemv.json`)
- Tuần tự: 69,1 → **86,1 tok/s** (TPOT 13,4 → 11,4 ms).
- Continuous batching 16 chuỗi: 70,3 → **297,6 tok/s** → **3,46× tuần tự** (đạt N1 ≥ 3×).
- Độ khớp với HF fp32: 15/16 prompt khớp trọn 32 token (cuBLAS: 16/16); 1 prompt (“Định nghĩa thuật toán.”) lệch từ token thứ 12 (11 token đầu trùng) do thứ tự cộng fp32 khác cuBLAS làm hai token gần bằng điểm đổi chỗ. Test `tests/test_engine_gpu.py` giữ ≥ 90%.
- Ngưỡng 64 chưa được tối ưu (đọc W 8 lần ở M = 64 vẫn rẻ hơn HMMA); khối 8 (GEMM tự viết) sẽ thay phần M lớn và xem lại ngưỡng.
