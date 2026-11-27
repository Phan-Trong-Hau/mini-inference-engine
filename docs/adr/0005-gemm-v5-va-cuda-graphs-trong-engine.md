# ADR-0005: Linear M > 32 qua GEMM v5 (HFMA2) tự viết; decode thuần qua CUDA Graph

Ngày: 2026-11-27 (khối 9). Trạng thái: đã áp dụng (`EngineConfig.use_custom_gemm`, `use_cuda_graphs`).

## Bối cảnh
- Dashboard khối 7: bước có prefill > 64 token đi qua cuBLAS fp16 (HMMA không Tensor Core) mất tới 1,5 s, làm mọi chuỗi đang decode khựng theo (ITL p99 1 s).
- Khối 8: GEMM v3 (fp32) 72% trần FFMA, v5 (HFMA2) 92–102%; cả hai nhanh hơn cuBLAS fp16 4–9×.
- Profile cổng Q1: decode batch 1 có ~5,8 ms chi phí host (Python + ~1 170 lần launch kernel mỗi bước).

## Quyết định
1. **Điểm chuyển GEMV → GEMM = 32 hàng** (`Qwen2.GEMV_MAX_M`). Đo một layer đủ 7 ma trận (`results/gemm_crossover.json`): M = 24: GEMV 984 µs, GEMM v5 1 293; M = 32: 1 305 vs 1 302; M = 48: 1 949 vs 1 352. (Q1 dùng 64 vì khi đó lựa chọn còn lại là cuBLAS fp16.)
2. **GEMM v5** (HFMA2, tích fp16 từng đoạn 8 rồi cộng fp32) thay vì v3 (fp32): nhanh hơn 1,3×; độ khớp với HF fp32 khi ép MỌI linear qua GEMM (`tools.gpu_agreement --custom-kernels --gemv-max-m 0`): v5 **16/16** prompt khớp trọn, v3 15/16 (`results/gpu_agreement_gemm_v{3,5}.json`). Sai số trung bình kernel lớn hơn 2,7× nhưng không thấy ảnh hưởng ở mức token. Đổi về v3 bằng `model.gemm_version = 3` nếu một đánh giá chất lượng sau này cho thấy khác.
3. **CUDA Graph cho bước decode thuần** (mọi chuỗi đúng 1 token mới), bucket B ∈ {1, 2, 4, 8, 16, 32} × C ∈ {64, …, 4 096}; bước có prefill chạy eager.

## Hệ quả (đo)
- Prefill một chuỗi (`bench.step_time`): M = 512: 1 189 → **168 ms** (7,1×); M = 2 048: 4 991 → 1 124 ms (4,4×; phần còn lại chủ yếu là attention SDPA).
- Decode batch 1 ctx 200: 12,67 → **10,36 ms (−18%)** — chưa đạt −30%: sau graph, bước gần bằng tổng thời gian kernel (10,0 ms), trong đó attention SDPA 2,7 ms (một query bị đệm lên tile 64 hàng). Khối 11 thay attention.
- `bench.throughput` (16 chuỗi × 128 token): tuần tự 86,1 → **105,8 tok/s**; CB 297,6 → **339,9 tok/s** (3,21×).
- Loadgen open-loop 4 req/s: TTFT p99 1,94 → **0,20 s**, TPOT p99 **88,8 ms** (N2 ≤ 100 ms đạt), 153,7 → 172,5 tok/s.
- Rủi ro: graph giữ con trỏ — mọi đầu vào là tensor tĩnh; hàng đệm ghi vào **block rác** cuối pool (không thuộc allocator). Test `tests/test_graphs.py` so graph với eager từng token.
