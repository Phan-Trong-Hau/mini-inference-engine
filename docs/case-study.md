# Case study: một inference engine tự viết trên GPU laptop 4 GB

*Mini Inference Engine (AIP-03) — 52 tuần, một người, một GTX 1650. Đọc trong 10 phút. Chi tiết kỹ thuật: [GIAI-THICH.md](GIAI-THICH.md); mọi số: [PERF.md](PERF.md); cái gì chưa xong: [STATUS.md](STATUS.md).*

## 1. Bài toán
Phục vụ LLM (Qwen2.5 0.5B–3B) qua API tương thích OpenAI, cho nhiều người cùng lúc, trên một GPU laptop GTX 1650 4 GB — và **tự viết mọi tầng** (forward pass, KV cache, scheduler, kernel CUDA C++, server) để hiểu tận gốc vì sao inference nhanh hay chậm. Không dùng vLLM, llama.cpp, flash-attn, bitsandbytes trong lõi; chúng chỉ là mốc so sánh.

## 2. Ràng buộc định hình mọi quyết định
- **Băng thông 188,5 GB/s, fp16 6,4 TFLOP/s** (đo, không lấy spec) → điểm gãy roofline 34 FLOP/byte.
- **Không có Tensor Core** dù compute capability 7.5: lệnh HMMA chạy được nhưng chậm ~10× HFMA2 (đo ở khối 19: 581–686 vs 6 104 GFLOP/s). Phát hiện này giải thích cả "cuBLAS fp16 chậm 33×" ở tuần 6 lẫn vách đá của vLLM ở khối 20.
- **4 GB VRAM**: model 3B chỉ vừa ở INT4.
- **Ngân sách cloud bằng 0**: phần cần GPU datacenter (Tensor Core thật, multi-GPU thật) để ở mức lý thuyết + mô phỏng, ghi NOT DONE.

## 3. Kiến trúc
```
client / AIP-01 gateway ──HTTP+SSE──▶ server (FastAPI): kiểm tham số, tokenize, hàng đợi có trần (429)
                                         │
                          engine loop (1 luồng chạm GPU): scheduler · paged KV · prefix cache
                                         │
                          kernel CUDA tự viết: GEMV · GEMM · attention · fused · INT8/INT4 · sampling
```

## 4. Sáu quyết định, mỗi cái có số
| # | Quyết định | Vì sao (số đo) | Kết quả |
|---|---|---|---|
| 1 | Viết GEMV riêng thay cuBLAS cho batch nhỏ (ADR-0002) | cuBLAS fp16 M ≥ 2 chậm 33× (HMMA trên TU117) | GEMV 93–99% trần, continuous batching 1,02× → 3,46× |
| 2 | Paged KV block 16 + preempt bằng recompute (ADR-0003) | PCIe x8 laptop chậm hơn tính lại prompt ngắn | lãng phí ≤ 10%, 0 rò block sau 1 000 lần ngắt |
| 3 | GEMM HFMA2 tự viết cho prefill (ADR-0004/0005) | v4 double buffering **âm**; v5 HFMA2 92–102% trần | prefill 512 token 1 189 → 168 ms; TTFT p99 1,94 → 0,20 s |
| 4 | Attention tự viết đọc thẳng block table + fusion | bản gom KV chậm 85×; 788 kernel/bước | MBU decode 83%; 237 kernel/bước |
| 5 | Giữ CUDA, không chuyển Triton (ADR-0006) | Triton decode attention chậm 3,7× (tl.dot trên sm_75) | — |
| 6 | INT4 group 128 + lop3, R = 4 hàng/warp, AWQ (ADR-0007) | bản đầu 43% trần: nghẹt nạp x, không phải DRAM | 90,4% trần; 3B INT4 trong 1,56 GB, 84 tok/s |

## 5. Kết quả (đo lại ở cổng, GTX 1650)
- Decode B = 1 fp16: **6,3–6,4 ms/token = 83% trần băng thông** (trần lý thuyết 5,27 ms).
- Continuous batching: **687,8 tok/s = 4,57×** tuần tự (bão hoà vì batch 32 đã chạm điểm gãy 34 của chip).
- HTTP 4 req/s: **TTFT p99 0,086–0,108 s**, TPOT p99 13–15 ms.
- Độ đúng: **16/16** prompt trùng HF transformers từng token; 900+ test.
- So với llama.cpp / Ollama / vLLM cùng model fp16, cùng tải: ở 4 req/s **291 tok/s** vs 70–173; TTFT p99 0,086 s vs 1,5–54 s. **Thua** về VRAM (3,4 vs 1,1–1,9 GB) và độ phủ. Lý do thắng gần như hoàn toàn là chip lệch chuẩn: các engine kia tin cc 7.5 = có Tensor Core.

## 6. Điều không thành (kết quả âm, ghi đủ)
- Softmax online chậm hơn 3 lượt; GEMM double buffering = 0 lợi; split-K cho ma trận nhỏ = 0 lợi.
- CUDA Graph chỉ −18% (mục tiêu −30%); sau fusion phần riêng của graph còn −4%.
- Decode attention 56% trần (mục tiêu 60%).
- Speculative decoding 1,21× (mục tiêu 1,3×): nháp quá đắt (c = 0,27), tỷ lệ nhận 0,61.
- Chồng chuẩn bị bước kế với GPU: không làm — trần lợi ích ≤ 2% vì GPU bận 98%.
- Tensor Core trên chip này: đúng nhưng chậm 10× — không dùng được.
- Multi-GPU: chỉ mô phỏng bằng tiến trình CPU (khớp số với bản 1 tiến trình), không có NCCL thật.

## 7. Vận hành
Cắm vào AIP-01 gateway qua adapter `mini_engine`: quá tải → 429 → gateway fallback trước byte đầu (40/40 ok); engine bị SIGKILL giữa stream → gateway báo `stream_interrupted` thay vì lặng lẽ đổi model. Tiêm lỗi: prompt quá dài → 400 tức thì; 64 prompt ~3 700 token đồng thời → 64/64 xong, KV về 0; client chậm không kéo client khác. Soak và throttle nhiệt: [guide khối 22](guide/khoi-22-van-hanh.md), [RUNBOOK](RUNBOOK.md).

## 8. Nếu làm lại
1. Scheduler một biến `num_computed_tokens` như vLLM v1 — chunked prefill, prefix cache, speculative thành một vòng lặp (ADR-0009).
2. Cấp KV theo nhu cầu thay vì pool cố định 2,4 GB.
3. Lập lịch bất đồng bộ (chồng bước kế) ngay từ đầu — trên GPU nhanh hơn, host sẽ là cổ chai.
4. Đo trên một GPU có Tensor Core sớm (một giờ thuê) để không tối ưu quá khớp cho một chip lệch chuẩn.

## 9. Tôi học được gì
Hiệu năng inference là **byte và thứ tự**: đọc ít byte (lượng tử), dùng mỗi byte cho nhiều người (batch), đừng để một việc dài chặn việc ngắn (chunked prefill, admission control). Và: **đo phần cứng của chính mình trước khi tin bất kỳ thư viện nào.**
