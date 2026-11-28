# Hướng dẫn theo khối

Mỗi khối có một bài hướng dẫn viết ngay sau khi làm xong: đã xây gì, cơ chế chính xác (có trỏ `file:dòng`), vì sao không làm đơn giản hơn, số đo thật kèm lệnh tái tạo, bẫy đã gặp, bài tập tự làm lại, câu hỏi phỏng vấn.

Cấu trúc mỗi khái niệm: **Hình dung** (ví von) → **Cơ chế** (công thức, code) → **Vì sao không làm đơn giản hơn** → **Kiểm chứng** (lệnh và số đo).

| Khối | Tuần | Bài | Trạng thái |
|---|---|---|---|
| 1 (E) | 1–2 | [Qwen2 và forward pass](khoi-01-qwen2-forward.md) | Xong |
| 2 (C) | 3–4 | [GPU từ bên trong: toolkit, microbenchmark, roofline](khoi-02-gpu-tu-ben-trong.md) | Xong |
| 3 (E) | 5–6 | [KV cache, sampling, tokenizer an toàn, bộ tải open-loop, BASELINE](khoi-03-kv-cache-sampling-do-dac.md) | Xong |
| 4 (C) | 7–8 | [Reduction, warp shuffle, softmax, RMSNorm, PyTorch extension](khoi-04-reduction-softmax-rmsnorm.md) | Xong |
| 5 (E) | 9–10 | [Paged KV, continuous batching, preemption, lỗi #3](khoi-05-paged-kv-continuous-batching.md) | Một phần (≥3× chưa đạt, có giải thích) |
| 6 (C) | 11–12 | [GEMV fp16: coalescing, vector load, split-K, GEMV dày](khoi-06-gemv.md) | Xong |
| cổng | 13 | [Cổng Q1: GEMV vào decode, giải thích từng ms](tuan-13-cong-q1.md) | Xong (tự phỏng vấn: cho người làm) |
| 7 (E) | 14–15 | [Server OpenAI, huỷ, 429, Prometheus/Grafana/Jaeger](khoi-07-server-quan-sat.md) | Xong |
| 8 (C) | 16–17 | [GEMM: tiled → register tiling → vector → double buffer → HFMA2](khoi-08-gemm.md) | Xong (mục tiêu hiệu chỉnh, ADR-0004) |
| 9 (E) | 18–19 | [GEMM vào prefill, Nsight Systems, CUDA Graphs](khoi-09-gemm-prefill-cuda-graphs.md) | Một phần (−30% decode chưa đạt: −18%) |
| 10 (C) | 20–21 | [Attention: prefill kiểu FlashAttention, decode paged + split-K](khoi-10-attention.md) | Một phần (decode 56% < 60%) |
| 11 (E) | 22–23 | [Attention tự viết vào engine, fusion](khoi-11-attention-vao-engine-fusion.md) | Xong |
| 12 (C) | 24–25 | [Triton để so sánh](khoi-12-triton.md) | Xong |
| cổng | 26 | [Cổng Q2: đo lại, % trần mọi kernel](tuan-26-cong-q2.md) | Xong (tự phỏng vấn: cho người làm) |
| 13 (C) | 27–28 | [Kernel lượng tử hoá INT8 / INT4](khoi-13-kernel-luong-tu.md) | Xong |
| 14 (E) | 29–30 | [Model lượng tử hoá: perplexity, AWQ, 3B trong 4 GB](khoi-14-model-luong-tu.md) | Xong |
| 15 (C) | 31–32 | [Sampling trên GPU, điểm đồng bộ, pinned memory](khoi-15-sampling-gpu.md) | Xong (chồng stream: chưa) |
| 16 (E) | 33–34 | [Prefix cache radix tree, chunked prefill, chính sách lập lịch](khoi-16-prefix-cache-chunked-scheduler.md) | Xong |
| 17 (C) | 35–36 | [Allocator, chi phí host, C++ cho đầu vào graph](khoi-17-allocator-host-overhead.md) | Xong (lợi ích nhỏ: GPU đã bận 98%) |
| 18 (E) | 37–38 | [Speculative decoding, structured output JSON](khoi-18-speculative-structured.md) | Một phần (1,21× / 1,29× decode < 1,3×; JSON 100%) |
| cổng | 39 | [Cổng Q3: đo lại, bài học](tuan-39-cong-q3.md) | Xong (tự phỏng vấn: cho người làm) |
| 19 (C) | 40–41 | [Tensor Core: fragment, ldmatrix, vì sao GTX 1650 không dùng được](khoi-19-tensor-core.md) | Một phần (phần cloud NOT DONE) |
| 20 (E) | 42–43 | [So sánh công bằng với llama.cpp/Ollama/vLLM, đọc mã của họ](khoi-20-so-sanh-cong-bang.md) | Xong (thua về VRAM, độ phủ) |
| 21 (C) | 44–45 | [Nhiều GPU: ring/tree all-reduce, tensor parallel MÔ PHỎNG](khoi-21-nhieu-gpu.md) | Một phần (2 GPU thật NOT DONE) |
| 22 (E) | 46–47 | [Vận hành: AIP-01 gateway, soak 8 giờ, nhiệt, tiêm lỗi, RUNBOOK](khoi-22-van-hanh.md) | Xong |
| 23 | 48–49 | [Viết: case study, GIAI-THICH, bài chủ đề](khoi-23-viet.md) | Xong |
| 24 | 50–51 | [Luyện phỏng vấn: bài kernel bấm giờ, system design](khoi-24-luyen-phong-van.md) | Một phần (bấm giờ: của người làm) |
| cổng | 52 | [Cổng cuối v1.0](tuan-52-cong-cuoi.md) | Xong (tự phỏng vấn, drills: cho người làm) |
