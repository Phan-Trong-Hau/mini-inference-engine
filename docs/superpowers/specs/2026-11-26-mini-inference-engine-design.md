# Thiết kế: Mini Inference Engine (12 tháng, hướng AI Systems Engineer)

Ngày: 2026-11-26. Trạng thái: đã duyệt 2026-11-26.

## 1. Mục đích và lý do

Người làm muốn **đi làm AI Systems Engineer** và **hiểu GPU tận gốc**. Dự án là bằng chứng chính trong portfolio. Nó cũng là con đường học: mỗi kiến thức GPU được tự viết thành kernel, đưa vào một inference engine LLM thật và đo trong tải thật.

Sản phẩm cuối: inference server LLM tự viết (Qwen2.5, API tương thích OpenAI). Kernel CUDA C++ tự viết nằm trên đường nóng, có số đo và lời giải thích cho mọi tối ưu. Server cắm được vào AIP-01 LLM Gateway.

## 2. Mục tiêu

1. **Hiểu GPU tận gốc**, đo được bằng việc tự làm:
   - mô tả kiến trúc bộ nhớ của chính máy mình bằng microbenchmark;
   - viết từ đầu, không nhìn tài liệu, các kernel reduction, softmax, GEMV, GEMM tiled, attention online-softmax;
   - giải thích mỗi kernel đạt bao nhiêu % trần roofline và vì sao, bằng Nsight Compute.
2. **Engine đúng và phục vụ được:**
   - greedy ra token khớp HF transformers;
   - paged KV, continuous batching, preemption, streaming, huỷ, 429 khi quá tải.
3. **Tối ưu có bằng chứng:** mỗi tối ưu một dòng trong PERF.md (trước, sau, vì sao, lệnh tái tạo).
4. **Sẵn sàng phỏng vấn:** case study, GIAI-THICH.md, bộ bài luyện viết kernel có bấm giờ.

## 3. Không làm (non-goals)

- Hỗ trợ nhiều kiến trúc model (chỉ Qwen2), LoRA, vision, tool calling.
- Chạy thật nhiều GPU hoặc Tensor Core trên laptop. Hai phần này là tuỳ chọn cloud (mục 6).
- Cạnh tranh tốc độ với vLLM/TensorRT-LLM. So sánh để hiểu, không để thắng.

## 4. Phản mục tiêu (làm thế này là thất bại dù code chạy)

- Dùng thư viện cho phần lõi: flash-attn, xformers, bitsandbytes, Triton kernel copy sẵn, hay chép mã vLLM. Đọc để học thì được; code thì tự viết.
- Báo tăng tốc mà test khớp token không qua.
- Số đo không có lệnh tái tạo, thông tin máy, nhiệt độ và xung GPU.
- Đo closed-loop rồi gọi là p99.
- Tích luỹ kernel rời rạc mà không cái nào nằm trong engine.
- Đánh dấu “xong” cho phần chưa chạy thật. Phần không chạy được ghi NOT DONE kèm lý do.

## 5. Ràng buộc

| Mục | Giá trị |
|---|---|
| Thời gian | 1 người, 12–15 giờ/tuần, 52 tuần, 4 buổi/tuần |
| Phần cứng | Laptop GTX 1650 4 GB (Turing sm_75: không Tensor Core kiểu mma fp16 dùng được rộng như Ampere, không bf16, không FA2), 15 GB RAM, Pop!_OS 24.04 |
| Ngân sách | 0 đồng. Cloud là tuỳ chọn (~20–40 USD nếu có) |
| Kỹ năng sẵn có | Đã học C/C++; Python tốt (hai dự án trước) |
| Model | Qwen2.5-0.5B-Instruct (chính), 1.5B (phụ), 3B INT4 (thử) |
| Phần mềm | PyTorch 2.x (đã cài, CUDA 13.2 runtime), cần cài CUDA Toolkit (nvcc) khớp phiên bản |

## 6. Các hướng đã cân nhắc

| Hướng | Nội dung | Được | Mất |
|---|---|---|---|
| A. Engine trước | Q1 engine PyTorch, Q2 mới vào CUDA | Sớm có sản phẩm | 3 tháng không chạm GPU tận gốc; kernel học muộn |
| B. GPU trước | Q1 chỉ CUDA, Q2 mới dựng engine | Nền GPU chắc | 3 tháng không demo được; kernel không được thử trong tải thật |
| **C. Xen kẽ khối 2 tuần (đã chọn)** | Luân phiên 2 tuần CUDA, 2 tuần engine; kernel học xong cắm ngay vào engine | Mỗi kiến thức có chỗ dùng thật và số đo; Q2 đã có demo | Giữ hai mạch song song; giảm chi phí chuyển ngữ cảnh bằng khối 2 tuần |

Người làm chọn **C**.

**Cloud tuỳ chọn:** 2 khối (Tensor Core/mma, nhiều GPU) có phần thực hành trên GPU thuê. Không thuê thì làm phần lý thuyết, đọc mã, và phần mô phỏng được trên laptop; ghi NOT DONE cho phần chạy thật.

## 7. Đã quyết định

- **CUDA C++ là trục chính, Triton là phụ.** Kernel viết bằng CUDA C++, gắn vào Python qua PyTorch C++/CUDA extension. Triton học ở một khối riêng để so sánh.
- **Lõi tự viết; công cụ đo dùng chuẩn công nghiệp:**
  - Nsight Compute và Nsight Systems, PyTorch Profiler, Perfetto, py-spy;
  - Prometheus, Grafana và nvidia_gpu_exporter (chạy Docker);
  - OpenTelemetry và Jaeger;
  - script `benchmark_serving` của vLLM để đối chiếu bộ tải.
- **So sánh với** llama.cpp, Ollama, và vLLM nếu vừa 4 GB.
- **Bản code nháp hiện có** (forward Qwen2, paged KV, scheduler, 15 test qua trên CPU) được coi là tài liệu tham khảo. Mỗi phần chỉ tính “xong” khi người làm đọc lại, giải thích được và tự viết lại chỗ chưa hiểu, trong khối tương ứng.
- **3 lỗi bảo mật đã biết trong bản nháp** phải sửa trong khối tương ứng:
  - chèn token đặc biệt qua nội dung chat;
  - ID token không được kiểm tra;
  - scheduler kẹt khi một chuỗi đứng một mình không đủ block.

## 8. Lộ trình theo khối (E = engine, C = CUDA)

Mỗi quý kết thúc bằng một tuần cổng: tích hợp, đo lại, ADR, tag.

### Quý 1 (tuần 1–13)
| Khối | Tuần | Mạch | Nội dung | Cắm vào engine |
|---|---|---|---|---|
| 1 | 1–2 | E | Kiến trúc Qwen2, forward thuần PyTorch, khớp HF | – |
| 2 | 3–4 | C | Cài toolkit; mô hình thread/warp; microbenchmark DRAM, L2, shared, độ trễ (pointer chase), FLOPS đỉnh → roofline của máy | Trần lý thuyết cho decode |
| 3 | 5–6 | E | KV cache, sampling, tokenizer (sửa lỗi 1, 2), bộ tải open-loop, BASELINE | – |
| 4 | 7–8 | C | Reduction, warp shuffle, softmax, RMSNorm; Nsight Compute; PyTorch extension | RMSNorm, softmax |
| 5 | 9–10 | E | Paged KV, continuous batching, preemption (sửa lỗi 3) | Đo kernel khối 4 trong engine |
| 6 | 11–12 | C | GEMV fp16: coalescing, half2, vector load, split-K | Lớp Linear khi decode |
| cổng | 13 | | v0.1 | |

### Quý 2 (tuần 14–26)
| Khối | Tuần | Mạch | Nội dung | Cắm vào engine |
|---|---|---|---|---|
| 7 | 14–15 | E | Server OpenAI + SSE + huỷ + 429; Prometheus, Grafana, Jaeger | GEMV vào decode |
| 8 | 16–17 | C | GEMM: ngây thơ → tiled shared → register tiling → vector hoá → double buffering; đọc SASS; so cuBLAS | – |
| 9 | 18–19 | E | GEMM vào prefill; Nsight Systems một bước; CUDA Graphs | GEMM |
| 10 | 20–21 | C | Attention: online softmax tiled (ý tưởng FlashAttention) cho prefill; paged decode attention (flash-decoding/split-K) | – |
| 11 | 22–23 | E | Bỏ gom K/V; fused RoPE + ghi KV; đo MBU | Attention |
| 12 | 24–25 | C | Triton: viết lại 2–3 kernel, so với bản CUDA | Chọn bản tốt hơn |
| cổng | 26 | | v0.2 | |

### Quý 3 (tuần 27–39)
| Khối | Tuần | Mạch | Nội dung | Cắm vào engine |
|---|---|---|---|---|
| 13 | 27–28 | C | INT8/INT4: đóng gói bit, dequant trong GEMV, lop3 | – |
| 14 | 29–30 | E | Trọng số lượng tử hoá, đo perplexity; Qwen 3B INT4 trong 4 GB | Dequant-GEMV |
| 15 | 31–32 | C | Top-k/top-p trên GPU (radix select), stream, pinned memory, async copy; bỏ điểm đồng bộ CPU | Sampling trên GPU |
| 16 | 33–34 | E | Prefix cache (radix tree), chunked prefill, chính sách scheduler | – |
| 17 | 35–36 | C | Caching allocator, nhiều stream chồng lấp, giảm overhead host (dựng batch bằng C++) | Vòng bước nhanh hơn |
| 18 | 37–38 | E | Speculative decoding (0.5B → 1.5B), structured output JSON | – |
| cổng | 39 | | v0.3 | |

### Quý 4 (tuần 40–52)
| Khối | Tuần | Mạch | Nội dung | Cắm vào engine |
|---|---|---|---|---|
| 19 | 40–41 | C | Tensor Core: lý thuyết mma/ldmatrix, đọc FlashAttention-2; **cloud tuỳ chọn:** GEMM bằng mma | – |
| 20 | 42–43 | E | So sánh llama.cpp, Ollama, vLLM; đọc mã scheduler vLLM/SGLang; PERF.md | – |
| 21 | 44–45 | C | Nhiều GPU: ring/tree all-reduce, tensor parallel; mô phỏng nhiều tiến trình trên laptop; **cloud tuỳ chọn:** 2 GPU thật | – |
| 22 | 46–47 | E | Cắm vào AIP-01 Gateway, soak 8 giờ, thermal throttle, tiêm lỗi | – |
| 23 | 48–49 | – | Case study, GIAI-THICH.md, bài viết theo chủ đề | – |
| 24 | 50–51 | – | Luyện phỏng vấn: viết kernel bấm giờ, thiết kế hệ thống inference, sửa điểm yếu | – |
| cổng | 52 | | v1.0 | |

## 9. Tài liệu sẽ có trong repo

- PLAN.md (viết lại theo khối)
- weeks/Q1–Q4.md (từng buổi: nộp, nghiệm thu, bẫy)
- SPEC.md, ARCHITECTURE.md (đã có bản nháp, cập nhật theo thiết kế này)
- BENCHMARK.md (phương pháp đo)
- READING.md (tài liệu theo khối)
- adr/
- STATUS.md
- GIAI-THICH.md (viết dần, dễ hiểu cho người không chuyên mà vẫn đủ kỹ thuật)
- PERF.md (từ khối 4)

## 10. Để người làm tự quyết khi tới nơi

Cách đặt tên file, cấu trúc thư mục `csrc/`, ngưỡng test sai số fp16 cụ thể, chọn bộ prompt, dashboard Grafana cụ thể, có hay không viết blog công khai.
