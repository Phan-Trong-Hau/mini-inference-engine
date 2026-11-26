# Mini Inference Engine: kế hoạch 12 tháng

Tự viết một inference server LLM nhỏ từ đầu. Nó có KV cache, paged attention, continuous batching, kernel Triton, lượng tử hoá, prefix cache, speculative decoding và API tương thích OpenAI. Engine cắm vào **AIP-01 LLM Gateway** như một nhà cung cấp mới.

Giả định: 1 người, 12–15 giờ/tuần, 52 tuần.
Máy: GTX 1650 4 GB (Turing sm_75: **không bf16, không FlashAttention-2**), 15 GB RAM.
Model: Qwen2.5-0.5B và 1.5B-Instruct, chạy fp16.

## 1. Đích đến

- **Đúng:** greedy ra token giống hệt HF transformers.
- **Nhanh, có giải thích:** mỗi tối ưu có số đo trước/sau và lý do theo roofline (bị giới hạn bởi băng thông hay sức tính).
- **Phục vụ được:** nhiều request đồng thời, streaming, huỷ khi client ngắt, có metrics.
- **Trung thực:** so với llama.cpp và Ollama trên cùng máy, nói rõ chỗ thua.

**Ngoài phạm vi:** nhiều GPU, FP8, model ≥7B trên GPU, huấn luyện. Phần cần GPU lớn hơn sẽ ghi NOT DONE nếu chưa thuê cloud.

### Nguyên tắc
- Đúng trước, nhanh sau. Mọi tối ưu chạy lại bộ test khớp token.
- Tải open-loop (thời điểm đến Poisson cố định theo seed) để p99 không bị làm đẹp bởi coordinated omission.
- Mỗi số đo ghi kèm commit, model, dtype, batch, độ dài prompt/output, nhiệt độ và xung GPU.
- Tự viết trước, so với thư viện sau.
- Kết quả âm vẫn công bố.

## 2. Mục tiêu đo được (hiệu chỉnh sau mốc tuần 6)

| Nhóm | Mục tiêu |
|---|---|
| Đúng | 100% token khớp HF (greedy, fp32 CPU); fp16 GPU ≥99% trên 200 prompt |
| Thông lượng | Continuous batching ≥3× tokens/s so với tuần tự, p99 TPOT ≤100 ms (0.5B) |
| Bộ nhớ | Paged KV lãng phí ≤10% so với cấp phát theo max_len |
| Kernel | Decode attention tự viết ≥60% băng thông bộ nhớ đỉnh đo được |
| CUDA Graphs | Giảm ≥30% thời gian một bước decode ở batch 1 |
| Lượng tử hoá | INT8 perplexity tăng ≤2%; INT4 cho phép chạy 3B trong 4 GB |
| Prefix cache | TTFT giảm ≥50% khi prompt chung ≥80% |
| Speculative | Tăng tốc ≥1,3× cho 1.5B với nháp 0.5B, đầu ra giữ nguyên phân phối |
| Tích hợp | Gateway AIP-01 gọi được, có fallback khi engine quá tải |

## 3. Lộ trình 52 tuần

### Quý 1: Engine chạy đúng (tuần 1–13)

| Tuần | Xây | Nghiệm thu | Đào sâu |
|---|---|---|---|
| 1 | Đọc kiến trúc Qwen2 (GQA, RoPE, SwiGLU, RMSNorm); nạp safetensors | Shape khớp config | Transformer decoder |
| 2 | Forward pass PyTorch thuần | Logits khớp HF (fp32, atol 1e-4) | Attention, causal mask |
| 3 | KV cache liền mạch; prefill và decode tách biệt | Token khớp; đo tăng tốc | Prefill compute-bound, decode memory-bound |
| 4 | Sampling: greedy, temperature, top-k, top-p, seed, stop | Kiểm phân phối bằng thống kê | Sampling |
| 5 | Bộ tải open-loop; TTFT, TPOT, ITL, queue time | Tái lập theo seed | Coordinated omission |
| 6 | Mốc: tuần tự và batch tĩnh (padding) | BASELINE.md | Little's law |
| 7 | Paged KV: block pool, block table, cấp phát/giải phóng | Khớp token; đo lãng phí | Phân mảnh bộ nhớ |
| 8 | Attention đọc KV qua block table (PyTorch) | Khớp bản liền mạch | Gather |
| 9 | Continuous batching: scheduler từng bước | ≥3× tokens/s, không đói request | Iteration-level scheduling |
| 10 | Preemption (recompute) khi hết block; admission control | Không OOM khi quá tải | Backpressure |
| 11 | Server OpenAI-compatible, SSE, huỷ khi client ngắt | curl + client OpenAI chạy | Async serving |
| 12 | Metrics Prometheus, trace từng request | Thấy rõ queue / prefill / decode | Observability |
| 13 | v0.1, ADR, đo lại | Cổng Q1 | |

**Cổng Q1:** giải thích được từng ms của một request.

### Quý 2: Hiểu GPU và viết kernel (tuần 14–26)

| Tuần | Xây | Nghiệm thu | Đào sâu |
|---|---|---|---|
| 14 | torch.profiler + Nsight Systems trên một bước decode | % thời gian theo op, khoảng trống launch | Kernel launch overhead |
| 15 | Đo băng thông và FLOPS fp16 đỉnh thực tế | Roofline của máy | Roofline model |
| 16 | Kernel Triton: RMSNorm, RoPE, SwiGLU fused | Khớp số; nhanh hơn eager | Triton, fusion |
| 17 | Triton decode attention trên paged KV (GQA) | ≥60% băng thông đỉnh | Coalescing, occupancy |
| 18 | Prefill attention tiled + online softmax | Khớp; đo theo độ dài | Ý tưởng FlashAttention |
| 19 | Học CUDA C++ cơ bản; viết lại 1 kernel bằng CUDA để so | So với bản Triton | Warp, shared memory |
| 20 | CUDA Graphs cho decode (bucket theo batch) | Giảm ≥30% ở batch 1 | Static shapes |
| 21 | Sampling trên GPU, tránh đồng bộ CPU | Hết điểm sync trong timeline | Host-device sync |
| 22 | Tokenizer/detokenize song song; tách CPU khỏi đường nóng | Profile CPU | Pipeline |
| 23–24 | Tối ưu theo profile còn lại | Bảng trước/sau | |
| 25 | PERF.md giữa kỳ | | |
| 26 | v0.2 | Cổng Q2 | |

**Cổng Q2:** với mỗi kernel, nói được nó đạt bao nhiêu % trần roofline và vì sao.

### Quý 3: Lượng tử hoá và thuật toán phục vụ (tuần 27–39)

| Tuần | Xây | Nghiệm thu | Đào sâu |
|---|---|---|---|
| 27 | Bộ đo chất lượng: perplexity (wikitext), eval nhỏ | Tái lập | Đo chất lượng |
| 28 | INT8 weight-only per-channel | Perplexity + tốc độ | Quantization |
| 29 | INT4 group-wise + kernel dequant-GEMV Triton | Bảng chất lượng/tốc độ | Bit packing |
| 30 | Ý tưởng AWQ/GPTQ (bản đơn giản) | So với round-to-nearest | Calibration |
| 31 | KV cache INT8 | Dung lượng / chất lượng | |
| 32 | Chạy Qwen 3B/4B INT4 trong 4 GB | Chạy được hoặc ghi rõ lý do không | |
| 33 | Prefix caching (hash block, LRU) | TTFT giảm ≥50% | Radix tree |
| 34 | Chunked prefill | p99 TPOT ổn khi có prompt dài | Prefill/decode interference |
| 35–36 | Speculative decoding (0.5B nháp → 1.5B) | Tỷ lệ chấp nhận, tăng tốc, giữ phân phối | Rejection sampling |
| 37 | Structured output (JSON grammar) bằng logit mask | JSON hợp lệ 100% | Constrained decoding |
| 38 | Chính sách scheduler: FCFS, ưu tiên, công bằng | Đo p99 theo lớp | Scheduling |
| 39 | v0.3 | Cổng Q3 | |

### Quý 4: So sánh, tích hợp, hoàn thiện (tuần 40–52)

| Tuần | Xây | Nghiệm thu | Đào sâu |
|---|---|---|---|
| 40–41 | So với llama.cpp, Ollama (cùng model, quant, máy) | PERF.md công bằng | Benchmark methodology |
| 42 | Đọc mã vLLM/SGLang phần scheduler và paged attention, ghi khác biệt | ADR | |
| 43 | Adapter trong AIP-01 Gateway cho engine | Gateway gọi được | |
| 44 | Gateway fallback khi engine quá tải (429 + Retry-After) | Game day | Load shedding |
| 45 | Soak test dài, kiểm rò bộ nhớ GPU | Bộ nhớ phẳng | |
| 46 | Thermal throttle: đo và ghi ảnh hưởng | Báo cáo | |
| 47 | (Cloud, nếu thuê) chạy trên GPU lớn, so tỷ lệ | Hoặc NOT DONE | Scaling |
| 48–49 | Case study, GIAI-THICH.md | | |
| 50–51 | Phỏng vấn thử, sửa điểm yếu | | |
| 52 | v1.0 | Cổng cuối | |

## 4. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| 4 GB VRAM | ≤1.5B fp16; INT4 cho 3B; lớn hơn → cloud hoặc NOT DONE |
| Turing không bf16/FA2 | fp16 + kernel tự viết; ADR ghi rõ |
| fp16 tràn số trong attention | Tích luỹ fp32, test riêng |
| GPU laptop throttle nhiệt | Ghi nhiệt và xung mỗi lần đo |
| Triton trên sm_75 thiếu tính năng | Fallback PyTorch; ghi lại |
