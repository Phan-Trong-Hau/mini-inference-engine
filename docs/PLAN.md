# Mini Inference Engine: kế hoạch 12 tháng

Bản thiết kế đã duyệt: [superpowers/specs/2026-11-26-mini-inference-engine-design.md](superpowers/specs/2026-11-26-mini-inference-engine-design.md).
Từng buổi: [Q1](weeks/Q1.md) · [Q2](weeks/Q2.md) · [Q3](weeks/Q3.md) · [Q4](weeks/Q4.md).
Xem thêm: [SPEC](SPEC.md) · [ARCHITECTURE](ARCHITECTURE.md) · [BENCHMARK](BENCHMARK.md) · [READING](READING.md) · [STATUS](STATUS.md).

## 1. Đích đến

Mục tiêu nghề nghiệp: **AI Systems Engineer**, hiểu GPU tận gốc.

Sản phẩm: inference server LLM tự viết cho Qwen2.5, API tương thích OpenAI. Kernel **CUDA C++ tự viết** nằm trên đường nóng. Mọi tối ưu đều có số đo và lời giải thích. Server cắm được vào AIP-01 Gateway.

Giả định: 1 người, 12–15 giờ/tuần, 4 buổi × ~3 giờ, 52 tuần. Laptop GTX 1650 4 GB (Turing sm_75), chi phí 0 đồng. Cloud là tuỳ chọn.

## 2. Cách học: hai mạch xen kẽ theo khối 2 tuần

- **Khối C (CUDA):** học một chủ đề GPU, tự viết kernel trong `csrc/`, test với PyTorch, profile bằng Nsight Compute, ghi % trần roofline.
- **Khối E (engine):** xây tính năng engine và **cắm kernel của khối C trước đó vào**, đo trong tải thật, ghi PERF.md.
- **Tuần cổng** (13, 26, 39, 52): tích hợp, đo lại toàn bộ, ADR, tự phỏng vấn, tag.

### Quy tắc
1. Đúng trước, nhanh sau. Mỗi kernel có test so với PyTorch; mỗi thay đổi engine giữ test khớp token.
2. Profile trước khi tối ưu. Không đoán.
3. Mỗi tối ưu: một commit, một dòng PERF.md (trước, sau, vì sao, lệnh tái tạo, nhiệt độ và xung GPU).
4. Lõi tự viết. Cấm flash-attn, xformers, bitsandbytes, kernel chép sẵn, mã vLLM. Đọc để học thì được.
5. Bản code nháp hiện có là tài liệu tham khảo. Phần nào giải thích lại được và tự viết lại chỗ chưa hiểu thì mới tính là xong.
6. Phần không chạy thật được ghi NOT DONE kèm lý do.

### Mỗi tuần
30% đọc, 50% tự code, 20% đo và viết. Cuối tuần cập nhật STATUS.md.

## 3. Mục tiêu đo được (hiệu chỉnh ở tuần 6 và tuần 13)

| Nhóm | Mục tiêu |
|---|---|
| Hiểu phần cứng | Roofline của máy từ microbenchmark tự viết: băng thông DRAM, L2, shared; FLOPS fp32/fp16; độ trễ từng tầng |
| Kernel cơ bản | Reduction, softmax ≥80% băng thông DRAM đo được |
| GEMV (decode) | ≥75% băng thông DRAM; nhanh hơn hoặc ngang cuBLAS ở batch 1 |
| GEMM (prefill) | ~~≥70% tốc độ cuBLAS fp16~~ → ≥70% trần FFMA đo được ở shape lớn và ≥ cuBLAS fp32 (hiệu chỉnh khối 8, ADR-0004) |
| Attention | Paged decode attention ≥60% băng thông đỉnh; prefill không tạo ma trận n×n |
| Engine | Token khớp HF; continuous batching ≥3× tuần tự; p99 TPOT ≤100 ms (0.5B) |
| CUDA Graphs | Giảm ≥30% thời gian bước decode ở batch 1 |
| Speculative (Q3) | ≥ 1,3× cho 1.5B — **chưa đạt ở cổng Q3 (1,21×; decode 1,29×)**: không hạ mục tiêu; ghi chú hiệu chỉnh: trên máy 4 GB cặp duy nhất vừa là 1.5B INT8 / 0.5B INT4, nháp đắt (c = 0,27) |
| Lượng tử hoá | INT8 perplexity tăng ≤2%; Qwen 3B INT4 chạy trong 4 GB (đạt khối 14: −0,2%; 3B INT4 1 564 MiB, 84 tok/s) |
| Phục vụ | 429 khi quá tải, không OOM; soak 8 giờ bộ nhớ phẳng |
| Phỏng vấn | Viết lại không nhìn tài liệu: reduction, softmax, GEMV, GEMM tiled trong 45 phút mỗi bài |

### Hiệu chỉnh tuần 6 (từ [BASELINE.md](BASELINE.md))
- Trần decode batch 1 đo được: 5,27 ms/token (188,5 GB/s). Hiện đạt 19 ms (MBU 28%), phần lớn là chi phí host.
- cuBLAS fp16 với M ≥ 2 trên GTX 1650 chậm 33× so với M = 1 (đường HMMA không có Tensor Core thật). Mục tiêu “continuous batching ≥3× tuần tự” giữ nguyên nhưng **chỉ đạt được khi decode batch không đi qua cuBLAS fp16** (dùng linear fp32 cho batch > 1, hoặc GEMV dày tự viết ở khối 6). GEMV khối 6 thêm mục tiêu: batch 2–8 nhanh hơn cuBLAS fp16.

### Hiệu chỉnh khối 8 (từ `results/gemm.json`, [ADR-0004](adr/0004-hieu-chinh-muc-tieu-gemm.md))
- cuBLAS fp16 trên TU117 chỉ đạt 310–345 GFLOP/s (10% trần FFMA) ở mọi shape prefill: “≥70% cuBLAS fp16” được thoả ngay bởi bản tile ngây thơ, không đo gì. cuBLAS fp32 (SGEMM) đạt ~1 500 GFLOP/s (48%).
- Mục tiêu mới: ≥70% trần FFMA (≥2 209 GFLOP/s) ở M ≥ 512, và không thua cuBLAS fp32 ở shape N ≥ 896. Kết quả: v3 72–75% (đạt), v5 HFMA2 92–102%; shape hẹp (M ≤ 256, N = 896; k/v N = 128) chưa đạt.

## 4. Lộ trình

### Quý 1: Nền móng (tuần 1–13)

| Khối | Tuần | Mạch | Xây | Nghiệm thu |
|---|---|---|---|---|
| 1 | 1–2 | E | Kiến trúc Qwen2, forward thuần PyTorch | Logits khớp HF |
| 2 | 3–4 | C | Cài toolkit; thread/warp/SM; microbenchmark bộ nhớ và FLOPS | Roofline của máy |
| 3 | 5–6 | E | KV cache, sampling, tokenizer an toàn, bộ tải open-loop, BASELINE | Khớp token; BASELINE.md |
| 4 | 7–8 | C | Reduction, warp shuffle, softmax, RMSNorm; PyTorch extension | ≥80% băng thông |
| 5 | 9–10 | E | Paged KV, continuous batching, preemption; cắm RMSNorm | ≥3× tuần tự |
| 6 | 11–12 | C | GEMV fp16: coalescing, half2, vector load, split-K | ≥75% băng thông |
| cổng | 13 | | GEMV vào decode; v0.1 | Giải thích từng ms của một request |

### Quý 2: Kernel trên đường nóng (tuần 14–26)

| Khối | Tuần | Mạch | Xây | Nghiệm thu |
|---|---|---|---|---|
| 7 | 14–15 | E | Server OpenAI, SSE, huỷ, 429; Prometheus, Grafana, Jaeger | Client OpenAI chạy; dashboard |
| 8 | 16–17 | C | GEMM: ngây thơ → tiled → register tiling → vector hoá → double buffering; đọc SASS | ≥70% cuBLAS |
| 9 | 18–19 | E | GEMM vào prefill; Nsight Systems; CUDA Graphs | −30% bước decode |
| 10 | 20–21 | C | Attention online softmax (prefill); paged decode attention, split-K | ≥60% băng thông |
| 11 | 22–23 | E | Attention vào engine, bỏ gom K/V; fused RoPE + ghi KV | MBU, TPOT giảm |
| 12 | 24–25 | C | Triton: viết lại 2–3 kernel, so với CUDA | Bảng so sánh |
| cổng | 26 | | v0.2 | % trần roofline của từng kernel |

### Quý 3: Lượng tử hoá và thuật toán phục vụ (tuần 27–39)

| Khối | Tuần | Mạch | Xây | Nghiệm thu |
|---|---|---|---|---|
| 13 | 27–28 | C | INT8/INT4: đóng gói bit, dequant-GEMV, lop3 | Khớp; băng thông hiệu dụng |
| 14 | 29–30 | E | Trọng số lượng tử hoá, perplexity; 3B INT4 | Bảng chất lượng/tốc độ |
| 15 | 31–32 | C | Top-k/top-p trên GPU, stream, pinned memory, bỏ sync | Hết điểm sync trong timeline |
| 16 | 33–34 | E | Prefix cache (radix tree), chunked prefill, chính sách scheduler | TTFT −50% khi trùng prefix |
| 17 | 35–36 | C | Caching allocator, nhiều stream, dựng batch bằng C++ | Overhead host giảm |
| 18 | 37–38 | E | Speculative decoding, structured output JSON | ≥1,3× cho 1.5B; JSON hợp lệ 100% |
| cổng | 39 | | v0.3 | |

### Quý 4: Mở rộng, so sánh, sẵn sàng đi làm (tuần 40–52)

| Khối | Tuần | Mạch | Xây | Nghiệm thu |
|---|---|---|---|---|
| 19 | 40–41 | C | Tensor Core: mma, ldmatrix, đọc FlashAttention-2 (cloud tuỳ chọn) | Ghi chú + kernel nếu có cloud |
| 20 | 42–43 | E | So với llama.cpp, Ollama, vLLM; đọc mã scheduler | PERF.md công bằng |
| 21 | 44–45 | C | Ring/tree all-reduce, tensor parallel; mô phỏng nhiều tiến trình (cloud tuỳ chọn) | Đúng số; mô hình chi phí |
| 22 | 46–47 | E | Cắm vào AIP-01 Gateway; soak 8 giờ; thermal; tiêm lỗi | Fallback chạy; bộ nhớ phẳng |
| 23 | 48–49 | | Case study, GIAI-THICH.md, bài viết | |
| 24 | 50–51 | | Luyện phỏng vấn: kernel bấm giờ, system design | 4 bài ≤45 phút |
| cổng | 52 | | v1.0 | |

## 5. Rủi ro

| Rủi ro | Xử lý |
|---|---|
| 4 GB VRAM | 0.5B chính, 1.5B phụ, 3B chỉ với INT4 |
| Không Tensor Core kiểu Ampere, không bf16 | Kernel fp16/fp32 thường; Tensor Core học lý thuyết hoặc cloud |
| CUDA Toolkit lệch phiên bản PyTorch | Cài toolkit cùng major với `torch.version.cuda`; ghi ADR |
| GPU laptop throttle nhiệt | Ghi nhiệt và xung mỗi lần đo; đo sau khi nghỉ máy; khoá xung nếu được |
| Kernel nhanh trong microbenchmark nhưng chậm trong engine | Luôn đo lại trong engine ở khối E kế tiếp |
| Trễ tiến độ | Mỗi khối có phần “tối thiểu” và “mở rộng”; bỏ phần mở rộng trước |
