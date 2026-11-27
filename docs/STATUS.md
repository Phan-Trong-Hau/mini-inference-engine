# Trạng thái

“Xong” = đã chạy lệnh ở cột bằng chứng, đạt nghiệm thu trong weeks/, và tự giải thích được.

## Hiện tại (2026-11-27): Quý 3 xong (v0.3), trừ phần dành cho người làm; speculative ≥ 1,3× chưa đạt

Hướng dẫn từng khối: [guide/README.md](guide/README.md).

## Bản nháp ban đầu (2026-11-26)

Docs và kế hoạch đã chốt. Có **bản code nháp** viết trước khi chốt kế hoạch (engine/, tests/, bench/throughput.py). Bản nháp là tài liệu tham khảo, chưa tính là xong khối nào.

| Phần nháp | Tình trạng |
|---|---|
| engine/model.py | Forward Qwen2 + AttnMeta; logits khớp HF (fp32 CPU) |
| engine/kv_cache.py, engine.py | Paged KV, scheduler continuous batching, preemption recompute |
| engine/sampling.py, tokenizer.py | Sampling, ChatML, giải mã tăng dần |
| tests/ | 15 test qua trên CPU (`uv run pytest`) |
| bench/throughput.py | Chưa chạy được: VRAM chỉ còn 9 MiB lúc thử (nghi Ollama giữ, chưa kiểm) |

## Lỗi đã biết trong bản nháp (từ rà soát bảo mật tự động)

| # | Lỗi | Hậu quả | Sửa ở |
|---|---|---|---|
| 1 (**đã sửa** khối 3) | `render_chat` nối chuỗi rồi encode, nên nội dung chứa `<|im_start|>` thành token đặc biệt thật | Người dùng giả vai system/assistant | Khối 3, tuần 5 |
| 2 (**đã sửa** khối 3) | `add_request` không kiểm ID token nằm trong `[0, vocab_size)` | ID sai làm lỗi CUDA, sập cả tiến trình phục vụ mọi người | Khối 3, tuần 5 |
| 3 (**đã sửa** khối 5) | Chuỗi đứng một mình cần nhiều block hơn pool bị preempt mãi; max_model_len không kẹp theo dung lượng KV | Scheduler kẹt vòng lặp vô hạn | Khối 5, tuần 10 |

## Theo tuần

| Tuần | Trạng thái | Bằng chứng | Còn thiếu |
|---|---|---|---|
| 1 | Xong (phần máy làm) | `uv run python -m tools.count_params` → lệch 0,000%; docs/notes/qwen2.md | **Cho người làm:** đọc “Attention Is All You Need” mục 3 + Illustrated Transformer, vẽ tay decoder block (buổi 1); tự viết lại theo bài tập guide khối 1 |
| 2 | Xong | `uv run pytest tests/test_correctness.py` → 9 passed; logits lệch ≤1,85e-5 trên 4 prompt; `uv run python -m tools.compare_layers` | **Cho người làm:** tự giải thích từng dòng engine/model.py (bài tập 1, 3) |
| 3 | Xong | ADR-0001; `build/bench/device_query`; `compute-sanitizer build/bench/vector_add 1000003` → 0 lỗi; SASS trong docs/notes/gpu-basics.md | **Cho người làm:** đọc PMPP ch. 1–5; tự trả lời “SM, warp scheduler, vì sao 32 luồng cùng lệnh” không nhìn ghi chú |
| 4 | Xong | `make -C csrc && uv run python -m bench.roofline` → DRAM 188,5 GB/s, L2 381, fp32 3 156 GFLOP/s, fp16x2 6 390; độ trễ L1/L2/DRAM 40/207/460 chu kỳ; docs/notes/roofline.md + .png | **Cho người làm:** đọc Jia et al. (Turing T4 microbenchmark), Williams “Roofline”; bài tập guide khối 2 |
| 5 | Xong | `uv run pytest tests/test_generation.py tests/test_tokenizer.py` (nocache = KV liền mạch = engine; chi-square top-k/top-p; injection; ID ngoài vocab); `uv run python -m bench.kv_scaling` → 128,7 s vs 4,83 s cho 256 token | Lỗi #1, #2 đã sửa kèm test. **Cho người làm:** bài tập guide khối 3 |
| 6 | Xong | `uv run python -m bench.loadgen --mode sequential/static ...` → docs/BASELINE.md: tuần tự 45,2 tok/s, TPOT 19 ms (MBU 28%); batch tĩnh 19,7 tok/s; GPU fp16 khớp HF 16/16 | Phát hiện cuBLAS fp16 M≥2 chậm 33× (không Tensor Core) → mục tiêu ≥3× của khối 5 phụ thuộc cách xử lý. **Cho người làm:** đọc Gil Tene “How NOT to Measure Latency” |
| 7 | Xong | `make -C csrc && build/bench/reduce` → v4 188,0 GB/s (99,7%); ncu trong docs/notes/reduction.md | **Cho người làm:** đọc Mark Harris “Optimizing Parallel Reduction”; viết lại reduction không nhìn (bài tập 1 guide khối 4) |
| 8 | Xong | `uv run pytest tests/test_kernels.py` (108 passed); `uv run python -m bench.bench_kernels` → RMSNorm 89,5–92,6%, softmax 3 lượt 83,6–89,6% ở shape lớn | Shape decode 1 hàng không đạt 80% (chặn bởi launch, 4,6 µs). Softmax online chậm hơn 3 lượt (ghi âm trong PERF.md). **Cho người làm:** đọc Milakov & Gimelshein |
| 9 | Xong | `uv run pytest tests/test_scheduler.py` (paged = liền mạch với block 1/3/16/64; double free từng block; lãng phí ≤10% với chuỗi ~130 token); RMSNorm trong engine 53,4 → 65,6 tok/s | Lãng phí 10,8% với chuỗi ~70 token (ghi rõ điều kiện). **Cho người làm:** đọc bài PagedAttention, vẽ block table |
| 10 | Một phần | Lỗi #3 sửa + test (`-k "lone or never or clamped or defensive"`); `bench.throughput` → CB **1,02×** tuần tự; loadgen continuous TTFT p99 0,76 s | **NOT DONE: N1 ≥3×** — chặn bởi cuBLAS fp16 M≥2 (HMMA không Tensor Core). Kế hoạch: GEMV dày khối 6 → đo lại ở cổng tuần 13. **Cho người làm:** đọc Orca |
| 11 | Xong | `uv run pytest tests/test_gemv.py` (113 passed, khớp F.linear); bảng v0/col-major/v1/v2 trong docs/notes/gemv.md | **Cho người làm:** viết lại GEMV warp/hàng không nhìn (bài tập 1 guide khối 6) |
| 12 | Xong | `uv run python -m bench.bench_gemv` → batch 1: gate/up 93,7%, down 94,4%, lm_head 99,1%, q/o 77%; nhanh hơn cuBLAS mọi shape; M=8 nhanh hơn cuBLAS 20×; ncu M=1 vs M=8 | k/v 128×896 chỉ 28% (chặn bởi độ trễ; split-K không giúp — ghi âm). M=8 chỉ 52–55% trần (issue-bound) |
| 13 (cổng) | Một phần | GEMV vào decode: `uv run python -m bench.throughput` → tuần tự 86,1 tok/s, CB 297,6 (**3,46×**, N1 đạt); `uv run pytest tests/test_engine_gpu.py`; `tools.gpu_agreement --custom-kernels` 15/16; `tools.profile_step` → docs/notes/giai-thich-tung-ms.md; ADR-0002, 0003; tag `v0.1` (local) | **Cho người làm (NOT DONE bởi máy):** buổi 3 “tự phỏng vấn: giải thích từng ms” — câu hỏi ở docs/notes/giai-thich-tung-ms.md mục 5. Còn nghẽn: prefill M>64 qua cuBLAS (ITL p99 1 s ở 4 req/s) |
| 14 | Xong | `uv run pytest tests/test_server.py` (36 passed): client `openai` chính thức, SSE + `[DONE]`, 1 000 lần ngắt → 0 block rò, abort ≤ 1 bước, 400 (n, logprobs, tools, penalty, trường lạ, khoảng giá trị, prompt token ID), 404, 413 (cả chunked), 429 + Retry-After | **Cho người làm:** viết lại EngineWorker không nhìn (bài tập 1 guide khối 7) |
| 15 | Xong | `sudo docker compose -f deploy/docker-compose.yml up -d` (Prometheus, Grafana, Jaeger, nvidia_gpu_exporter qua gắn thiết bị); `bench.http_load --rate 4` → 127,7 tok/s, TTFT p99 17,6 s; `docs/img/khoi7-dashboard.png`; request chậm nhất 45,2 s = queue 27,4 + prefill 0,36 + decode 17,5 s, giải thích trong guide khối 7 mục 5 | Bước prefill M > 64 qua cuBLAS fp16 → step p99 1,5 s (khối 9 sửa) |
| 16 | Xong | `uv run pytest tests/test_gemm.py` (87 passed, cả shape lẻ/lệch căn); `uv run python -m bench.bench_gemm` → v0 24, v1 330, v2 1 412, v3 2 271 GFLOP/s (gate/up M=512); ncu: v1 LSU 89%, v2 2,31 M xung đột ghi shared, v3 FMA 81%, 0 xung đột (docs/notes/gemm.md) | **Cho người làm:** viết lại GEMM tiled + register tiling trong 45 phút (bài tập 1 guide khối 8) |
| 17 | Xong (mục tiêu hiệu chỉnh) | v3 72–75% trần FFMA ở M ≥ 512 (1,5× cuBLAS fp32, 6,7× cuBLAS fp16); v5 HFMA2 92–102%; SASS không spill; ADR-0004 | v4 double buffering **âm** (= v3). **NOT DONE:** ≥ cuBLAS fp32 ở M ≤ 256 với N = 896 và k/v N = 128 (lưới ít block) |
| 18 | Xong | GEMM v5 vào prefill (`model.py` `_linear`, ngưỡng 32 từ `bench.gemm_crossover`); prefill M=512 1 189 → 168 ms; loadgen 4 req/s TTFT p99 1,94 → **0,20 s**, ITL p99 1,03 → 0,12 s, TPOT p99 88,8 ms (N2 đạt); nsys: bỏ 24 đồng bộ ẩn/bước (boolean indexing) + sample batch; `tools.gpu_agreement --gemv-max-m 0` v5 16/16 | **Cho người làm:** mở `results/raw/step-*.nsys-rep` bằng nsys-ui (bài tập 5 guide khối 9) |
| 19 | Một phần | `engine/graphs.py`; `uv run pytest tests/test_graphs.py` (graph = eager từng token); decode B=1 12,67 → 10,36 ms; tuần tự 86,1 → 105,8 tok/s, CB 297,6 → 339,9 tok/s | **NOT DONE: −30% bước decode B=1 (đạt −18%)** — bước đã GPU-bound, attention SDPA 2,7 ms; đo lại sau khối 11 |
| 20 | Xong | `csrc/kernels/attn_prefill.cu`; `uv run pytest tests/test_attention.py` (104 passed: causal, GQA G=7/6/1, D=64/128, paged xáo trộn, batch trộn, tràn fp16, bộ nhớ không n²); `bench.bench_attn`: n=4096 30,6 ms vs SDPA 53,9 ms, bộ nhớ 7,8 vs 57,8 MiB | 31% trần FFMA (chặn bởi shared). **Cho người làm:** đọc FlashAttention v1 |
| 21 | Một phần | `csrc/kernels/attn_decode.cu` split-K + GQA; B=32 ctx=4096: 637 µs = **56,0%** trần DRAM, 85× bản engine Q1; split tự tắt ở ctx ≤ 256 | **NOT DONE: N4 ≥ 60% (đạt 56,0%)**; 4 bước tối ưu + 1 âm trong docs/notes/attention.md |
| 22 | Xong | Attention tự viết vào engine (`AttnMeta.build_paged`, graph dùng block table); `tools.gpu_agreement --custom-kernels --engine` 16/16; TPOT tuần tự 9,24 → 6,31 ms; MBU B=1 **83%** | Batch trộn: một lời gọi (bản hai lời gọi chưa đo) |
| 23 | Xong | `csrc/kernels/fused.cu` (17 test); kernel/bước B=1 788 → **237**, 7,54 → 6,33 ms; CB 687,4 tok/s (4,48×); loadgen 4 req/s TTFT p99 0,117 s, TPOT p99 12,4 ms | Phần riêng của CUDA Graph giờ chỉ −4% (xem guide khối 11 mục 3) |
| 24 | Xong | `kernels_triton/softmax.py`, `rmsnorm.py`; `uv run pytest tests/test_triton.py`; `bench.bench_triton`: softmax [4096,4096] 91% vs CUDA 88%, RMSNorm ngang; PTX trong docs/notes/triton.md | **Cho người làm:** bấm giờ viết lại (bài tập 1 guide khối 12) |
| 25 | Xong | `kernels_triton/decode_attn.py` (đúng lần đầu); lưới autotune 9 cấu hình × 4 shape; bảng so sánh; ADR-0006 (engine giữ CUDA) | Triton decode attention 3,7× chậm hơn CUDA (tl.dot trên sm_75) |
| 26 (cổng) | Một phần | Đo lại toàn bộ (docs/notes/cong-q2.md): tuần tự 154,4 tok/s (TPOT 6,27 ms, MBU 83%), CB 690,0 tok/s (4,47×), HTTP 4 req/s TTFT p99 0,094 s, TPOT p99 13,7 ms; `uv run python -m tools.roofline_table`; 16/16 khớp HF; `uv run pytest` 561 passed; tag `v0.2` (local) | **Cho người làm (NOT DONE bởi máy):** buổi 3 tự phỏng vấn — câu hỏi ở guide tuần 26 mục 3. Còn mở: N4 56% < 60%; GEMM shape hẹp < cuBLAS fp32; −30% riêng của graph |
| 27 | Xong | `quant/pack.py` (INT8 per-channel); `csrc/kernels/qgemv.cu` `q8_gemv` + `q8_gemv_dp4a`; `uv run pytest tests/test_qgemv.py`; `bench.bench_qgemv`: 3B gate_up M=1 247,5 µs (fp16 486,5), dp4a M=8 448,6 µs | INT8 x fp16 ở M ≥ 4 chậm hơn fp16 (issue-bound; bài tập 3 guide khối 13). **Cho người làm:** viết lại `deq_i4` (bài tập 1) |
| 28 | Xong | INT4 g128 + zero, đóng gói xen kẽ, lop3 (SASS đọc); `q4_gemv_rows` R=4: 3B gate_up M=1 **140,9 µs = 90,4% trần, 3,45× fp16**, nhanh hơn fp16 ở mọi M ≤ 8; dequant khớp từng bit; 273 test | Bản đầu rơi đúng bẫy “giải nén tốn hơn byte tiết kiệm” (43% trần) — chẩn đoán ncu trong guide khối 13 mục 5 |
| 29 | Xong | `bench/quant_eval.py` (wikitext-2 test, 40 khúc × 1024, ppl + KL + top-1 vs fp16); `quant/awq.py`; 0.5B: INT8 ppl **−0,2%** (≤2% đạt), INT4 RTN +31,9%, AWQ+head INT8 +14,7%; `results/quant.json` | AWQ chưa chạy cho 3B (cần calibration từng layer). **Cho người làm:** đọc bài AWQ (Lin et al. 2023) mục 3 |
| 30 | Xong | Ngân sách VRAM tính trước (docs/notes/vram-budget.md); `Qwen2.load_quantized` (lượng tử khi nạp); **3B INT4 chạy trong 4 GB**: 1 564 MiB (tính trước 1 563), 84 tok/s, ppl 11,39; ADR-0007; `uv run pytest tests/test_quant_model.py` | 3B INT8 không vừa (đúng như tính). KV INT8 không cần (dư ~1,5 GB) |
| 31 | Xong | `csrc/kernels/sampling.cu`; `uv run pytest tests/test_sampling_gpu.py` (Philox khớp Python, chi-square 9 cấu hình cả V = 151 936, tái lập theo seed độc lập vị trí batch); nsys B=8: 86 → 10 sync + 14 (prefill); `bench.bench_sampling`: B=32 6,9–12,7× Python | B=1 chỉ 1,4–1,9× (một block/hàng = một SM). **Cho người làm:** bài tập 1 guide khối 15 |
| 32 | Một phần | `GPUSampler` (pinned + event, 1 sync/bước decode); decode B=16 sampling 27,29 → 22,14 ms | **NOT DONE:** chồng chép kết quả với bước kế (cần lập lịch bất đồng bộ, xem guide khối 15 mục 6). Pinned cho đầu vào graph: âm, đã gỡ. Lỗi bảo mật (rà soát): seed mặc định cố định giữa các lần khởi động → **đã sửa** khối 16 (`secrets.randbits`) |
| 33 | Xong | `engine/prefix_cache.py` (radix tree theo block, LRU lá, refcount); `uv run pytest tests/test_prefix_cache.py` (stress pool 12 block + preempt + huỷ: bất biến ref mỗi bước); `bench.bench_sched --exp prefix`: TTFT p50 **−86%**, p99 −73% (trùng ≥ 85%) | Không COW (khớp ≤ ⌊(len−1)/16⌋ block — có lý do trong guide). **Cho người làm:** đọc bài SGLang (RadixAttention) mục 3 |
| 34 | Xong | Chunked prefill (đầu ra giống hệt, ngân sách 7/16/50); `--exp chunked`: chat ITL p99 0,871 → **0,143 s**; chính sách fcfs/priority/fair: light đạt SLO 25% → **100%**, goodput 130 → 151 tok/s | Chunk nhỏ làm TTFT prompt dài tăng 0,9 → 2,8 s (đánh đổi, ghi rõ) |
| 35 | Xong | `csrc/host/size_pool.cu` + `build/bench/alloc`: cudaMalloc/Free 70,5 µs, cudaMallocAsync 7,3, pool 1,5 µs; phân mảnh: giữ 305 MiB cho đỉnh 128 MiB | Không cắm vào engine (lý do trong guide khối 17). **Cho người làm:** đọc `CUDACachingAllocator.cpp` (bài tập 2) |
| 36 | Xong (lợi ích nhỏ) | `bench.host_overhead`: GPU bận 97–98% (host lộ ra 0,13–0,76 ms); py-spy 71,6% chờ GPU; `csrc/host/decode_inputs.cpp`: CPU `run` B=32 0,86 → 0,34 ms, GPU bận 98,2 → 99,6%, B=1 wall −1%; `uv run pytest tests/test_host.py` | Chồng chuẩn bị bước kế: không làm — trần lợi ích ≤ 2% (bẫy “tối ưu CPU khi GPU là cổ chai”) |
| 37 | Một phần | `engine/speculative.py`; `uv run pytest tests/test_speculative.py` (chi-square 4 trường hợp, greedy trùng từng token); `bench.bench_spec`: k = 2 **1,21×** (decode 1,29×), nhận 0,61; VRAM tính trước (docs/notes/vram-budget.md), đỉnh 2 188 MiB | **NOT DONE: ≥ 1,3×** — nháp đắt (c = 0,27), α ≈ 0,7; phân tích guide khối 18 mục 3. **Cho người làm:** đọc Leviathan et al. 2023 mục 2–3 |
| 38 | Xong | `engine/grammar.py` + mask GPU trong engine; `uv run pytest tests/test_grammar.py` (30/30 JSON hợp lệ trên GPU, mask = vét cạn, giới hạn schema); chi phí +9% lần đầu, ≈ 0 khi cache | Chưa có `response_format` qua HTTP (bài tập 5 guide khối 18) |
| 39 (cổng) | Một phần | Đo lại (docs/notes/cong-q3.md): tuần tự 150,6 tok/s, CB 4,57×, HTTP 4 req/s TTFT p99 0,108 s, TPOT p99 14,5 ms, 16/16 khớp HF; ADR-0008; `uv run pytest` xanh; tag `v0.3` (local) | **Cho người làm (NOT DONE bởi máy):** buổi 3 tự phỏng vấn — câu hỏi ở notes/cong-q3.md mục 3. Còn mở: speculative < 1,3×; N4 56% < 60%; chồng bước kế; `response_format` qua HTTP |
| 40 | Xong (lý thuyết) | docs/notes/tensor-core.md: các đời Volta → Blackwell, WMMA / `mma.sync` / `ldmatrix`, fragment, swizzle, FA2 vs FA1, TMA/wgmma/FA3 | **Cho người làm:** đọc bài FlashAttention-2 mục 3 và FA3 mục 3 |
| 41 | Một phần | `make -C csrc ../build/bench/tensor_core && build/bench/tensor_core`; `uv run pytest tests/test_tensor_core.py`: WMMA + `mma.sync`/`ldmatrix` ra SASS HMMA.1688, đúng 0/1 048 576 sai, nhưng **581–686 GFLOP/s vs HFMA2 6 104** (TU117 không có Tensor Core) | **NOT DONE (cloud, ngân sách 0):** chạy lại test/microbench trên GPU thuê, so cuBLAS và roofline máy mới |
| 42 | Xong | `uv run python -m bench.compare_engines` (llama.cpp 4c73444, Ollama 0.40.16, vLLM 0.34.0; cùng GGUF F16 từ cùng snapshot; mặc định + đã chỉnh): 4 req/s ours 291 tok/s TTFT p99 0,086 s vs 70–173 tok/s, 1,5–54 s; vLLM vách đá 7,1 → 183 ms/token khi ≥ 2 request; docs/notes/so-sanh-engine.md | vLLM chạy được trên sm_75 (TRITON_ATTN). Gốc rễ vách đá vLLM chưa xác minh bằng profiler (bài tập 2 guide khối 20). Mình thua: VRAM 3,4 GB, độ phủ |
| 43 | Xong | ADR-0009: scheduler vLLM v1, radix cache SGLang 944feb4, mmvq/fattn llama.cpp | **Cho người làm:** đọc lại 3 file gốc theo ADR |
| 44 | Xong (mô phỏng CPU) | `dist/comm.py` ring + tree all-reduce nhiều tiến trình shared memory; `uv run pytest tests/test_dist.py`; `uv run python -m dist.bench_allreduce` (N = 4: tree thắng ≤ 64 KB, ring thắng 512 KB–4 MB; khớp α–β kém — bus RAM chung); NCCL đọc thiết kế (docs/notes/multi-gpu.md) | Đây là CPU, không phải GPU |
| 45 | Một phần | `dist/tp.py` Megatron TP = 2 (2 tiến trình) khớp TP = 1 và engine ≤ 2e-4 mọi logit, cùng argmax; ghi chú pipeline/expert parallel | **NOT DONE (cloud): 2 GPU thật với NCCL** — không gọi là “đã làm tensor parallel” |
| 46–47 | Đang chạy (soak) | xem hàng cập nhật ở cổng tuần 52 | |
| 48 | Xong | docs/case-study.md, docs/GIAI-THICH.md (23 mục, Hình dung → Cơ chế → Vì sao → Kiểm chứng, điểm yếu, 27 câu hỏi) | **Cho người làm:** đọc to case study cho người ngoài ngành (bài tập 1 guide khối 23) |
| 49 | Xong | docs/articles/01–04 (roofline, GEMV, paged attention, INT4) | |
| 50 | Một phần (phần máy) | drills/ 4 bài + khung chấm + đáp án (`uv run pytest tests/test_drills.py`), drills/system-design.md, drills/weakness-checklist.md | **NOT DONE — của người làm:** viết 4 kernel bấm giờ ≤ 45 phút, đúng lần đầu; system design trên giấy |
| 51 | NOT DONE — của người làm | — | Sửa điểm yếu; phỏng vấn thử với người khác |
| 52 | Chưa | | |
