# Giải thích dự án: Mini Inference Engine (AIP-03)

> Tài liệu này dành cho người **chưa quen lĩnh vực** nhưng muốn hiểu **đầy đủ và đúng kỹ thuật** dự án làm gì, vì sao, và kiểm chứng bằng cách nào. Không đơn giản hoá đến mức sai: mỗi khái niệm đi theo bốn bước **Hình dung → Cơ chế → Vì sao không làm đơn giản hơn → Kiểm chứng**, và mọi con số đều là số đo thật trên laptop GTX 1650 4 GB, có lệnh tái tạo trong [PERF.md](PERF.md).
>
> Đọc kèm: [README](../README.md) (tóm tắt), [ARCHITECTURE.md](ARCHITECTURE.md) (sơ đồ), [SPEC.md](SPEC.md) (định nghĩa số đo), [case-study.md](case-study.md) (câu chuyện dự án), [STATUS.md](STATUS.md) (cái gì xong, cái gì không).

## Mục lục
1. [Bài toán](#1-bài-toán)
2. [Kiến thức nền](#2-kiến-thức-nền)
3. [Kiến trúc và vòng đời một request](#3-kiến-trúc-và-vòng-đời-một-request)
4. [GPU từ bên trong và roofline](#4-gpu-từ-bên-trong-và-roofline)
5. [Kernel: reduction, softmax, RMSNorm](#5-kernel-reduction-softmax-rmsnorm)
6. [GEMV: trái tim của decode](#6-gemv-trái-tim-của-decode)
7. [GEMM: trái tim của prefill](#7-gemm-trái-tim-của-prefill)
8. [Attention: prefill kiểu FlashAttention, decode paged split-K](#8-attention)
9. [KV cache phân trang](#9-kv-cache-phân-trang)
10. [Continuous batching và scheduler](#10-continuous-batching-và-scheduler)
11. [CUDA Graphs và fusion](#11-cuda-graphs-và-fusion)
12. [Lượng tử hoá INT8 / INT4](#12-lượng-tử-hoá-int8--int4)
13. [Sampling trên GPU](#13-sampling-trên-gpu)
14. [Prefix cache, chunked prefill, chính sách lập lịch](#14-prefix-cache-chunked-prefill-chính-sách)
15. [Speculative decoding và structured output](#15-speculative-decoding-và-structured-output)
16. [Server, quá tải, quan sát](#16-server-quá-tải-quan-sát)
17. [Tensor Core](#17-tensor-core)
18. [Nhiều GPU: all-reduce và tensor parallel](#18-nhiều-gpu)
19. [So sánh với llama.cpp, Ollama, vLLM](#19-so-sánh-với-llamacpp-ollama-vllm)
20. [Vận hành: gateway, soak, nhiệt, tiêm lỗi](#20-vận-hành)
21. [Đo đạc cho đúng](#21-đo-đạc-cho-đúng)
22. [Điểm yếu đã biết](#22-điểm-yếu-đã-biết)
23. [Ngân hàng câu hỏi phỏng vấn](#23-ngân-hàng-câu-hỏi-phỏng-vấn)

---

## 1. Bài toán

Một mô hình ngôn ngữ lớn (LLM) như Qwen2.5 là một hàm: nhận một dãy **token** (mảnh chữ), trả về **phân phối xác suất** cho token kế tiếp. Muốn có câu trả lời dài 300 token, phải gọi hàm đó **300 lần nối tiếp** — lần sau cần kết quả lần trước. Một **inference engine** là phần mềm làm việc đó nhanh, cho nhiều người cùng lúc, trên phần cứng có hạn.

Dự án tự viết toàn bộ engine (forward pass, bộ nhớ, lập lịch, kernel CUDA C++, server HTTP) để hiểu **tận gốc** từng tầng — mục tiêu nghề nghiệp là AI Systems Engineer. Ràng buộc cố ý: một laptop GTX 1650 4 GB (Turing TU117, không có Tensor Core), model Qwen2.5 0.5B / 1.5B / 3B.

Ba câu hỏi chạy xuyên dự án:
1. **Một token tốn bao lâu, và vì sao không thể nhanh hơn?** (roofline, mục 4)
2. **Làm sao phục vụ nhiều người mà không ai phải chờ vô lý?** (batching, lập lịch, mục 10, 14)
3. **Làm sao biết mình đúng?** (test khớp HF từng token, đo open-loop, mục 21)

## 2. Kiến thức nền

### 2.1 Transformer decoder trong một trang
Mỗi token thành một vector `hidden` (896 số với 0.5B) qua **embedding**. Vector đi qua 24 **layer** giống nhau; mỗi layer:
1. **RMSNorm** (chia cho độ lớn trung bình) → **attention**: chiếu thành Q, K, V; mỗi token "nhìn" các token trước bằng tích Q·K, softmax, trộn V. Qwen2 dùng **GQA**: 14 head Q dùng chung 2 head K/V (7 Q / 1 KV).
2. Cộng phần dư (residual), RMSNorm → **MLP**: `down(SiLU(gate(x)) ⊙ up(x))`, chiều trong 4 864.
Cuối cùng RMSNorm và **lm_head** (896 → 151 936 từ vựng) ra logits. Vị trí được mã hoá bằng **RoPE** (xoay từng cặp chiều của Q, K theo vị trí).

### 2.2 Prefill và decode
- **Prefill**: xử lý cả prompt một lần (T token cùng lúc) → phép nhân ma trận × ma trận (**GEMM**), nhiều tính toán.
- **Decode**: mỗi bước một token mới mỗi chuỗi → ma trận × vector (**GEMV**), ít tính toán nhưng phải đọc **toàn bộ trọng số** (~1 GB fp16 với 0.5B) cho mỗi token.

### 2.3 KV cache
K và V của các token cũ không đổi → lưu lại thay vì tính lại. Không có cache: 256 token mất 128,7 s; có cache: 4,83 s (khối 3, `bench.kv_scaling`).

### 2.4 Số đo (định nghĩa chính xác ở SPEC.md)
**TTFT** (thời gian tới token đầu), **TPOT** (thời gian trung bình mỗi token sau token đầu), **ITL** (khoảng giữa hai token liên tiếp), **throughput** (tok/s toàn hệ thống), **MBU** (băng thông bộ nhớ dùng được / trần đo được), **goodput** (request đạt SLO mỗi giây). Luôn báo **p50 và p99**, không báo trung bình đơn lẻ.

## 3. Kiến trúc và vòng đời một request

### Hình dung
Một nhà hàng: lễ tân (server) nhận khách, kiểm thực đơn, xếp hàng; bếp trưởng (engine loop) mỗi "mẻ" chọn món nào nấu tiếp; bếp (GPU) chỉ có một, nấu theo mẻ.

### Cơ chế
- **server/** (FastAPI, asyncio): kiểm tham số (trường lạ → 400), tokenize trong thread pool, hàng đợi có giới hạn (đầy → **429 + Retry-After**), stream SSE, client ngắt → abort.
- **engine loop** (một luồng riêng duy nhất chạm GPU): mỗi bước, scheduler chọn chuỗi, model runner dựng **batch phẳng** (token mới của mọi chuỗi nối thành một dãy) + `AttnMeta` (chỗ ghi / đọc KV), chạy forward, sample, trả token.
- **GPU**: trọng số + **KV pool** chia block 16 token + kernel CUDA tự viết.

### Vì sao không làm đơn giản hơn
- Gọi GPU từ handler HTTP (mỗi request một forward) → không gộp được request, và vòng sự kiện bị chặn khi forward dài.
- Nhiều luồng cùng gọi GPU → tranh chấp, không kiểm soát thứ tự; một luồng điều khiển là mô hình của vLLM/SGLang.

### Kiểm chứng
`uv run pytest tests/test_server.py`: client `openai` chính thức, 1 000 lần ngắt → 0 block rò, abort ≤ 1 bước, 429 có Retry-After.

## 4. GPU từ bên trong và roofline

### Hình dung
GPU là một nhà máy có 14 phân xưởng (**SM**), mỗi phân xưởng có 4 tổ (**SMSP**), mỗi tổ ra lệnh cho nhóm 32 công nhân làm **cùng một thao tác** (**warp**). Nguyên liệu đến bằng một con đường (băng thông DRAM). Nhà máy nhanh đến đâu tuỳ **cái nào hết trước**: sức làm hay đường chở.

### Cơ chế
- Đo được (khối 2, `make -C csrc && uv run python -m bench.roofline`): DRAM **188,5 GB/s**, L2 381 GB/s, fp32 FFMA **3 156 GFLOP/s**, fp16 HFMA2 **6 390 GFLOP/s**; độ trễ L1/L2/DRAM 40/207/460 chu kỳ.
- **Cường độ số học** = FLOP / byte đọc. **Điểm gãy** = 6 390 / 188,5 ≈ **34 FLOP/byte**. Dưới 34: bị chặn bởi bộ nhớ (memory-bound); trên: bị chặn bởi tính (compute-bound).
- Decode B = 1 fp16: mỗi trọng số 2 byte dùng cho 2 FLOP → cường độ ~1 → **memory-bound tuyệt đối**. Trần lý thuyết một bước = 988 MB / 188,5 GB/s ≈ 5,2 ms. Dự án đạt **6,3 ms = 83% trần**.
- Che độ trễ: 460 chu kỳ chờ DRAM chỉ được che nếu có đủ warp sẵn sàng làm việc khác (**occupancy**) hoặc đủ lệnh độc lập trong một luồng (**ILP**).

### Vì sao không làm đơn giản hơn
Tin vào spec (192 GB/s, ~6,5 TFLOP/s) thay vì đo: con số "% trần" sẽ sai, và không biết chip này **không có Tensor Core** (mục 17) — điều quyết định mọi lựa chọn kernel.

### Kiểm chứng
`docs/notes/roofline.md` + `roofline.png`; `uv run python -m tools.roofline_table` in % trần của mọi kernel.

## 5. Kernel: reduction, softmax, RMSNorm

### Hình dung
Cộng 67 triệu số: chia cho hàng nghìn người, mỗi người cộng phần mình, rồi cộng các tổng con theo cây — người cuối cùng chỉ cộng vài chục số.

### Cơ chế
- **Reduction** (khối 4, `csrc/kernels/reduce.cu`): v0 shared-memory cây → v4 grid-stride + `float4` + `__shfl_down_sync` (cộng trong warp không qua shared) + một `atomicAdd` mỗi block: **188,0 GB/s = 99,7% trần**.
- **Softmax** ổn định số: trừ max trước khi `exp` (nếu không, `exp(89)` tràn fp32). Ba lượt (max, tổng, ghi) đạt 83,6–89,6%; bản **online** (một lượt cập nhật max và tổng cùng lúc) **chậm hơn** trên máy này — kết quả âm được ghi lại: lượt đọc thứ hai trúng L2, còn online thêm phép `exp` hiệu chỉnh.
- **RMSNorm**: một block một hàng, rút gọn tổng bình phương, 89,5–92,6% trần ở shape lớn. Ở shape decode (1 hàng × 896) chỉ là 4,6 µs **chi phí khởi chạy kernel** — lý do sau này phải fusion (mục 11).

### Vì sao không làm đơn giản hơn
`atomicAdd` từ mọi luồng vào một ô → hàng triệu thao tác tuần tự trên một địa chỉ. Shared-memory thuần không dùng shuffle → thêm `__syncthreads` mỗi tầng.

### Kiểm chứng
`uv run pytest tests/test_kernels.py` (108 test, so với PyTorch), `build/bench/reduce`, ncu trong `docs/notes/reduction.md`.

## 6. GEMV: trái tim của decode

### Hình dung
Mỗi hàng của ma trận trọng số được một warp đọc **một lần, liền mạch, 16 byte mỗi lần**, nhân với vector đầu vào (nằm sẵn trong cache), cộng trong warp.

### Cơ chế
- `csrc/kernels/gemv.cu`: một warp một hàng (hoặc nhiều hàng), nạp `int4` (8 half), tích luỹ fp32, `__shfl` rút gọn. Batch nhỏ M ≤ 8: **mỗi hàng trọng số đọc một lần cho cả M vector** (đọc 1 lần, dùng M lần).
- Kết quả (khối 6): gate/up **93,7%** trần, down 94,4%, lm_head 99,1%; **nhanh hơn cuBLAS fp16 20–35× ở M ≥ 2**.
- Vì sao cuBLAS chậm: với M ≥ 2 nó chọn kernel Tensor Core (HMMA), mà trên TU117 lệnh này chạy đường chậm (mục 17). ADR-0002.
- Giới hạn còn lại: k/v_proj 128 × 896 chỉ 28% — quá ít byte (229 KB) để che độ trễ; split-K không giúp (kết quả âm).

### Vì sao không làm đơn giản hơn
`F.linear` / cuBLAS là lựa chọn mặc định của mọi người — và chính nó làm continuous batching chỉ được **1,02×** ở khối 5. Không tự viết GEMV thì mục tiêu N1 (≥ 3×) không bao giờ đạt.

### Kiểm chứng
`uv run pytest tests/test_gemv.py` (113 test, khớp `F.linear`), `uv run python -m bench.bench_gemv`.

## 7. GEMM: trái tim của prefill

### Hình dung
Nhân hai ma trận lớn: chép một **ô** (tile) của mỗi ma trận vào bộ nhớ nhanh trên chip (shared memory), cả block dùng đi dùng lại; mỗi luồng giữ một ô nhỏ kết quả trong **thanh ghi**.

### Cơ chế (khối 8, `csrc/kernels/gemm.cu`)
| Phiên bản | Ý | GFLOP/s (M = 512, gate/up) |
|---|---|---|
| v0 | mỗi luồng một phần tử, đọc thẳng global | 24 |
| v1 | tile shared | 330 |
| v2 | register tiling (mỗi luồng 8×8) | 1 412 (xung đột bank 2,31 M) |
| v3 | đọc vector + bố trí chống xung đột | 2 271 (FMA 81%, 0 xung đột) |
| v4 | double buffering | **= v3 (âm)** |
| v5 | HFMA2 (fp16 x2) | 92–102% trần FFMA quy đổi |
Vào engine (khối 9): prefill M = 512 **1 189 → 168 ms**; tải 4 req/s TTFT p99 1,94 → **0,20 s**.

### Vì sao không làm đơn giản hơn
Double buffering (v4) là "tối ưu sách vở" — trên máy này đã đủ warp để che độ trễ, nên không lợi; giữ đơn giản (ADR-0004). Không đạt cuBLAS fp32 ở shape hẹp (N = 128) vì lưới quá ít block — ghi NOT DONE.

### Kiểm chứng
`uv run pytest tests/test_gemm.py` (87 test, shape lẻ/lệch căn), `uv run python -m bench.bench_gemm`, `tools.gpu_agreement --gemv-max-m 0` 16/16.

## 8. Attention

### Hình dung
Prefill: mỗi token hỏi "ai trước tôi liên quan đến tôi?" với mọi token trước — một bảng n × n. Không được **viết ra** bảng đó (n = 4 096 → 64 MB mỗi head). Decode: một câu hỏi duy nhất, đọc lại toàn bộ K/V của chuỗi.

### Cơ chế
- **Prefill** (`attn_prefill.cu`, kiểu FlashAttention-2): duyệt K/V theo khối, giữ max và tổng chạy (softmax online), cộng dồn đầu ra trong thanh ghi, chia một lần ở cuối. n = 4 096: **30,6 ms vs SDPA 53,9 ms, bộ nhớ 7,8 vs 57,8 MiB**. Chỉ 31% trần FFMA (chặn bởi shared).
- **Decode** (`attn_decode.cu`): đọc K/V qua **block table** (paged), gộp 7 head Q dùng chung 1 head KV (GQA: đọc KV một lần cho 7 head), **split-K** theo độ dài ngữ cảnh rồi gộp (để có đủ block khi batch nhỏ, ngữ cảnh dài). B = 32, ctx = 4 096: 637 µs = **56,0% trần DRAM** (mục tiêu 60%: NOT DONE).

### Vì sao không làm đơn giản hơn
Gom K/V từ các block rời thành tensor liền rồi gọi SDPA (bản Q1): chép thêm toàn bộ KV mỗi bước — 85× chậm hơn bản cuối ở B = 32.

### Kiểm chứng
`uv run pytest tests/test_attention.py` (104 test: causal, GQA 7/6/1, paged xáo trộn, tràn fp16, bộ nhớ không n²).

## 9. KV cache phân trang

### Hình dung
Bộ nhớ ảo của hệ điều hành: mỗi chuỗi có một **bảng trang** (block table), trang (block) 16 token nằm rải rác trong một **pool** chung. Cấp thêm trang khi cần, trả khi xong.

### Cơ chế
- Pool mỗi layer `[num_blocks × 16, kv_heads, head_dim]`. Token vị trí `p` ở slot `table[p // 16] × 16 + p % 16`.
- Lãng phí tối đa < 1 block mỗi chuỗi: ≤ 10% với chuỗi ~130 token (10,8% với ~70 token, ghi rõ).
- Hết block → **preempt** chuỗi đến sau cùng, giải phóng, sau tính lại (**recompute**, ADR-0003) thay vì chép ra RAM (swap): PCIe x8 của laptop chậm hơn tính lại prompt ngắn.

### Vì sao không làm đơn giản hơn
Cấp sẵn `max_len` liền mạch cho mỗi chuỗi: 4 096 token × 24 layer × 2 × 2 head × 64 × 2 byte = 50 MB mỗi chuỗi dù chỉ dùng 100 token → chỉ vài chục chuỗi vừa VRAM.

### Kiểm chứng
`uv run pytest tests/test_scheduler.py`: paged = liền mạch với block 1/3/16/64, double free từng block.

## 10. Continuous batching và scheduler

### Hình dung
Xe buýt không chờ đầy mới chạy, cũng không chờ mọi khách xuống hết mới đón khách mới: **mỗi trạm** (mỗi bước decode), ai xong thì xuống, ai chờ thì lên.

### Cơ chế
- Mỗi bước: ưu tiên chuỗi đang decode, rồi nhận chuỗi mới trong ngân sách token và block. Batch phẳng trộn prefill + decode.
- Vì decode memory-bound, đọc trọng số **một lần** cho B chuỗi gần như miễn phí đến khi cường độ chạm điểm gãy (~34 trên máy này).
- Kết quả: tuần tự 150,6 tok/s → continuous batching **687,8 tok/s (4,57×)** (cổng Q3).

### Vì sao không làm đơn giản hơn
Batch tĩnh (chờ cả batch xong): chuỗi ngắn chờ chuỗi dài → 19,7 tok/s, **tệ hơn cả tuần tự** (khối 3).

### Kiểm chứng
`uv run python -m bench.throughput`, `uv run pytest tests/test_batching.py`.

## 11. CUDA Graphs và fusion

### Hình dung
Thay vì đọc từng dòng công thức cho đầu bếp mỗi lần (mỗi kernel một lần gọi từ CPU), ghi cả quy trình vào một băng và bấm "phát".

### Cơ chế
- **CUDA Graph** (`engine/graphs.py`): ghi lại chuỗi kernel của bước decode với shape cố định (bucket B = 1, 2, 4, … 32), phát lại bằng một lệnh. Điều kiện: không cấp phát, không chép H2D trong lúc ghi, đầu vào ở địa chỉ cố định.
- **Fusion** (`csrc/kernels/fused.cu`): gộp q/k/v thành một GEMV, gate/up thành một, RoPE + ghi KV, residual + RMSNorm, SiLU × up. Kernel mỗi bước B = 1: **788 → 237**; 7,54 → 6,33 ms.

### Vì sao không làm đơn giản hơn
Graph một mình chỉ −18% (mục tiêu −30%: NOT DONE) vì bước đã GPU-bound; sau fusion phần riêng của graph còn −4%. Bài học: đo xem CPU hay GPU là cổ chai trước khi tối ưu (khối 17: GPU bận 98%).

### Kiểm chứng
`uv run pytest tests/test_graphs.py tests/test_fused.py` (graph = eager từng token).

## 12. Lượng tử hoá INT8 / INT4

### Hình dung
Decode bị chặn bởi **số byte** phải đọc. Lưu trọng số bằng 8 hoặc 4 bit thay vì 16 → đọc ít hơn 2–4×, đổi lại một chút sai số.

### Cơ chế
- INT8 **per-channel** (một hệ số mỗi hàng): 0.5B ppl **−0,2%** (trong nhiễu), B = 1 6,38 → **3,78 ms (1,69×)**.
- INT4 **group 128 + zero point**, đóng gói xen kẽ để giải nén bằng lệnh `lop3` (một lệnh logic 3 đầu vào) thay vì dịch/che từng nibble. `q4_gemv_rows` (4 hàng/warp): 3B gate_up **140,9 µs = 90,4% trần, 3,45× fp16**. Bản đầu chỉ 43% — bẫy "giải nén tốn hơn byte tiết kiệm".
- **AWQ**: nhân cột quan trọng (theo độ lớn activation) trước khi lượng tử, chia lại sau → ppl INT4 +31,9% → **+14,7%** (giữ lm_head INT8).
- Kết quả hệ thống: **3B INT4 chạy trong 4 GB** (1 564 MiB, đúng như tính trước 1 563), 84 tok/s.

### Vì sao không làm đơn giản hơn
INT4 không group (một hệ số mỗi hàng): sai số quá lớn. Giải nén ra fp16 vào bộ nhớ rồi gọi GEMV fp16: mất hết lợi ích byte.

### Kiểm chứng
`uv run pytest tests/test_qgemv.py tests/test_quant_model.py` (dequant khớp từng bit), `bench.quant_eval` (wikitext-2, 40 khúc × 1 024).

## 13. Sampling trên GPU

### Hình dung
Chọn token kế từ 151 936 lựa chọn theo top-k / top-p mà **không sắp xếp** và **không chép logits về CPU**.

### Cơ chế
Radix select trên biểu diễn bit của float (histogram 8 bit mỗi lượt) tìm ngưỡng top-k; top-p tính khối lượng bằng số nguyên (tránh sai số cộng float không kết hợp); số ngẫu nhiên **Philox** theo (seed, vị trí) → tái lập được, độc lập vị trí trong batch. B = 32: **12,7×** bản Python; 1 đồng bộ mỗi bước decode thay vì B lần.

### Kiểm chứng
`uv run pytest tests/test_sampling_gpu.py`: chi-square 9 cấu hình, Philox khớp bản Python.

## 14. Prefix cache, chunked prefill, chính sách

- **Prefix cache** (`engine/prefix_cache.py`): cây radix theo block; request mới có cùng system prompt dùng lại block KV đã có (refcount), xoá lá ít dùng (LRU). TTFT p50 **−86%**.
- **Chunked prefill**: prompt 3 000 token chia khúc 256 xen với decode → ITL p99 chat **0,871 → 0,143 s**; giá phải trả: TTFT prompt dài 0,9 → 2,8 s.
- **Chính sách fair/priority**: khi quá tải, client nhỏ không phải chờ sau client lớn → tỷ lệ đạt SLO của client nhẹ **25% → 100%**.

Vì sao không đơn giản hơn: không có chunk, một prompt dài làm **mọi** chuỗi đang decode khựng ~1 s. Kiểm chứng: `uv run pytest tests/test_prefix_cache.py` (stress pool 12 block + preempt + huỷ, kiểm bất biến refcount mỗi bước), `bench.bench_sched --exp prefix|chunked|policy`.

## 15. Speculative decoding và structured output

- **Speculative**: model nháp nhỏ (0.5B INT4) đoán k token, model đích (1.5B INT8) kiểm cả k+1 một lượt (giá gần bằng một bước vì memory-bound). **Lấy mẫu từ chối** giữ **đúng phân phối** của đích (chứng minh trong guide khối 18). Đo: **1,21×** đầu-cuối, 1,29× phần decode (mục tiêu 1,3×: NOT DONE) — nháp quá đắt (c = 0,27) và tỷ lệ nhận 0,61.
- **Structured output**: JSON Schema → automaton ký tự → mask logit trên GPU; **30/30** JSON hợp lệ.

Kiểm chứng: `uv run pytest tests/test_speculative.py tests/test_grammar.py` (chi-square, greedy trùng từng token).

## 16. Server, quá tải, quan sát

- 429 + Retry-After khi hàng đợi đầy, 413 khi body quá lớn, 400 cho mọi tham số không hỗ trợ (không âm thầm bỏ qua).
- Prometheus `/metrics`, Grafana, Jaeger trace theo chặng (queue, prefill, decode) — `deploy/docker-compose.yml`.
- Quá tải là **tín hiệu**, không phải lỗi: gateway phía trước (AIP-01, mục 20) đọc 429 để chuyển hướng.

## 17. Tensor Core

### Hình dung
Một "máy nhân ma trận nhỏ" trong mỗi SM: một lệnh warp nhân cả khối 16×8×8 (2 048 FLOP) thay vì 32 luồng mỗi luồng 2–4 FLOP.

### Cơ chế
Ba tầng lập trình: WMMA (C++, bố trí ẩn), `mma.sync` (PTX, bố trí fragment công khai: luồng `l` giữ hàng `l/4` và `l/4 + 8`, cột `2·(l%4)`), `ldmatrix` (nạp fragment từ shared một lệnh). Hopper thêm TMA (chép tile bất đồng bộ) và `wgmma` (4 warp, đọc thẳng shared).

### Trên máy này (khối 19, đo thật)
GTX 1650 có compute capability 7.5 giống T4, trình biên dịch sinh lệnh **HMMA.1688** thật, kết quả **đúng 0/1 048 576 sai** — nhưng chỉ **581–686 GFLOP/s, chậm ~10× HFMA2 (6 104)**: TU117 không có khối Tensor Core, lệnh chạy đường chậm (~296 chu kỳ/lệnh/SMSP theo ncu). Đây là **nguyên nhân gốc** của "cuBLAS fp16 chậm 33×" ở tuần 6.

### Tensor Core đổi roofline
Nâng trần tính 10–150× nhưng không đổi băng thông → điểm gãy dịch sang phải (T4 ~203, A100 ~153, H100 ~296 FLOP/byte). Prefill và batch lớn nhanh lên; decode B nhỏ **không** nhanh hơn. Chi tiết: [notes/tensor-core.md](notes/tensor-core.md). Phần chạy trên GPU có Tensor Core thật: **NOT DONE** (ngân sách cloud = 0).

## 18. Nhiều GPU

### Hình dung
Một model quá lớn cho một GPU: chia mỗi ma trận trọng số cho N GPU; mỗi GPU tính phần mình, rồi **cộng kết quả** của nhau (all-reduce) qua đường nối.

### Cơ chế
- **Tensor parallel kiểu Megatron**: q/k/v/gate/up **chia cột** (mỗi GPU giữ một số head / một phần chiều trong), o_proj/down **chia hàng** → mỗi GPU ra tổng riêng phần → **2 all-reduce mỗi layer**.
- **Ring all-reduce**: reduce-scatter rồi all-gather, mỗi pha N−1 bước, mỗi bước chuyển n/N → tổng byte gần tối ưu 2(N−1)/N · n. **Tree**: 2⌈log₂N⌉ bước, mỗi bước cả n → ít bước hơn, nhiều byte hơn.
- Mô hình **α–β**: thời gian = số bước × α (độ trễ cố định) + byte × β (nghịch đảo băng thông). Tree thắng khi n nhỏ, ring khi n lớn.

### Làm được gì trên một laptop
`dist/`: ring + tree all-reduce bằng **nhiều tiến trình CPU qua shared memory**; Qwen2.5-0.5B chia đôi cho **2 tiến trình** — logits khớp bản 1 tiến trình và engine (sai lệch ≤ 2e-4 fp32, cùng argmax). Đây là **mô phỏng**, không phải multi-GPU thật (NOT DONE: NCCL trên 2 GPU). Chi tiết số đo: [notes/multi-gpu.md](notes/multi-gpu.md).

## 19. So sánh với llama.cpp, Ollama, vLLM

### Hình dung
Thi chạy công bằng: cùng đường đua (model, lịch gửi request), cùng giày (fp16), và nếu mình được chỉnh thì đối thủ cũng được chỉnh — hoặc ghi rõ là không.

### Cơ chế (khối 20)
Cùng Qwen2.5-0.5B fp16 (GGUF F16 convert từ đúng snapshot HF; Ollama nạp cùng file GGUF), cùng tải open-loop, `ignore_eos` và kiểm số token nhận = yêu cầu, mỗi engine một mình trên GPU, chạy cả cấu hình mặc định lẫn đã chỉnh (`-np 16`, `NUM_PARALLEL=16`).

| 4 req/s | tok/s | TTFT p99 | TPOT p50 (0,5 req/s) | VRAM |
|---|---|---|---|---|
| **ours** | **291** | **0,086 s** | **6,7 ms** | 3,4 GB |
| llama.cpp (mặc định / -np16) | 155 / 173 | 14,5 / 6,8 s | 14,8 ms | 1,5 GB |
| Ollama (mặc định / np16) | 70 / 131 | 54,5 / 15,8 s | 12,2 ms | 1,1–1,9 GB |
| vLLM 0.34.0 | 133 | 1,5 s | 190 ms | 2,3 GB |

### Vì sao
Không phải vì engine của mình "giỏi hơn" nói chung: cả ba engine kia chọn kernel theo compute capability, và sm_75 = "có Tensor Core" → với batch ≥ 2 rơi vào lệnh HMMA chạy chậm ~10× trên TU117 (mục 17). vLLM: 1 request 7,1 ms/token, 2 request trở lên ~183 ms/token. Mình né được vì đã đo chip này từ tuần 2.

### Mình thua ở đâu
VRAM (pool KV cấp trước: 3,4 GB vs 1,1–1,9), độ phủ (một kiến trúc, không GGUF, không tool calling), chưa có prefill lượng tử; và trên GPU có Tensor Core thật, kết luận rất có thể đảo ngược. Chi tiết: [notes/so-sanh-engine.md](notes/so-sanh-engine.md), đọc mã: [ADR-0009](adr/0009-doc-ma-vllm-sglang-llamacpp.md).

## 20. Vận hành

### Hình dung
Một bếp ăn công nghiệp không chỉ cần nấu ngon: phải chịu được giờ cao điểm, mất điện giữa ca, khách bỏ về giữa bữa, và chạy cả ngày không rò rỉ.

### Cơ chế (khối 22)
- **Gateway AIP-01** (repo `llm-gateway`) đứng trước engine, có adapter `mini_engine`. Luật vàng: **chỉ đổi model trước byte nội dung đầu tiên**. Engine quá tải trả 429 → gateway chuyển sang model khác; engine chết khi đã gửi nội dung → gateway báo `stream_interrupted` (không lặng lẽ ghép câu của hai model).
- Adapter **từ chối trước** tham số engine không hỗ trợ (tools, response_format…) với mã `unsupported`, vì engine trả 400 cho trường lạ và 400 là lỗi không được fallback.
- **Tiêm lỗi** (`tools/fault_inject.py`): prompt dài hơn 4 096 token → 400 ngay; 64 prompt ~3 700 token đồng thời → 64/64 xong, KV về 0 (pool 176k token > 32 chuỗi × 4 096 nên không thể hết KV với cấu hình mặc định); client đọc chậm không làm chậm client khác; SIGKILL giữa stream → client thấy stream cụt không `[DONE]`, khởi động lại ~3 s.
- **Nhiệt** (`tools/thermal.py`, 12 phút B = 16): 704 → 699 tok/s (−0,8%) khi GPU 60 → 74 °C, xung SM 1 650 → 1 515 MHz, luôn bị giới hạn **công suất** (0x4) chứ không phải nhiệt. Decode memory-bound nên xung SM giảm gần như không ảnh hưởng (tương quan tok/s–xung −0,06).
- **Soak 8 giờ** (`tools/soak.py`): 1 req/s trộn chat / prompt dài / client bỏ đi, lấy mẫu mỗi phút VRAM, RSS, block KV, độ trễ. Kết quả: [guide khối 22](guide/khoi-22-van-hanh.md).

### Vì sao không làm đơn giản hơn
Retry mù ở gateway sau khi đã có nội dung → người dùng nhận nửa câu của model A ghép nửa câu của model B. Không có hàng đợi có trần → quá tải biến thành độ trễ vô hạn thay vì tín hiệu 429.

### Kiểm chứng
llm-gateway: `uv run python -m bench.gameday_mini_engine` (40 request vào hàng đợi 2 → 3 engine + 37 fallback, 40/40 ok). Engine: `uv run python -m tools.fault_inject`, `uv run python -m tools.thermal`, `uv run python -m tools.soak --summarize results/soak/soak-8h.jsonl`. Sổ tay: [RUNBOOK.md](RUNBOOK.md).

## 21. Đo đạc cho đúng

- **Open-loop**: thời điểm gửi request định trước theo phân phối Poisson, không chờ request trước. Closed-loop (gửi tiếp khi xong) che giấu độ trễ khi hệ thống chậm (**coordinated omission**, Gil Tene).
- **Ấm máy, cố định điều kiện**: tắt Ollama/app khác dùng GPU, ghi nhiệt độ, xung nhịp, lý do throttle trước và sau (`bench/env.py`).
- **Kết quả âm được ghi** (PERF.md): softmax online, double buffering, split-K cho k/v, pinned cho đầu vào graph, k ≥ 4 của speculative, Tensor Core trên TU117.
- **Mọi số có lệnh tái tạo**; dữ liệu thô ở `results/raw/` (không commit), tóm tắt ở `results/*.json`.

## 22. Điểm yếu đã biết

1. **Một GPU tiêu dùng, không Tensor Core**: không chứng minh được hiệu năng trên phần cứng datacenter; multi-GPU chỉ mô phỏng.
2. **Python điều khiển bước**: GPU bận 98% ở model 0.5B trên GPU chậm — trên GPU nhanh 10× phần host sẽ thành cổ chai; chưa có lập lịch bất đồng bộ (chồng bước kế).
3. **Mục tiêu chưa đạt**: decode attention 56% < 60%; speculative 1,21× < 1,3×; CUDA Graph −18% < −30%; GEMM shape hẹp < cuBLAS fp32.
4. **Phạm vi API**: không tool calling, không `response_format` qua HTTP, không logprobs, n = 1.
5. **Model nhỏ**: 0.5B–3B; ppl INT4 0.5B +14,7% — chưa đánh giá chất lượng theo nhiệm vụ.
6. **Vận hành**: một tiến trình, không HA; soak chỉ trên laptop.

## 23. Ngân hàng câu hỏi phỏng vấn

Trả lời không nhìn, rồi so với gợi ý.

**Nền tảng**
1. Vì sao decode memory-bound mà prefill compute-bound? *Gợi ý: cường độ ~1 vs ~T FLOP/byte; điểm gãy 34.*
2. Tính trần TPOT của 0.5B fp16 trên GTX 1650. *Gợi ý: 988 MB / 188,5 GB/s = 5,2 ms; đạt 6,3 (83%).*
3. KV cache mỗi token của Qwen2.5-0.5B bao nhiêu byte? *Gợi ý: 2 × 24 × 2 × 64 × 2 = 12 KB.*
4. GQA tiết kiệm gì? *Gợi ý: KV nhỏ hơn 7×; kernel decode đọc KV một lần cho 7 head Q.*

**Kernel**
5. Viết reduction đạt ~100% băng thông. *Gợi ý: grid-stride, float4, shuffle, một atomic/block.*
6. Softmax ổn định số; vì sao online không nhanh hơn ở đây? *Gợi ý: trừ max; lượt hai trúng L2.*
7. GEMV: vì sao một warp một hàng, nạp 16 byte? *Gợi ý: coalescing, ít lệnh, rút gọn bằng shuffle.*
8. Register tiling giảm gì? *Gợi ý: số lần đọc shared mỗi FMA; xung đột bank.*
9. Vì sao cuBLAS fp16 chậm 33× trên GTX 1650? *Gợi ý: HMMA trên TU117 ~10× chậm hơn HFMA2.*
10. FlashAttention tiết kiệm bộ nhớ thế nào? *Gợi ý: softmax online theo khối, không viết bảng n × n.*
11. Split-K trong decode attention: khi nào bật? *Gợi ý: ít block (batch nhỏ, ngữ cảnh dài); tắt ở ctx ≤ 256.*
12. Giải nén INT4 nhanh bằng gì? *Gợi ý: đóng gói xen kẽ + lop3 + trừ hằng số magic.*

**Engine**
13. Paged KV: công thức slot và lãng phí tối đa. *Gợi ý: table[p//B]·B + p%B; < 1 block/chuỗi.*
14. Preempt recompute vs swap? *Gợi ý: băng thông PCIe vs chi phí prefill lại.*
15. Vì sao continuous batching chỉ 4,57× chứ không 32×? *Gợi ý: batch 32 vượt điểm gãy 34 của máy này + attention tăng theo batch.*
16. CUDA Graph cần điều kiện gì? *Gợi ý: shape cố định (bucket), không cấp phát / H2D khi ghi, địa chỉ đầu vào cố định.*
17. Prefix cache: khi nào được xoá một block? *Gợi ý: refcount 0, là lá, LRU.*
18. Chunked prefill đánh đổi gì? *Gợi ý: ITL tốt hơn, TTFT prompt dài tệ hơn.*
19. Chứng minh speculative giữ phân phối. *Gợi ý: min(p, q) + max(0, p − q) = p.*
20. Khi nào speculative không đáng? *Gợi ý: c lớn, α nhỏ, batch lớn (tính hết rảnh).*

**Hệ thống**
21. Open-loop vs closed-loop. *Gợi ý: coordinated omission.*
22. 429 khác 503 thế nào với gateway? *Gợi ý: cả hai fallback được trước byte đầu; Retry-After.*
23. Ring vs tree all-reduce; công thức α–β. *Gợi ý: 2(N−1)α + 2(N−1)/N·nβ vs 2log₂N(α + nβ).*
24. Megatron TP cần bao nhiêu all-reduce mỗi layer, vì sao? *Gợi ý: 2; chia cột rồi chia hàng để không cần giao tiếp giữa hai matmul.*
25. Thiết kế phục vụ 70B cho 1 000 người dùng. *Gợi ý: KV > trọng số; TP trong node; xem drills/system-design.md.*
26. Engine của bạn thua llama.cpp/vLLM ở đâu? *Gợi ý: mục 19 — trả lời bằng số.*
27. Điểm yếu lớn nhất của dự án? *Gợi ý: mục 22 — nói trước khi bị hỏi.*
