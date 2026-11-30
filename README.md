# Mini Inference Engine

**Inference server cho LLM, tự viết từ đầu tới tận kernel GPU.** Nó chạy model Qwen2.5 trên laptop GTX 1650 (4 GB) và có API tương thích OpenAI, nên mọi client OpenAI gọi được ngay.

Các phần lõi (forward pass, KV cache phân trang, scheduler continuous batching, kernel CUDA C++ cho GEMV, GEMM, attention và lượng tử hoá) đều tự viết. Không dùng vLLM, llama.cpp, flash-attn hay bitsandbytes. Mỗi phần có test so với chuẩn (HF transformers, PyTorch). Mỗi tối ưu có số đo trước và sau, kèm lời giải thích dựa trên **roofline đo được của chính máy này**.

## Vì sao có dự án này

Khi một LLM trả lời, nó sinh **từng token một**, và mỗi token phải đọc lại toàn bộ trọng số model từ bộ nhớ GPU. Vì vậy tốc độ phục vụ LLM bị quyết định chủ yếu bởi **băng thông bộ nhớ** và cách **xếp nhiều người dùng vào chung một lượt tính**, không phải bởi sức tính của GPU.

Dự án đi qua từng tầng của bài toán đó, từ đo phần cứng, viết kernel, quản lý bộ nhớ, lập lịch, cho tới phục vụ qua HTTP. Mục tiêu là hiểu nghề **AI Systems Engineer** tới tận gốc.

## Hoạt động thế nào

```
 client OpenAI / AIP-01 Gateway
        │  HTTP + SSE streaming
        ▼
 server (FastAPI, asyncio)      kiểm tham số · tokenize · hàng đợi (đầy → 429) · huỷ khi client ngắt
        │
        ▼
 engine (1 luồng điều khiển GPU)
   scheduler      mỗi bước: nhận request mới, trộn prefill + decode, preempt khi thiếu bộ nhớ
   KV cache       chia block 16 token, cấp phát động như bộ nhớ ảo (paged)
   model runner   Qwen2, CUDA Graphs cho bước decode
        │
        ▼
 kernel CUDA C++ tự viết   GEMV · GEMM · attention (prefill kiểu FlashAttention, decode paged)
                           RMSNorm · softmax · fused RoPE/residual · INT8/INT4 dequant
```

## Kết quả nổi bật

Đo trên GTX 1650 GDDR6 4 GB (Turing, không có Tensor Core). Lệnh tái tạo và điều kiện đo của từng số nằm trong [docs/PERF.md](docs/PERF.md).

| | Số đo |
|---|---|
| Băng thông bộ nhớ đo được (trần của máy) | 188,5 GB/s |
| Một bước decode, batch 1 | 6,27 ms, đạt **84% trần băng thông** |
| Thông lượng, continuous batching | **710 tok/s**, gấp 4,53 lần chạy tuần tự |
| Qua HTTP ở tải 4 request/s | Chờ token đầu p99 **0,102 s**, giữa hai token p99 13,4 ms |
| Độ đúng | 16/16 prompt cho kết quả giống hệt HF transformers |
| Model 3B lượng tử hoá INT4 | Chạy trong 4 GB VRAM (1,56 GB), 84 tok/s |
| Kernel reduction / GEMV / GEMM | 99,7% / 93–99% / 92–102% trần tương ứng |

**Phát hiện đáng kể:** trên chip này, cuBLAS fp16 chậm khoảng 33 lần với phép nhân nhiều hàng, vì nó chọn đường Tensor Core mà chip không thực sự có. Kernel tự viết thay thế nó là lý do chính đạt được các con số trên ([ADR-0002](docs/adr/0002-gemv-tu-viet-cho-linear-batch-nho.md)).

Các mục **chưa đạt** cũng được ghi rõ, ví dụ decode attention mới đạt 56% so với mục tiêu 60%: [docs/STATUS.md](docs/STATUS.md).

## Tiến độ

Dự án đi theo các mốc, xen kẽ giữa **viết kernel CUDA** và **xây engine**: kernel viết xong ở mốc trước được cắm vào engine và đo trong tải thật ở mốc sau.

| Mốc | Nội dung | Trạng thái |
|---|---|---|
| v0.1: Nền móng | Forward Qwen2, roofline, reduction/softmax/RMSNorm, KV phân trang, continuous batching, GEMV | Xong |
| v0.2: Kernel trên đường nóng | Server OpenAI, Grafana/Jaeger, GEMM, CUDA Graphs, attention, fusion, so với Triton | Xong |
| v0.3: Lượng tử hoá và thuật toán phục vụ | INT8/INT4, sampling trên GPU, prefix cache, chunked prefill, speculative decoding, JSON | Xong (tag v0.3; speculative 1,21× < mục tiêu 1,3×) |
| v1.0: Mở rộng và so sánh | Tensor Core, nhiều GPU, so với llama.cpp/Ollama/vLLM, cắm vào AIP-01 Gateway | Xong (tag v1.0; Tensor Core và multi-GPU chỉ lý thuyết + mô phỏng, phần cloud NOT DONE) |

## Chạy thử

Cần: Linux, GPU NVIDIA (đã thử trên sm_75), [uv](https://docs.astral.sh/uv/), CUDA Toolkit 13.2 ở `/usr/local/cuda-13.2` ([ADR-0001](docs/adr/0001-cuda-toolkit-13-2.md)).

```bash
uv sync                                          # cài môi trường
uv run pytest                                    # toàn bộ test: khớp HF, kernel, server
uv run python -m server --port 8000              # chạy server OpenAI-compatible
make -C csrc && uv run python -m bench.roofline  # đo roofline của máy bạn
uv run python -m bench.throughput                # tuần tự so với continuous batching
```

Gọi thử khi server đang chạy:

```bash
curl -N localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"Xin chào"}],"stream":true}'
```

Tắt Ollama hoặc các app khác đang dùng GPU trước khi đo. Cách đo chuẩn: [docs/BENCHMARK.md](docs/BENCHMARK.md).

## Demo

Giao diện web chạy trên chính engine: chat stream, nút bơm tải tới 64 người dùng ảo với biểu đồ thông lượng, batch, KV cache và nhiệt GPU theo thời gian thực, cùng các biểu đồ số đo đọc thẳng từ `results/`.

```bash
cd demo && npm install && npm run build && cd ..   # lần đầu
uv run python -m server --port 8000 --demo         # rồi mở http://localhost:8000/demo/
```

Kịch bản trailer 60 giây và bản trình bày 15 phút: [docs/DEMO.md](docs/DEMO.md).

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `engine/` | Model Qwen2, KV cache phân trang, scheduler, sampling, tokenizer, CUDA Graphs |
| `csrc/` | Kernel CUDA C++ (`kernels/`) và microbenchmark phần cứng (`bench/`) |
| `server/` | Server HTTP tương thích OpenAI |
| `quant/` | Lượng tử hoá INT8 / INT4 |
| `kernels_triton/` | Bản Triton để so sánh với CUDA |
| `bench/`, `tools/` | Bộ đo hiệu năng, bộ tải open-loop, công cụ profile |
| `demo/` | Giao diện demo (React, shadcn/ui, TanStack Query, Recharts) |
| `deploy/` | Docker compose cho Prometheus, Grafana, Jaeger |
| `tests/` | Test |
| `results/` | Kết quả đo dạng JSON |
| `docs/` | Tài liệu: đặc tả, kiến trúc, ADR, số đo, ghi chú kỹ thuật, bài viết |

## Tài liệu

- [SPEC](docs/SPEC.md): yêu cầu, API và định nghĩa các số đo (TTFT, TPOT, MBU…).
- [ARCHITECTURE](docs/ARCHITECTURE.md): các khối ghép với nhau ra sao, vòng đời một request, bố trí bộ nhớ KV.
- [PERF](docs/PERF.md) · [BENCHMARK](docs/BENCHMARK.md) · [STATUS](docs/STATUS.md): số đo, cách đo, phần đạt và chưa đạt.
- [ADR](docs/adr/): các quyết định thiết kế và lý do. [Ghi chú kỹ thuật](docs/notes/): roofline, GEMV, GEMM, attention, so sánh với vLLM/llama.cpp.
- [Case study](docs/case-study.md) và [bài viết](docs/articles/): roofline, GEMV, paged attention, INT4.

## Liên quan

Engine được thiết kế để cắm vào **AIP-01 LLM Gateway** (repo `llm-gateway`) như một nhà cung cấp model tự host.
