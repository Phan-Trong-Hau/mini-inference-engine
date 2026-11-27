# So sánh công bằng: mini-inference-engine vs llama.cpp vs Ollama vs vLLM (khối 20)

Đo 2026-11-27 trên GTX 1650 GDDR6 4 GB (driver CUDA 13.2), laptop có trình duyệt và Zoom chạy nền (CPU không rảnh hoàn toàn — như nhau cho mọi engine). Mỗi engine chạy **một mình** trên GPU (driver kiểm VRAM < 300 MiB trước khi khởi động).

## Cấu hình (ai được chỉnh, chỉnh gì)

| Engine | Phiên bản | Model | Cấu hình |
|---|---|---|---|
| **ours** | v0.3 + khối 19–20 | Qwen2.5-0.5B-Instruct fp16 (safetensors HF) | **mặc định** của `python -m server` (max_batch 32, kernel tự viết, CUDA Graph) |
| llama.cpp | build 4c73444 (từ nguồn, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`) | GGUF **F16** convert từ đúng snapshot HF đó | `llamacpp`: mặc định `llama-server -ngl 99`; `llamacpp-np16`: **đã chỉnh** `-np 16 -c 32768` |
| Ollama | 0.40.16 | `mie-qwen05-f16` tạo từ **cùng file GGUF F16** | `ollama`: mặc định (một `ollama serve` riêng, không dùng service hệ thống vì service đặt NUM_PARALLEL=1, KV q8_0); `ollama-np16`: **đã chỉnh** `OLLAMA_NUM_PARALLEL=16` |
| vLLM | 0.34.0 (wheel PyPI, torch 2.14 cu130) | safetensors HF | gần mặc định: `--dtype half` (Turing không có bf16), `--max-model-len 2048`, `--gpu-memory-utilization 0.85` để vừa 4 GB; backend attention tự chọn TRITON_ATTN (FA2 cần sm ≥ 8.0) |

Cùng mức lượng tử: **fp16 ở mọi engine** (đường so sánh chính). Phụ: llama.cpp Q8_0/Q4_0 so với INT8/INT4 của mình ở mức một luồng (`llama-bench`).

## Lệnh tái tạo
```bash
# bên ngoài repo: llama.cpp, GGUF, vLLM venv, ollama create — xem docstring bench/compare_engines.py
uv run python -m bench.compare_engines          # → results/compare_engines.json, results/http-*-cmp-*.json
~/scratch-q4/llama.cpp/build/bin/llama-bench -m <gguf> -p 512 -n 128 -fa 0,1 -ngl 99 -r 5
```
Tải: `bench.http_load` open-loop Poisson, cùng lịch (seed), prompt 5–60 từ, đầu ra 32–128 token, `ignore_eos` (mọi engine trả đủ: số token nhận = yêu cầu ở mọi dòng), temperature 0, chat/completions stream.

## Kết quả qua HTTP (results/compare_engines.json)

| Engine | Tải | tok/s | TTFT p50 / p99 (s) | TPOT p50 / p99 (ms) | VRAM sau nạp |
|---|---|---|---|---|---|
| **ours** | 0,5 req/s | 30,0 | **0,052 / 0,109** | **6,7 / 8,9** | 3 404 MiB |
| | 4 req/s | **291,2** | **0,051 / 0,086** | **9,1 / 13,0** | |
| | 8 req/s | **486,4** | **0,093 / 0,865** | **40,1 / 54,6** | |
| llama.cpp mặc định | 0,5 | 29,7 | 0,184 / 0,441 | 14,8 / 32,7 | 1 480 |
| | 4 | 154,6 | 7,08 / 14,5 | 24,1 / 32,0 | |
| | 8 | 161,0 | 15,8 / 34,0 | 23,6 / 29,7 | |
| llama.cpp -np 16 | 0,5 | 29,7 | 0,200 / 0,573 | 14,9 / 36,5 | 1 448 |
| | 4 | 172,7 | 2,47 / 6,76 | 75,3 / 84,0 | |
| | 8 | 215,6 | 8,01 / 18,5 | 65,3 / 83,0 | |
| Ollama mặc định | 0,5 | 29,7 | 0,961 / 3,84 | 12,2 / 12,7 | 1 114 |
| | 4 | 69,9 | 31,8 / 54,5 | 12,3 / 12,7 | |
| | 8 | 76,4 | 43,6 / 87,1 | 12,3 / 12,9 | |
| Ollama NUM_PARALLEL=16 | 0,5 | 29,7 | 0,256 / 2,10 | 17,1 / 70,1 | 1 874 |
| | 4 | 130,5 | 11,3 / 15,8 | 82,7 / 164 | |
| | 8 | 211,8 | 8,06 / 19,4 | 67,7 / 82,8 | |
| vLLM | 0,5 | 23,3 | 0,540 / 0,723 | 189,8 / 195,8 | 2 332 |
| | 4 | 132,6 | 0,908 / 1,52 | 232,9 / 330,5 | |
| | 8 | 159,1 | 1,72 / 3,23 | 377,4 / 511,6 | |

(0,5 req/s: tok/s bị giới hạn bởi tải đến, không phải engine — mọi engine đều theo kịp; so TPOT/TTFT.)

## Một luồng, không qua HTTP (`llama-bench`, results/vllm_batch_cliff.json)

| | ours | llama.cpp |
|---|---|---|
| decode fp16 B=1 | 6,43 ms (150,6 tok/s, cổng Q3) | 11,2–11,5 ms (87–89 tok/s) |
| prefill 512 token fp16 | 168 ms (~3 050 tok/s, khối 9) | 1 083–1 096 ms (467–473 tok/s) |
| decode INT8 / Q8_0 | 3,78 ms (khối 14) | 4,80 ms (208 tok/s) |
| decode INT4 AWQ+head8 / Q4_0 | 2,91 ms | 4,03 ms (248 tok/s) |
| prefill Q8_0 / Q4_0 | **chưa đo** | 1 355–1 365 tok/s |

Phương pháp khác nhau (llama-bench tg = decode thuần ngữ cảnh rỗng; số của mình là bước decode trong engine), nên chỉ so thứ tự độ lớn.

## Vì sao — gốc rễ chung: HMMA trên TU117

**vLLM**: một request: TPOT **7,1 ms** (ngang mình). Hai request đồng thời trở lên: **~183 ms** — vách đá 26× (đo bằng N luồng httpx đồng thời, results/vllm_batch_cliff.json). Hình dạng giống hệt vách đá cuBLAS fp16 M = 1 → M ≥ 2 mà dự án đo ở tuần 6 (BASELINE mục 1) và giải thích ở khối 19 (HMMA chạy ~10× chậm hơn HFMA2 trên TU117). Giải thích hợp lý nhất: GEMM của vLLM đi qua cuBLAS/Triton chọn đường Tensor Core cho M ≥ 2. **Chưa xác minh bằng profiler** cho trường hợp batch (hồ sơ nsys chỉ lấy được ở một luồng) — bài tập 2 của guide khối 20.

**llama.cpp**: (1) prefill F16 467 tok/s — chậm ~6,5× mình — matmul F16 batch lớn đi qua cuBLAS (cùng bẫy); (2) `turing_mma_available()` trả true với mọi cc ≥ 7.5 nên FlashAttention/MMQ chọn kernel `mma` (ADR-0009 mục 3); (3) decode B=1 11,5 ms vs 6,4: không có CUDA Graph cho cả bước + kernel không fusion như mình (đoán, chưa profile). Với `-np 16`, TPOT nhảy 15 → 75 ms khi có nhiều slot cùng chạy — batch F16 lại qua cuBLAS.

**Ollama**: mặc định phục vụ **một chuỗi tại một thời điểm** trên máy này → TPOT đẹp (12,3 ms, một chuỗi, backend llama.cpp) nhưng TTFT p99 54–87 s vì hàng đợi. Chỉnh NUM_PARALLEL=16 → giống llama.cpp -np 16.

## Mình thua ở đâu (trung thực)
1. **VRAM**: mình giữ 3 404 MiB (pool KV cấp trước ~2,4 GB) so với 1,1–1,9 GB của llama.cpp/Ollama — trên 4 GB, không chạy chung được với ứng dụng GPU khác. Cấp KV theo nhu cầu là đánh đổi mình không làm.
2. **Độ phủ**: llama.cpp/Ollama chạy hàng trăm kiến trúc, mọi định dạng GGUF (K-quant, IQ), CPU offload; vLLM có tool calling, LoRA, multi-GPU thật. Mình chạy Qwen2 và 3 kích cỡ.
3. **Prefill lượng tử**: llama.cpp Q8_0/Q4_0 prefill 1 355 tok/s bằng MMQ (dp4a/mma); prefill của đường lượng tử bên mình chưa đo và không có kernel GEMM lượng tử riêng.
4. **Khởi động**: vLLM mất hàng chục giây (log: torch.compile 27 s + nạp + warmup); chưa đo chính xác cho từng engine.
5. Trên **GPU có Tensor Core** thật, mọi kết luận về hiệu năng ở trên có thể **đảo ngược**: lợi thế của mình đến từ việc né HMMA trên chip không có Tensor Core. Không đo được (ngân sách cloud 0).

## Công bằng: những gì có thể nghiêng về phía mình
- Mình biết máy này từ 47 tuần đo; llama.cpp/vLLM tự động chọn kernel theo cc (đúng với 99% GPU sm_75, sai với TU117).
- Bản "-np16" là mình chỉnh thay họ; có thể có cấu hình tốt hơn (ví dụ `-ub`, `--no-mmap`, ép không dùng FA) — **chưa thử**, ghi nhận.
- vLLM: không thử `--enforce-eager`, không thử backend FLEX_ATTENTION, không thử `VLLM_USE_TRITON_*` — có thể tránh được một phần vách đá.
