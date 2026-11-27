# Khối 20 (tuần 42–43): So sánh công bằng với llama.cpp, Ollama, vLLM — và đọc mã của họ

> Mục tiêu khối: cùng model, cùng mức lượng tử, cùng bộ tải open-loop; nói rõ thắng ở đâu, thua ở đâu, vì sao; đọc scheduler vLLM, radix cache SGLang, kernel CUDA llama.cpp. Nghiệm thu: mọi số có lệnh tái tạo. Kết quả: trên GTX 1650, ở fp16, engine của mình **TPOT p50 6,7 ms vs 12,2–17,1 (llama.cpp/Ollama) và 190 (vLLM)**; ở 4 req/s **291 tok/s, TTFT p99 0,086 s** so với 70–173 tok/s và TTFT p99 1,5–54 s. Gốc rễ: cả ba engine kia rơi vào **vách đá HMMA** của chip không có Tensor Core khi batch ≥ 2 (vLLM: 7,1 → 183 ms/token). Mình **thua** về VRAM (3,4 vs 1,1–1,9 GB), độ phủ model/định dạng và chưa có prefill lượng tử. Chi tiết: [notes/so-sanh-engine.md](../notes/so-sanh-engine.md), [ADR-0009](../adr/0009-doc-ma-vllm-sglang-llamacpp.md).

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `bench/compare_engines.py` | khởi động từng engine (một mình trên GPU), chờ sẵn sàng, chạy `bench.http_load` ở 0,5 / 4 / 8 req/s, tắt; ghi cấu hình "mặc định" vs "đã chỉnh" |
| `bench/http_load.py` | thêm đếm **token nhận / yêu cầu** (engine khác có thể dừng sớm ở EOS → tok/s không so được) |
| `results/compare_engines.json`, `results/http-*-cmp-*.json` | số đo |
| `results/vllm_batch_cliff.json` | TPOT vLLM theo số request đồng thời; `llama-bench` F16/Q8_0/Q4_0 |
| `docs/notes/so-sanh-engine.md` | bảng, giải thích, chỗ thua, chỗ có thể nghiêng về phía mình |
| `docs/adr/0009-...` | đọc mã: scheduler vLLM v1, radix cache SGLang, mmvq/fattn llama.cpp |

Bên ngoài repo (`~/scratch-q4/`, không commit): llama.cpp build từ nguồn (commit 4c73444; cần `uvx cmake` và `CC=/usr/bin/gcc` vì `~/.local/bin/cc` không phải trình biên dịch C), GGUF F16 convert từ đúng snapshot HF, venv vLLM 0.34.0.

## 1. Thế nào là "công bằng"

### Hình dung
Thi chạy: cùng đường đua (model, prompt, lịch gửi), cùng giày (fp16), và nếu mình được buộc dây giày kỹ thì đối thủ cũng phải được — hoặc ghi rõ là không.

### Cơ chế
- **Cùng trọng số**: GGUF F16 convert từ đúng snapshot HF mà engine của mình nạp; Ollama nạp **cùng file GGUF** đó.
- **Cùng tải**: lịch Poisson cố định theo seed, `ignore_eos` để mọi engine sinh đủ số token (kiểm: token nhận = yêu cầu ở **mọi** dòng — Ollama OpenAI-compat vẫn tôn trọng `ignore_eos` ở bản này).
- **Mặc định và đã chỉnh, cả hai**: llama.cpp/Ollama mặc định phục vụ ít chuỗi song song; mình chạy thêm bản `-np 16` / `NUM_PARALLEL=16` và ghi là "đã chỉnh".
- **Một mình trên GPU**: driver kiểm VRAM < 300 MiB trước mỗi engine; dùng `ollama serve` riêng của người dùng (service hệ thống có cấu hình riêng của chủ máy: NUM_PARALLEL=1, KV q8_0).

### Vì sao không làm đơn giản hơn
So số của mình (đã tune 47 tuần) với số mặc định của họ rồi kết luận "nhanh hơn N×" là bẫy khối này nêu đích danh. Và so tok/s khi engine kia dừng sớm ở EOS là so hai khối lượng việc khác nhau.

### Kiểm chứng
`uv run python -m bench.compare_engines` (≈ 25 phút).

## 2. Kết quả chính (fp16, qua HTTP)

| | ours | llama.cpp (mặc định / -np16) | Ollama (mặc định / np16) | vLLM |
|---|---|---|---|---|
| TPOT p50, 0,5 req/s | **6,7 ms** | 14,8 / 14,9 | 12,2 / 17,1 | 189,8 |
| tok/s, 4 req/s | **291,2** | 154,6 / 172,7 | 69,9 / 130,5 | 132,6 |
| TTFT p99, 4 req/s | **0,086 s** | 14,5 / 6,76 | 54,5 / 15,8 | 1,52 |
| tok/s, 8 req/s | **486,4** | 161,0 / 215,6 | 76,4 / 211,8 | 159,1 |
| VRAM | 3 404 MiB | 1 480 / 1 448 | 1 114 / 1 874 | 2 332 |

## 3. Vách đá HMMA ở vLLM — một thí nghiệm 20 dòng
N luồng httpx đồng thời, mỗi luồng 64 token: TPOT **7,1 ms (N = 1)** → **180–192 ms (N = 2, 4, 8)**. Hình dạng y hệt cuBLAS fp16 M = 1 → M ≥ 2 ở tuần 6. Khối 19 đo lệnh HMMA trên TU117 chậm ~10× HFMA2 — đủ giải thích. Lưu ý trung thực: **chưa có profiler xác nhận** ở trường hợp batch (bài tập 2).

## 4. Đọc mã (tuần 43) — tóm tắt ADR-0009
- **vLLM scheduler**: không có pha prefill/decode; mỗi request chỉ có `num_computed_tokens` — chunked prefill, prefix cache, speculative đều là "còn bao nhiêu token cần tính". Preempt `running[-1]`.
- **SGLang radix cache**: tách cạnh khi khớp một phần (`_split_node`), khoá cả đường đi (`inc_lock_ref`), evict lá bằng heap. Mình: cây theo block 16, gần vLLM-hash hơn về hành vi.
- **llama.cpp**: GEMV lượng tử hoá cả activation (q8_1 + `dp4a`), nhiều cột đích dùng chung một lần đọc trọng số, biến thể gộp gate; `turing_mma_available()` true với mọi cc ≥ 7.5 → chọn kernel mma trên GTX 1650.

## 5. Bẫy đã gặp thật
1. **`pkill -f "vllm serve"` giết luôn shell đang chạy lệnh** (dòng lệnh của shell chứa chính chuỗi đó). Dùng PID hoặc script riêng.
2. **Đo vLLM lúc máy đang build llama.cpp** (load 13): số TPOT 250 ms đầu tiên bị bỏ, đo lại khi máy rảnh — nhưng hoá ra vách đá là thật, không phải do CPU bận. Bài học: loại nhiễu trước, rồi mới tin hoặc không tin con số.
3. Service Ollama hệ thống có cấu hình riêng của chủ máy — "mặc định" phải là một tiến trình sạch.
4. Ollama tạo model ở kho của tiến trình đang chạy (`/usr/share/ollama` cho service, `~/.ollama` cho người dùng) — phải `ollama create` lại cho server riêng.

## 6. Bài tập cho bạn
1. Chạy lại toàn bộ: `uv run python -m bench.compare_engines --engines ours,vllm` rồi so với bảng mục 2 (lệch > 10% → tìm nguyên nhân: nhiệt độ? app nền?).
2. Xác minh vách đá vLLM bằng nsys: `nsys profile -t cuda --trace-fork-before-exec=true -o vllm2 ~/scratch-q4/vllm/.venv/bin/vllm serve ...`, gửi 2 request đồng thời, `nsys stats --report cuda_gpu_kern_sum vllm2.nsys-rep` — tìm kernel tên chứa `s1688` / `hmma` / `cutlass` và thời gian của nó.
3. Thử cứu llama.cpp: `-fa off`, `-ub 1`, build với `-DGGML_CUDA_FORCE_MMQ=ON`; đo lại `-np 16` ở 4 req/s.
4. Thêm hàng INT4 vào so sánh HTTP: cần server của mình hỗ trợ `--quant 4` (chưa có — bài tập lớn).

## 7. Câu hỏi phỏng vấn
1. Làm sao so sánh công bằng hai inference engine? *Gợi ý: cùng trọng số, lượng tử, tải open-loop seed cố định, ignore_eos + kiểm số token, mặc định và đã chỉnh cho cả hai, một mình trên GPU.*
2. Vì sao engine tự viết thắng vLLM trên máy này, và có thắng trên A100 không? *Gợi ý: vách HMMA trên TU117; trên A100 gần như chắc chắn thua.*
3. Ollama mặc định có TPOT tốt hơn llama.cpp -np16 nhưng TTFT tệ hơn 4×: giải thích. *Gợi ý: một chuỗi một lúc → bước nhỏ nhưng hàng đợi dài.*
4. Scheduler vLLM v1 biểu diễn chunked prefill và speculative thế nào? *Gợi ý: num_computed_tokens đuổi theo num_tokens_with_spec.*
5. Radix tree vs bảng băm block cho prefix cache? *Gợi ý: khớp từng token vs từng block; độ phức tạp code.*
6. llama.cpp lượng tử hoá activation trong mmvq — lợi và hại? *Gợi ý: dp4a số nguyên, 4 MAC/lệnh; thêm sai số q8_1.*
7. Engine của bạn thua ở đâu? *Gợi ý: VRAM 3,4 GB, độ phủ, prefill lượng tử.*
