# Demo

Có hai bản demo, dùng chung một giao diện web và một câu chuyện:

- **Trailer 30–60 giây** cho người lướt qua (nhà tuyển dụng, người xem GitHub).
- **Bản 10–15 phút** cho người làm kỹ thuật. Quay thành video, và dùng chính video đó làm dự phòng khi trình bày trực tiếp.

## 1. Chạy giao diện demo

Lần đầu (cần Node.js ≥ 20):

```bash
cd demo && npm install && npm run build && cd ..
```

Mỗi lần demo:

```bash
uv run python -m server --port 8000 --demo
# mở http://localhost:8000/demo/
```

Server tự phục vụ bản build trong `demo/dist` ở đường dẫn `/demo`. Khi sửa giao diện, chạy `cd demo && npm run dev` rồi mở http://localhost:5173/demo/. Lệnh dev chuyển tiếp `/v1` tới server ở cổng 8000.

Trang có 2 tab. Tab Live dùng hết màn hình: chat ở cột trái, mọi thứ diễn ra bên trong engine ở bên phải, nên vừa chat vừa xem được.

| Tab | Nội dung | Nguồn số liệu |
|---|---|---|
| Live | Chat stream qua SDK `openai`; bơm tải 1–64 người dùng ảo; thông lượng, batch, hàng đợi, KV, nhiệt; 32 ô batch (prefill/decode), từng bước GPU, bảng từng request (đã sinh, block KV, chờ token đầu, chữ đang viết) | `/v1/chat/completions`, `/v1/demo/stats` (500 ms), `/v1/demo/load`, `/v1/demo/inside` (300 ms; luồng engine chỉ chụp trạng thái khi có người xem) |
| Reports | **Thời gian thực** (60 s gần nhất): tok/s, request/s, TTFT/TPOT/trọn request p50 và p99, 429, huỷ, so với số đã ghi. **Số đã ghi**: roofline, decode theo batch, so với llama.cpp/Ollama/vLLM, soak 8 giờ, nhiệt | `/v1/demo/stats` → `window`; `results/*.json` đọc lúc build |

Người dùng ảo chạy **trong server** (`server/demo_load.py`), không chạy trong trình duyệt. Lý do là trình duyệt chỉ mở khoảng 6 kết nối HTTP/1.1 tới một máy, nên 32 người dùng ảo từ trình duyệt chỉ thành 6 request đồng thời. Request của người dùng ảo vẫn đi trọn đường HTTP, hàng đợi và scheduler như client thật. Trang `/demo` và các endpoint `/v1/demo/*` chỉ bật khi chạy với `--demo`, và `--demo` chỉ chấp nhận `--host` loopback. Tab Live chỉ hiện chữ đang viết của request do chính UI demo hoặc người dùng ảo gửi (header `x-mie-demo: 1`); request của client khác chỉ hiện số liệu, không hiện nội dung.

### Chuẩn bị trước khi quay hoặc trình bày

- Cắm sạc. Tắt Ollama và các app khác đang dùng GPU (`nvidia-smi` phải gần 0 MiB trước khi bật server).
- Bật server trước 1 phút, gửi một câu chat để GPU "nóng". Lần đầu chạy bao giờ cũng chậm hơn.
- Trình duyệt toàn màn hình, zoom 110–125% để chữ đọc được trên video.
- Mở sẵn tab thứ hai là repo GitHub.

## 2. Trailer 30–60 giây

Không cần lời thuyết minh: chữ trên màn hình cộng nhạc nền. Quay ở 1920×1080.

| Giây | Hình | Chữ trên màn hình |
|---|---|---|
| 0–4 | Tiêu đề trang, logo | "Tôi tự viết một LLM inference server, tới tận kernel GPU." |
| 4–12 | Tab Live: gõ câu hỏi, chữ chảy ra | "Qwen2.5 · API giống OpenAI · laptop GTX 1650, 4 GB" |
| 12–24 | Bấm **Bắt đầu** với 32 người dùng; biểu đồ tok/s vọt lên, batch lên 32 | "32 người dùng cùng lúc → ~650 tok/s" |
| 24–34 | Tab Reports, biểu đồ so sánh | "Nhanh hơn llama.cpp, Ollama, vLLM trên cùng máy: 291 vs 70–173 tok/s" |
| 34–44 | Roofline, rồi soak 8 giờ | "Decode đạt 84% trần băng thông · 8 giờ, 26.086 request, 0 lỗi" |
| 44–52 | Tab Live: 32 ô batch nhấp nháy, bảng request đang viết | "GEMV, GEMM, attention, INT4: CUDA C++ tự viết. Không vLLM, không flash-attn." |
| 52–60 | Link repo | "github.com/…/mini-inference-engine" |

Mẹo: quay từng cảnh riêng, mỗi cảnh dư 3–5 giây, rồi cắt ghép. Phần biểu đồ tok/s cần khoảng 10 giây sau khi bấm Bắt đầu mới lên đỉnh, nên bắt đầu bơm tải trước khi bấm quay.

## 3. Bản 10–15 phút: câu chuyện cho người kỹ thuật

Mạch kể: **bài toán → đo trần → vì sao phải tự viết → engine → kết quả → chỗ chưa đạt**. Mỗi cảnh ghi: màn hình, lời nói chính, câu hỏi người xem hay hỏi.

### Cảnh 1 (0:00–1:30): Mở bằng kết quả
- **Màn hình:** tab Live. Gửi một câu chat, rồi bơm 32 người dùng.
- **Nói:** "Đây là inference server tôi tự viết cho Qwen2.5, chạy trên laptop GTX 1650 4 GB. Nó nói chuyện bằng API của OpenAI. Giờ tôi cho 32 người dùng cùng lúc: thông lượng lên khoảng 650 token/giây, và mỗi người vẫn nhận token đều. Mười lăm phút tới tôi giải thích vì sao làm được, từ tầng kernel GPU trở lên."
- Để tải chạy tiếp trong nền suốt cảnh 2.

### Cảnh 2 (1:30–4:00): Bài toán là băng thông, không phải sức tính
- **Màn hình:** tab Reports → Roofline.
- **Nói:**
  - Mỗi token sinh ra phải đọc lại toàn bộ ~1 GB trọng số. Tôi tự viết microbenchmark để đo trần của máy: 188,5 GB/s bộ nhớ, 6.390 GFLOP/s fp16.
  - Decode batch 1 có cường độ ~1 FLOP/byte, nằm sâu bên trái điểm gãy, nên chỉ băng thông là quan trọng. Trần lý thuyết là 5,27 ms/token. Bản PyTorch thuần mất 19 ms.
  - Chỉ vào các chấm decode B=4, 16, 64: gộp nhiều người dùng vào một lượt đọc trọng số làm cường độ tăng gần như miễn phí. Đây là lý do có continuous batching.
- **Hay bị hỏi:** "Sao không dùng Tensor Core?" → GTX 1650 có lệnh HMMA nhưng không có phần cứng Tensor Core thật. Tôi đã viết kernel WMMA và `mma.sync` để kiểm chứng: đúng số nhưng chỉ 600 GFLOP/s so với 6.100 của half2 (khối 19).

### Cảnh 3 (4:00–6:30): Phát hiện khiến phải tự viết kernel
- **Màn hình:** mở `docs/adr/0002-*.md` trên GitHub, rồi quay lại tab Reports → Decode theo batch.
- **Nói:**
  - Với nhiều hơn một hàng, cuBLAS fp16 chọn đường Tensor Core mà chip không có, nên chậm 33 lần. Không có kernel tự viết thì continuous batching vô dụng trên máy này.
  - Tôi tự viết GEMV half2 (93–99% trần), GEMM register tiling với HFMA2 (92–102% trần FFMA), attention prefill kiểu FlashAttention, paged decode attention có split-K, rồi fuse RoPE, residual, RMSNorm. Số kernel mỗi bước từ 1.054 xuống 237, cộng CUDA Graphs.
  - Chỉ vào biểu đồ Decode theo batch: batch 1 đạt 84% trần, 6,27 ms.

### Cảnh 4 (6:30–9:00): Engine: bộ nhớ và lập lịch
- **Màn hình:** tab Live. Tải vẫn đang chạy. Chỉ vào 32 ô batch, hàng đợi, biểu đồ từng bước và bảng từng request.
- **Nói:**
  - KV cache chia block 16 token, cấp phát như bộ nhớ ảo. Không phải đặt trước chỗ cho độ dài tối đa, nên nhét được nhiều người dùng hơn.
  - Mỗi bước, scheduler nhận người mới, trộn prefill với decode, chia prompt dài thành khúc. Thiếu bộ nhớ thì preempt và tính lại. Đầy hàng đợi thì trả 429, không bao giờ OOM.
  - Thử ngay: kéo lên 64 người dùng. Batch đứng ở 32, phần dư nằm trong hàng đợi, tok/s không sụp.
- **Hay bị hỏi:** "Prefix cache?" → radix tree, chờ token đầu giảm 86% khi các request dùng chung system prompt (khối 16).

### Cảnh 5 (9:00–11:30): So sánh công bằng và vận hành
- **Màn hình:** tab Reports → so sánh, rồi soak.
- **Nói:**
  - Cùng file model, cùng bộ tải open-loop Poisson. Mỗi engine đo cả mặc định lẫn đã chỉnh. Ở 4 request/s: 291 tok/s, chờ token đầu p99 0,09 s. Các engine kia 70–173 tok/s, p99 từ 1,5 đến 54 s.
  - Chỗ thua, nói thẳng: tốn VRAM nhất (3,4 GB), chỉ chạy Qwen2, chưa có prefill lượng tử hoá. vLLM có "vách đá" khi ≥ 2 request trên chip này, nhiều khả năng cùng lỗi Tensor Core, nhưng tôi chưa profile để khẳng định.
  - Soak 8 giờ: 26.086 request, 0 lỗi, VRAM phẳng sau giờ thứ 4, nóng từ 60 lên 74 °C chỉ mất 0,8% tốc độ.

### Cảnh 6 (11:30–13:30): Chưa đạt và học được gì
- **Màn hình:** `docs/STATUS.md` trên GitHub, mục chưa đạt / NOT DONE.
- **Nói:**
  - Speculative decoding 1,21× (mục tiêu 1,3×), vì trên 4 GB chỉ vừa cặp 1.5B INT8 / 0.5B INT4 và model nháp quá đắt.
  - CUDA Graphs −18% (mục tiêu −30%), decode attention 56% băng thông (mục tiêu 60%).
  - Tensor Core và 2 GPU thật cần GPU thuê, nên mới làm lý thuyết và mô phỏng.
  - Bài học lớn nhất: đo trần trước khi tối ưu, và luôn đo lại kernel trong engine thật.

### Cảnh 7 (13:30–15:00): Kết
- **Màn hình:** dừng tải, mở repo GitHub: README, `docs/case-study.md`, `docs/PERF.md`.
- **Nói:** "Mọi con số đều có lệnh tái tạo trong PERF.md. Code, 24 bài hướng dẫn và ADR đều ở repo này."

### Khi trình bày trực tiếp
- Nếu engine không lên hoặc GPU bận: phần Số đã ghi ở tab Reports vẫn chạy không cần engine. Chuyển sang video đã quay cho cảnh 1 và 4.
- Câu trả lời chat của model 0.5B có thể sai nội dung. Nói trước: "thứ cần xem là tốc độ, không phải độ thông minh của model nhỏ".
