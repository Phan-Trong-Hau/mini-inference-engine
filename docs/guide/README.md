# Hướng dẫn theo khối

Mỗi khối có một bài hướng dẫn viết ngay sau khi làm xong: đã xây gì, cơ chế chính xác (có trỏ `file:dòng`), vì sao không làm đơn giản hơn, số đo thật kèm lệnh tái tạo, bẫy đã gặp, bài tập tự làm lại, câu hỏi phỏng vấn.

Cấu trúc mỗi khái niệm: **Hình dung** (ví von) → **Cơ chế** (công thức, code) → **Vì sao không làm đơn giản hơn** → **Kiểm chứng** (lệnh và số đo).

| Khối | Tuần | Bài | Trạng thái |
|---|---|---|---|
| 1 (E) | 1–2 | [Qwen2 và forward pass](khoi-01-qwen2-forward.md) | Xong |
| 2 (C) | 3–4 | [GPU từ bên trong: toolkit, microbenchmark, roofline](khoi-02-gpu-tu-ben-trong.md) | Xong |
| 3 (E) | 5–6 | [KV cache, sampling, tokenizer an toàn, bộ tải open-loop, BASELINE](khoi-03-kv-cache-sampling-do-dac.md) | Xong |
| 4 (C) | 7–8 | [Reduction, warp shuffle, softmax, RMSNorm, PyTorch extension](khoi-04-reduction-softmax-rmsnorm.md) | Xong |
