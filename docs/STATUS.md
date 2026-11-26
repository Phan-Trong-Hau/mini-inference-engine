# Trạng thái

“Xong” = đã chạy lệnh ở cột bằng chứng, đạt nghiệm thu trong weeks/, và tự giải thích được.

## Hiện tại (2026-11-26): chưa bắt đầu chính thức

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
| 1 | `render_chat` nối chuỗi rồi encode, nên nội dung chứa `<|im_start|>` thành token đặc biệt thật | Người dùng giả vai system/assistant | Khối 3, tuần 5 |
| 2 | `add_request` không kiểm ID token nằm trong `[0, vocab_size)` | ID sai làm lỗi CUDA, sập cả tiến trình phục vụ mọi người | Khối 3, tuần 5 |
| 3 | Chuỗi đứng một mình cần nhiều block hơn pool bị preempt mãi; max_model_len không kẹp theo dung lượng KV | Scheduler kẹt vòng lặp vô hạn | Khối 5, tuần 10 |

## Theo tuần

| Tuần | Trạng thái | Bằng chứng | Còn thiếu |
|---|---|---|---|
| 1–52 | Chưa bắt đầu | | |
