# Mini Inference Engine

Tự viết một inference server LLM nhỏ (Qwen2.5, PyTorch + Triton) để học sâu AI Systems: KV cache phân trang, continuous batching, kernel GPU, lượng tử hoá. Engine sẽ cắm vào AIP-01 LLM Gateway như một nhà cung cấp mới.

- Kế hoạch 52 tuần: [docs/PLAN.md](docs/PLAN.md)
- Trạng thái: **mới bắt đầu.** Đã có bản nháp engine (forward Qwen2, KV phân trang, scheduler continuous batching) và test khớp HF trên CPU fp32 (`uv run pytest`). Chưa đo GPU, chưa có server.
