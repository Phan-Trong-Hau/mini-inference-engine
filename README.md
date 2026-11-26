# Mini Inference Engine

Tự viết một inference server LLM nhỏ (Qwen2.5, CUDA C++ + PyTorch) để học sâu AI Systems: KV cache phân trang, continuous batching, kernel GPU, lượng tử hoá. Engine sẽ cắm vào AIP-01 LLM Gateway như một nhà cung cấp mới.

- Kế hoạch 52 tuần (hai mạch CUDA C++ và engine xen kẽ theo khối 2 tuần): [docs/PLAN.md](docs/PLAN.md)
- Thiết kế: [docs/superpowers/specs/2026-11-26-mini-inference-engine-design.md](docs/superpowers/specs/2026-11-26-mini-inference-engine-design.md)
- Trạng thái: docs và kế hoạch đã chốt ([docs/STATUS.md](docs/STATUS.md)); chưa bắt đầu tuần 1. Có bản code nháp làm tài liệu tham khảo.
