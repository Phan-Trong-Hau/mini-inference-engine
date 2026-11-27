# Mini Inference Engine

Tự viết một inference server LLM nhỏ (Qwen2.5, CUDA C++ + PyTorch) để học sâu AI Systems: KV cache phân trang, continuous batching, kernel GPU, lượng tử hoá. Engine sẽ cắm vào AIP-01 LLM Gateway như một nhà cung cấp mới.

- Kế hoạch 52 tuần (hai mạch CUDA C++ và engine xen kẽ theo khối 2 tuần): [docs/PLAN.md](docs/PLAN.md)
- Thiết kế: [docs/superpowers/specs/2026-11-26-mini-inference-engine-design.md](docs/superpowers/specs/2026-11-26-mini-inference-engine-design.md)
- Trạng thái: **v0.1 (cổng Q1)** — [docs/STATUS.md](docs/STATUS.md). Hướng dẫn từng khối: [docs/guide/](docs/guide/README.md). Số đo: [BASELINE](docs/BASELINE.md), [PERF](docs/PERF.md).

Chạy nhanh:
```
uv run pytest                              # test (CPU fp32 khớp HF + kernel GPU)
make -C csrc && uv run python -m bench.roofline   # roofline của máy
uv run python -m bench.throughput          # tuần tự vs continuous batching
```
Cần CUDA Toolkit 13.2 ở /usr/local/cuda-13.2 (ADR-0001).
