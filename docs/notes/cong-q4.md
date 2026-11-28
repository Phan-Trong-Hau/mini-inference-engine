# Cổng cuối (tuần 52, v1.0): đo lại toàn bộ

Máy: GTX 1650 4 GB, CUDA 13.2, torch 2.15.0+cu132; đo 2026-11-28 ngay sau soak 8 giờ (GPU 44 → 71 °C khi đo, throttle công suất 0x4). Lệnh chạy nối tiếp trong một script; nhật ký ở results/raw/.

## 1. Đường fp16 (Qwen2.5-0.5B) — không hồi quy

| Đo | Cổng Q3 | **Cổng Q4 (v1.0)** | Lệnh |
|---|---|---|---|
| Tuần tự 16 × 128 | 150,6 tok/s, TPOT 6,43 ms | **156,7 tok/s, 6,17 ms** | `uv run python -m bench.throughput --n 16 --max-tokens 128 --out results/throughput_q4gate.json` |
| Continuous batching 16 | 687,8 (4,57×) | **710,3 (4,53×)** | như trên |
| Bước decode B=1 / B=32 (ctx 200) | 6,54 / 44,4 ms | **6,27 ms (MBU 83,9%) / 43,3 ms** | `uv run python -m bench.step_time --tag=-q4gate` |
| Prefill 512 / 2 048 | — / 679 ms | 138 / 662 ms | như trên |
| Open-loop 4 req/s CB (trong tiến trình) | TTFT p99 0,116 s, 261 tok/s | **TTFT p99 0,113 s, 262 tok/s**, goodput 100% | `uv run python -m bench.loadgen --mode continuous --rate 4 --n 32 --seed 0 --tag=-q4gate` |
| HTTP 4 req/s, 64 req | 290,0; TTFT p99 0,108 s; TPOT p99 14,5 ms | **291,5; 0,102 s; 13,4 ms**; 0 lỗi 429 | `uv run python -m server` + `bench.http_load --rate 4 --n 64 --seed 0 --tag=-q4gate` |
| Khớp HF fp32 16 × 32 token | 16/16 | **16/16** | `uv run python -m tools.gpu_agreement --custom-kernels --engine` |

Số hơi tốt hơn Q3 (+4% tuần tự) là do nhiệt độ lúc đo thấp hơn (44 °C lúc bắt đầu so với 53 °C), không có thay đổi mã trên đường nóng trong Q4.

## 2. Mới trong Q4

| Mục | Số | Nguồn |
|---|---|---|
| Tensor Core trên TU117 | mma.sync/WMMA đúng 0/1M sai, **581–686 GFLOP/s vs HFMA2 6 104** | khối 19, `results/tensor_core.txt` |
| So sánh fp16 4 req/s | ours 291 tok/s, TTFT p99 0,086 s; llama.cpp 155–173, Ollama 70–131, vLLM 133 tok/s | khối 20, `results/compare_engines.json` |
| vLLM ≥ 2 request | 7,1 → 183 ms/token | khối 20, `results/vllm_batch_cliff.json` |
| TP = 2 mô phỏng | khớp TP = 1 ≤ 2e-4; ring/tree đúng N = 2..5 | khối 21, `tests/test_dist.py` |
| Gateway fallback | 37/40 fallback khi quá tải, 40/40 ok; SIGKILL → stream_interrupted | khối 22, llm-gateway `bench/results/gameday_mini_engine.json` |
| Soak 8 giờ | 26 086 ok, 0 lỗi, VRAM phẳng sau 3,9 giờ, RSS+swap +0,3% | khối 22, `results/soak/` |
| Nhiệt | −0,8% tok/s từ 60 → 74 °C | khối 22, `results/thermal.json` |

## 3. Tự phỏng vấn cuối (CHO NGƯỜI LÀM)
Câu hỏi: docs/GIAI-THICH.md mục 23 (27 câu); bài kernel bấm giờ: drills/README.md; system design: drills/system-design.md.
