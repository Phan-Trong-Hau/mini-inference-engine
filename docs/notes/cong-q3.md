# Cổng Q3 (tuần 39, v0.3): đo lại toàn bộ

Máy: GTX 1650 4 GB, CUDA 13.2. Nhiệt độ khi đo engine 53 → 77 °C, xung cuối 1 605 MHz, throttle 0x4 (giới hạn công suất) — các số fp16 thấp hơn cổng Q2 1–3% là do đó, không phải hồi quy (cùng code đường fp16, kernel không đổi).

## 1. Đường fp16 (Qwen2.5-0.5B) — không hồi quy

| Đo | Cổng Q2 | **Cổng Q3** | Lệnh |
|---|---|---|---|
| Tuần tự 16 × 128 | 154,4 tok/s, TPOT 6,27 ms | **150,6 tok/s, 6,43 ms** | `uv run python -m bench.throughput --n 16 --max-tokens 128 --out results/throughput_q3gate.json` |
| Continuous batching 16 | 690,0 (4,47×) | **687,8 (4,57×)** | như trên |
| Bước decode B=1 / B=32 (ctx 200) | 6,33 / — ms | 6,54 / 44,4 ms (MBU 80%) | `uv run python -m bench.step_time --tag=-q3gate` |
| Prefill 2 048 | 658 ms | 679 ms | như trên |
| Open-loop 4 req/s CB | TTFT p99 0,119 s, TPOT p99 12,5 ms | **TTFT p99 0,116 s, TPOT p99 12,6 ms**, 261 tok/s | `bench.loadgen --mode continuous --rate 4 --n 32 --seed 0 --tag=-q3gate` |
| HTTP 4 req/s, 64 req | 290,6 tok/s; TTFT p99 0,094 s; TPOT p99 13,7 ms | **290,0; 0,108 s; 14,5 ms**; 0 lỗi 429 | `uv run python -m server` + `bench.http_load --rate 4 --n 64 --seed 0 --tag=-q3gate` |
| Khớp HF fp32 16 × 32 token | 16/16 | **16/16** | `uv run python -m tools.gpu_agreement --custom-kernels --engine` |

## 2. Mới trong Q3

| Mục | Số | Nguồn |
|---|---|---|
| INT4 GEMV 3B gate_up M=1 | 140,9 µs = 90,4% trần DRAM, 3,45× fp16 | khối 13, `results/qgemv.json` |
| INT8 0.5B perplexity | 15,757 vs 15,790 (**−0,2%**, mục tiêu ≤ 2%) | khối 14, `results/quant.json` |
| Qwen2.5-3B INT4 trong 4 GB | 1 564 MiB, 84 tok/s, ppl 11,39 (+20,5% vs bf16 CPU, 4 khúc) | khối 14 |
| Sampling GPU | 1 sync/bước; B=16 có lấy mẫu −19%; B=32 top-p 12,7× Python | khối 15 |
| Prefix cache | TTFT p50 −86%, p99 −73% (trùng ≥ 85%) | khối 16, `results/sched-prefix.json` |
| Chunked prefill | ITL p99 0,87 → 0,14 s | khối 16 |
| Chính sách fair | client nhỏ đạt SLO 25% → 100% khi quá tải | khối 16 |
| Host C++ | GPU bận 98,2 → 99,6% (B=32), −1% B=1 | khối 17 |
| Speculative 1.5B INT8 ← 0.5B INT4 | **1,21× (decode 1,29×) — mục tiêu 1,3× chưa đạt**; greedy trùng từng token | khối 18, `results/spec.json` |
| JSON schema | 30/30 hợp lệ; +9% lần đầu, ≈ 0 khi cache | khối 18 |

## 3. Tự phỏng vấn (CHO NGƯỜI LÀM — tuần 39 buổi 3)
Trả lời miệng, không nhìn, rồi đối chiếu guide (mục câu hỏi phỏng vấn của khối 13–18):
1. Vẽ bố trí nibble xen kẽ và giải thích một lệnh lop3 lấy ra half2 thế nào. Vì sao bản INT4 đầu chỉ đạt 43% trần?
2. Tính ngân sách VRAM của Qwen2.5-3B INT4 + KV 4 096 token. Vì sao INT8 không vừa?
3. AWQ làm gì, gộp 1/s vào đâu, vì sao bỏ qua o_proj?
4. Prefix cache: bất biến nào bảo đảm không use-after-free, không hai chuỗi ghi cùng block? Vì sao không cần COW ở đây?
5. Chunked prefill đổi lấy gì? Đọc bảng khối 16 mục 2.
6. Speculative: chứng minh giữ phân phối; vì sao chỉ 1,21×; mẹo “k+1 hàng của graph decode” đúng vì sao?
7. Race bộ đệm pinned ở khối 18: triệu chứng, nguyên nhân, cách sửa.
8. Vì sao sampling dùng khối lượng số nguyên?
