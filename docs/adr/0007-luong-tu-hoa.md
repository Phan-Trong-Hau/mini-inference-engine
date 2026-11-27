# ADR-0007: Lượng tử hoá trọng số — INT8 per-channel, INT4 g128 (AWQ tối giản, lm_head INT8)

Ngày: 2026-11-27 (khối 14). Trạng thái: đã áp dụng (`Qwen2.load_quantized`), model fp16 vẫn là mặc định của engine.

## Bối cảnh
- Decode batch nhỏ bị chặn bởi byte trọng số (MBU 83% ở 0.5B fp16). Trần mới chỉ đến từ việc đọc ít byte hơn.
- 3B fp16 = 6,2 GB > 4 GB; 3B INT8 = 2 947 MiB trọng số — tính trước là không vừa, đo thật OOM (docs/notes/vram-budget.md).
- Không có Tensor Core (TU117): không có đường INT4/INT8 phần cứng cho batch lớn; mọi phép nhân vẫn là FFMA/HFMA2/dp4a.

## Quyết định
1. **Weight-only**: x giữ fp16. dp4a (W8A8) nhanh hơn ở M = 8 nhưng lượng tử activation — không dùng trong engine.
2. **INT8 per-channel đối xứng** khi cần chất lượng ≈ fp16: 0.5B perplexity 15,757 vs 15,790 (**−0,2%**), top-1 trùng fp16 96,9%, decode B=1 6,38 → **3,78 ms (1,69×)**. Cái giá: B=8 chậm hơn fp16 (14,5 vs 11,0 ms — GEMV INT8 issue-bound ở M ≥ 4).
3. **INT4 group 128, scale + zero nguyên, R = 4 hàng/warp + HFMA2** (`qgemv_version = 3`) cho model không vừa ở fp16/INT8 (3B), và làm model nháp (khối 18).
4. **lm_head/embedding INT8 khi thân INT4** (`head_bits=8`): lm_head 0.5B là 27% byte và nhạy nhất — INT4 head + RTN: +31,9% ppl; head INT8 + AWQ: **+14,7%** (311 MiB, decode 2,91 ms = 2,19× fp16).
5. **AWQ tối giản** (`quant/awq.py`): s = mean|x|^α theo kênh vào, lưới α, gộp 1/s vào RMSNorm (qkv, gate_up) và hàng up_proj (down). 0.5B INT4: 20,82 → 19,81 ppl; sai số đầu ra từng ma trận giảm trung bình 2,75×. Chưa áp dụng cho 3B: calibration cần activation fp16 của model không vừa GPU (cần chạy từng layer — để dành).
6. Prefill (M > 32) với trọng số lượng tử: **giải nén cả ma trận ra fp16 rồi GEMM v5** — prefill compute-bound; giải nén 3B gate_up 0,68 ms.

## Hệ quả (đo, `results/quant.json`)
| Model | Biến thể | ppl (40 khúc) | Δ | MiB trọng số | decode B=1 |
|---|---|---|---|---|---|
| 0.5B | fp16 | 15,790 | — | 942 | 6,38 ms |
| 0.5B | INT8 | 15,757 | −0,2% | 472 | 3,78 ms |
| 0.5B | INT4 RTN | 20,819 | +31,9% | 250 | 2,56 ms |
| 0.5B | INT4 AWQ + head INT8 | 18,108 | +14,7% | 312 | 2,91 ms |
| 3B | INT4 RTN | 11,391 | (4 khúc: +20,5% vs bf16 CPU) | 1 564 | 11,89 ms |
| 3B | INT4 + head INT8 | 10,776 | (4 khúc: +13,8%) | 1 703 | 12,55 ms |

3B INT4 (ppl 10,8–11,4) **tốt hơn 0.5B fp16 (15,8)** với 1,7 GB — đó là lý do lượng tử hoá đáng làm trên máy 4 GB.
Rủi ro: lượng tử đổi đầu ra → test khớp token với HF chỉ áp dụng cho đường fp16 (vẫn giữ); đường lượng tử được test bằng “sinh đôi giải nén” (`tests/test_quant_model.py`) và perplexity.
