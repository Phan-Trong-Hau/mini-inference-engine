# Ngân sách VRAM (tính TRƯỚC khi chạy) — khối 14 và khối 18

GTX 1650: 4 096 MiB trên giấy; PyTorch thấy **3,63 GiB (3 716 MiB)** tổng (`torch.cuda.mem_get_info`); CUDA context + kernel module của extension + cuBLAS workspace chiếm thêm ~250–300 MiB ngoài bộ cấp phát của PyTorch. Ollama đang chạy giữ thêm 176 MiB (`ollama stop <model>` trước khi đo).

Công thức:
- Tham số linear mỗi layer = qkv (H·(n_h + 2·n_kv)·d) + o (H²) + gate_up (2·I·H) + down (I·H).
- INT8 per-channel: 1 byte/tham số + 2 byte/hàng. INT4 g128: 0,5 + 4/128 = **0,53125 byte/tham số**.
- KV mỗi token = 2 (K,V) × L × n_kv × d × 2 byte (fp16).
- Activation đỉnh ≈ prefill 2 048 token: gate_up ra [2048, 2I] fp16 + bản giải nén fp16 của ma trận lớn nhất (đường prefill giải nén rồi GEMM).

## Qwen2.5-3B-Instruct (H 2048, I 11008, L 36, n_h 16, n_kv 2, d 128, vocab 151 936, embedding gắn với lm_head)

| Phần | fp16 | INT8 | INT4 g128 | INT4 + head INT8 |
|---|---|---|---|---|
| Linear 36 layer (2 774,5 M tham số) | 5 549 MB | 2 778 MB | 1 474 MB | 1 474 MB |
| Embedding = lm_head (311,2 M) | 622 MB | 312 MB | 165 MB | 312 MB |
| Norm + bias | 0,5 MB | 0,5 | 0,5 | 0,5 |
| **Tổng trọng số** | **6 172 MB** | **3 090 MB (2 947 MiB)** | **1 640 MB (1 563 MiB)** | **1 786 MB (1 704 MiB)** |
| KV 4 096 token | 151 MB | 151 | 151 | 151 |
| Activation đỉnh (prefill 2 048) | | ~90 + 90 MB | ~90 + 90 MB | |
| CUDA context ngoài PyTorch | ~300 MB | ~300 | ~300 | ~300 |
| **Kết luận** | không vừa | **không vừa** (2 947 MiB trọng số + context + tạm khi lượng tử > 3 716) | **vừa, dư ~1,5 GB cho KV** | vừa |

Đo thật (`results/quant-Qwen2.5-3B-Instruct.json`): INT4 `weight_nbytes` = **1 563,8 MiB** (tính trước: 1 563), INT4 + head INT8 1 703,2 MiB (tính trước 1 704). INT8: OOM khi đang lượng tử (3,44 GiB đã cấp) — đúng như bảng.

## Speculative decoding 0.5B + 1.5B (khối 18)

Qwen2.5-1.5B: H 1536, I 8960, L 28, n_h 12, n_kv 2, d 128; embedding gắn (233,4 M). Linear: 28 × (2048·1536 + 1536² + 2·8960·1536 + 8960·1536) = 1 310,7 M.

| Cấu hình | Trọng số đích (1.5B) | Trọng số nháp (0.5B) | KV mỗi token (đích + nháp) | Tổng trọng số |
|---|---|---|---|---|
| fp16 + fp16 | 3 088 MB | 988 MB | 28 672 + 12 288 B | **4 076 MB — không vừa** |
| fp16 + INT4 (head INT8) | 3 088 MB | 327 MB | | 3 415 MB = 3 257 MiB: còn ~150 MiB sau context → KV ~4 000 token, không chỗ cho activation prefill — **quá sát** |
| **INT8 + INT4 (head INT8)** | 1 549 MB | 327 MB | | **1 876 MB** — dư ~1,5 GB cho KV hai model |
| INT4 + INT4 | ~820 MB | 327 MB | | 1 150 MB |

Chọn: **đích 1.5B INT8** (perplexity ≈ fp16, xem khối 14: INT8 lệch −0,2% ở 0.5B) + **nháp 0.5B INT4 (AWQ, head INT8)**. So sánh tốc độ là với chính 1.5B INT8 chạy một mình (nghiệm thu “≥ 1,3× cho 1.5B”).

Đo thật (khối 18, `results/spec.json`): đích 1.5B INT8 1 473,9 MiB + nháp 0.5B INT4 AWQ head INT8 311,5 MiB; đỉnh `max_memory_allocated` 2 187,6 MiB (gồm 2 pool KV 1 024 token + graph).
