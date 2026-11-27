# Ghi chú: Roofline của GTX 1650 (đo, không lấy thông số quảng cáo)

Nộp của khối 2, tuần 4. Tái tạo: `make -C csrc && uv run python -m bench.roofline` → `results/roofline.json`, `docs/notes/roofline.png`.
Đo 2026-11-27, commit ghi trong JSON. GPU trước: P8, 53 °C; sau: P0, 1785/6000 MHz, 73 °C, 21,9 W, không throttle.

![roofline](roofline.png)

## Trần đo được (dùng cho mọi tính “% trần” về sau)

| Trần | Giá trị đo | So lý thuyết |
|---|---|---|
| **DRAM đọc** (1 GiB, float4) | **188,5 GB/s** | 98,2% của 192 GB/s |
| DRAM chép (đọc+ghi) | 170,7 GB/s | ghi có chi phí đổi chiều bus |
| L2 (≤1 MiB, `__ldcg`) | 381 GB/s | ~2× DRAM |
| L1 (đọc lại, nạp thường) | ~1 475 GB/s | |
| Shared memory (stride 1) | 1 546–1 591 GB/s | ≈ 75 B/chu kỳ/SM ở 1515 MHz |
| **FP32 FMA** | **3 156–3 197 GFLOP/s** | 14 SM × 64 × 2 × 1,785 GHz = 3 199 → 99% |
| FP16 half2 HFMA2 | 6 390 GFLOP/s | đúng 2× fp32 |
| Đối chiếu: `torch.sum` 1 GiB | 187,8 GB/s | khớp |

| Độ trễ (pointer chase, 1 luồng, stride 128 B) | chu kỳ SM | ns @1785 MHz |
|---|---|---|
| L1 hit (tập ≤ 32 KiB) | 40 | 22 |
| L2 hit (64 KiB – 1 MiB) | 207 | 116 |
| DRAM (≥ 4 MiB) | 453–461 | ~255 |

Bậc thang rõ: L1 tới 32 KiB (tập 64 KiB ra 92 chu kỳ = trộn), L2 tới đúng 1 MiB, 2 MiB = trộn (411), ≥4 MiB = DRAM.

| Bank conflict (shared, 1024 luồng/block) | GB/s | so stride 1 |
|---|---|---|
| stride 1 | 1 591 | 1× |
| stride 2 | 797 | ½ (2-way) |
| stride 4 | 398 | ¼ |
| stride 8 | 199 | ⅛ |
| stride 16 | 100 | 1/16 |
| stride 32 | 50 | 1/32 (32-way: cả warp vào 1 bank) |
| stride 33 | 1 566 | ≈1× (lẻ → không xung đột) |

## Điểm gãy (ridge point)
- fp32: 3 156 / 188,5 = **16,7 FLOP/byte**; fp16x2: **33,9 FLOP/byte**.
- Kernel có cường độ thấp hơn điểm gãy bị chặn bởi băng thông; cao hơn thì bởi tính toán.

## Decode Qwen2.5-0.5B lên roofline (fp16, ngữ cảnh 512)
Mỗi bước đọc 988 MB trọng số + 6,3 MB KV mỗi chuỗi; FLOP ≈ 1,03 GFLOP mỗi chuỗi.

| Batch | Cường độ (FLOP/B) | Thời gian bước tối thiểu (chặn bởi DRAM) | Token/s trần |
|---|---|---|---|
| 1 | 1,04 | **5,27 ms** | 190 |
| 4 | 4,07 | 5,37 ms | 745 |
| 16 | 15,2 | 5,77 ms | 2 770 |
| 64 | 47,5 | 7,38 ms (thực ra chạm trần FLOPS) | — |

**Vì sao decode batch 1 nằm sâu trong vùng memory-bound:** cường độ 1 FLOP/byte, thấp hơn điểm gãy 16–34 lần. GPU dùng chưa tới 1/16 năng lực tính; mỗi bước phải chờ 988 MB chảy qua bus 188 GB/s. Không tối ưu kernel nào làm bước nhanh hơn 5,27 ms ở batch 1 — chỉ có (a) đọc ít byte hơn (lượng tử hoá, Q3) hoặc (b) dùng mỗi byte cho nhiều chuỗi (batching).
