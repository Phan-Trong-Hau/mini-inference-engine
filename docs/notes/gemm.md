# GEMM fp16 cho prefill (khối 8)

`Y[M, N] = X[M, K] · W[N, K]ᵀ`, X và W liền theo K (bố trí F.linear). Đọc fp16, tính fp32 (v0–v4) hoặc HFMA2 (v5), ghi fp16. Code: `csrc/kernels/gemm.cu`. Test: `uv run pytest tests/test_gemm.py` (87 test). Bench: `uv run python -m bench.bench_gemm` → `results/gemm.json`. Mục tiêu đã hiệu chỉnh: [ADR-0004](../adr/0004-hieu-chinh-muc-tieu-gemm.md).

## 1. Cường độ số học và trần

FLOP = 2MNK; byte tối thiểu = 2(MK + NK + MN). Gate/up M = 512: 4,46 GFLOP, 10,7 MB → **416 FLOP/byte** ≫ điểm gãy fp32 16,7 → **compute-bound**, trần = 3 156 GFLOP/s (FFMA) hay 6 390 (HFMA2). M = 64: 89 FLOP/byte, vẫn compute-bound trên giấy, nhưng lưới quá ít block → bị chặn bởi song song hoá, không phải trần.

Bản ngây thơ đọc mỗi phần tử X **N lần** và W **M lần** từ bộ nhớ (qua cache): byte thật ≈ 2·2MNK = cường độ thật 0,5 FLOP/byte → bị chặn bởi L1/L2, 24 GFLOP/s.

## 2. Kết quả (GFLOP/s, % trần FFMA 3 156; GTX 1650, 2026-11-27, GPU 54 → 74 °C, throttle công suất 0x4 cuối lượt)

| Lớp (N×K) | M | cuBLAS fp16 | cuBLAS fp32 | cuBLAS fp32_tf | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|---|---|---|---|
| q/o_proj 896×896 | 64 | 331 (10%) | 1187 (38%) | 1127 (36%) | 24 (1%) | 327 (10%) | 1192 (38%) | 1111 (35%) | 1233 (39%) | 1331 (42%) |
| q/o_proj 896×896 | 128 | 336 (11%) | 1540 (49%) | 1466 (46%) | 24 (1%) | 329 (10%) | 1338 (42%) | 1278 (40%) | 1354 (43%) | 1607 (51%) |
| q/o_proj 896×896 | 256 | 342 (11%) | 1515 (48%) | 1421 (45%) | 24 (1%) | 329 (10%) | 1399 (44%) | 1350 (43%) | 1383 (44%) | 1699 (54%) |
| q/o_proj 896×896 | 512 | 342 (11%) | 1524 (48%) | 1455 (46%) | 24 (1%) | 330 (10%) | 1415 (45%) | 2254 (71%) | 2261 (72%) | 2915 (92%) |
| q/o_proj 896×896 | 1024 | 343 (11%) | 1530 (48%) | 1441 (46%) | — | 330 (10%) | 1418 (45%) | 2315 (73%) | 2290 (73%) | 3153 (100%) |
| q/o_proj 896×896 | 2048 | 343 (11%) | 1523 (48%) | 1440 (46%) | — | 330 (10%) | 1424 (45%) | 2340 (74%) | 2319 (74%) | 3224 (102%) |
| k/v_proj 128×896 | 64 | 300 (10%) | 840 (27%) | 552 (18%) | 22 (1%) | 198 (6%) | 224 (7%) | 196 (6%) | 229 (7%) | 238 (8%) |
| k/v_proj 128×896 | 128 | 318 (10%) | 901 (29%) | 496 (16%) | 22 (1%) | 200 (6%) | 446 (14%) | 391 (12%) | 457 (14%) | 478 (15%) |
| k/v_proj 128×896 | 256 | 294 (9%) | 1124 (36%) | 945 (30%) | 23 (1%) | 268 (8%) | 764 (24%) | 676 (21%) | 732 (23%) | 815 (26%) |
| k/v_proj 128×896 | 512 | 282 (9%) | 1212 (38%) | 1032 (33%) | 24 (1%) | 305 (10%) | 900 (28%) | 858 (27%) | 899 (28%) | 1031 (33%) |
| k/v_proj 128×896 | 1024 | 308 (10%) | 1632 (52%) | 1304 (41%) | — | 312 (10%) | 1213 (38%) | 1134 (36%) | 1169 (37%) | 1399 (44%) |
| k/v_proj 128×896 | 2048 | 261 (8%) | 1725 (55%) | 1386 (44%) | — | 326 (10%) | 1333 (42%) | 1278 (40%) | 1290 (41%) | 1600 (51%) |
| gate/up 4864×896 | 64 | 308 (10%) | 1482 (47%) | 1417 (45%) | 24 (1%) | 326 (10%) | 1303 (41%) | 1086 (34%) | 1100 (35%) | 1548 (49%) |
| gate/up 4864×896 | 128 | 312 (10%) | 1506 (48%) | 1463 (46%) | 24 (1%) | 325 (10%) | 1390 (44%) | 2042 (65%) | 2073 (66%) | 2798 (89%) |
| gate/up 4864×896 | 256 | 310 (10%) | 1520 (48%) | 1456 (46%) | 24 (1%) | 330 (10%) | 1401 (44%) | 2112 (67%) | 2102 (67%) | 2894 (92%) |
| gate/up 4864×896 | 512 | 311 (10%) | 1506 (48%) | 1472 (47%) | 24 (1%) | 330 (10%) | 1412 (45%) | 2271 (72%) | 2268 (72%) | 3079 (98%) |
| gate/up 4864×896 | 1024 | 339 (11%) | 1525 (48%) | 1480 (47%) | — | 330 (10%) | 1415 (45%) | 2296 (73%) | 2293 (73%) | 3130 (99%) |
| gate/up 4864×896 | 2048 | 340 (11%) | 1523 (48%) | 1479 (47%) | — | 330 (10%) | 1416 (45%) | 2307 (73%) | 2285 (72%) | 3140 (100%) |
| down 896×4864 | 64 | 340 (11%) | 1323 (42%) | 1284 (41%) | 24 (1%) | 330 (10%) | 1212 (38%) | 1129 (36%) | 1240 (39%) | 1375 (44%) |
| down 896×4864 | 128 | 344 (11%) | 1353 (43%) | 1306 (41%) | 24 (1%) | 331 (10%) | 1340 (42%) | 1266 (40%) | 1348 (43%) | 1604 (51%) |
| down 896×4864 | 256 | 345 (11%) | 1533 (49%) | 1479 (47%) | 24 (1%) | 331 (10%) | 1391 (44%) | 1336 (42%) | 1366 (43%) | 1677 (53%) |
| down 896×4864 | 512 | 343 (11%) | 1528 (48%) | 1474 (47%) | 24 (1%) | 331 (10%) | 1400 (44%) | 2278 (72%) | 2279 (72%) | 2966 (94%) |
| down 896×4864 | 1024 | 344 (11%) | 1537 (49%) | 1480 (47%) | — | 331 (10%) | 1415 (45%) | 2316 (73%) | 2319 (74%) | 3151 (100%) |
| down 896×4864 | 2048 | 345 (11%) | 1535 (49%) | 1496 (47%) | — | 331 (10%) | 1424 (45%) | 2358 (75%) | 2364 (75%) | 3194 (101%) |

`cuBLAS fp32_tf` = cuBLAS fp32 cộng chi phí đổi kiểu x fp16→fp32 và y fp32→fp16 mỗi lần gọi (cái engine thật phải trả). Tile do host chọn (`big_tile`): 128×128 khi lưới ≥ 28 block (2 block/SM), không thì 64×64.

Chọn tile (v4, GFLOP/s, 64×64 / 128×128): gate/up M=128: 1 365 / **2 055**; q/o M=128: **1 343** / 1 055; k/v M=128: **458** / 157; down M=512: 1 378 / **2 267**.

## 3. Nsight Compute (gate/up M = 512; ncu khoá xung về base nên thời gian dài hơn bench)

`sudo ncu --metrics ... -k 'regex:v1_smem|v2_reg|v34|v5_hfma2' python ncu_gemm.py`

| Chỉ số | v1 smem | v2 reg 4×4 | v3 vec 8×8 | v4 dbuf | v5 HFMA2 |
|---|---|---|---|---|---|
| Thời gian (µs) | 15 977 | 3 461 | 2 140 | 2 139 | 1 518 |
| Lệnh (triệu warp-inst) | 258,5 | 108,7 | 82,5 | 83,6 | 65,2 |
| FFMA / HFMA (luồng-inst) | 2 231 M / 0 | 2 231 M / 0 | 2 231 M / 0 | 2 231 M / 0 | 0 / 1 116 M |
| Xung đột bank shared (ld / st) | 0 / 0 | 29 K / **2,31 M** | 0 / 0 | 0 / 0 | 0 / 0 |
| Thanh ghi/luồng | 39 | 64 | 111 | 106 | 126 |
| Warp hoạt động (% đỉnh) | 100 | 97 | 48 | 48 | 48 |
| Ống FMA bận (%) | 10,5 | 51,9 | **81,2** | 81,8 | 16,2* |
| Ống LSU (%) | **89,0** | 36,8 | 25,7 | 25,7 | 36,3 |
| Issue active (%) | 19,4 | 38,0 | 46,9 | 47,4 | 52,3 |
| Stall mio_throttle (chu kỳ tích luỹ) | 92 K | **236 K** | 26 K | 9 K | 17 K |

\* HFMA2 trên Turing chạy ở ống fp16 riêng, không tính vào `pipe_fma`.

Đọc bảng:
- **v1**: mỗi FFMA cần 2 LDS (`As[ty][kk]`, `Ws[tx][kk]`) → ống LSU 89%, FMA 10%: bị chặn bởi shared memory, không phải tính toán.
- **v2**: 4×4 mỗi luồng → mỗi cặp LDS nuôi 16 FFMA (SASS: 256 FFMA / 32 LDS mỗi vòng BK = 16). Nhưng lúc **ghi** shared, `As[c][r]` với `e = tid + i·256, r = e / 16, c = e % 16`: 16 luồng liền nhau cùng r, khác c → địa chỉ cách nhau một hàng 68 float → **2,3 triệu xung đột bank khi ghi**, stall `mio_throttle` cao nhất.
- **v3**: mỗi luồng nạp đúng **một hàng** 16 byte (8 half) và ghi chuyển vị `As[c][r]` với r = tid → luồng liền nhau ghi địa chỉ liền nhau: 0 xung đột. Đọc shared bằng `LDS.128` (float4): 64 FFMA / 4 LDS.128 mỗi bước k. Ống FMA 81%.
- **v4 (double buffering) ≈ v3**: âm. Với 48% warp hoạt động (2 block × 8 warp / SM, chặn bởi 111 thanh ghi), warp scheduler đã đủ warp khác để che độ trễ nạp; chi phí còn lại là FMA. Giữ v4 trong code để học, engine dùng v3/v5 (xem khối 9).
- **v5**: một nửa số lệnh nhân-cộng (HFMA2 = 2 phép), tổng lệnh −22%, nhanh hơn v4 1,41×.

## 4. SASS (đếm tĩnh, `cuobjdump -sass build/ext/gemm.cuda.o`)

| Kernel | Tổng lệnh | FFMA | HFMA2 | LDS | LDG | STS | STL/LDL (spill) |
|---|---|---|---|---|---|---|---|
| v0 naive | 272 | 29 | 0 | 0 | 59 | 0 | 0 |
| v1 smem | 168 | 32 | 0 | 64 | 3 | 2 | 0 |
| v2 reg | 704 | 256 | 0 | 32 | 24 | 8 | 0 |
| v3 128² vec | 2 312 | 512 | 0 | 32 | 82 | 16 | 0 |
| v4 128² vec | 2 464 | 512 | 0 | 32 | 98 | 32 | 0 |
| v5 128² vec | 2 208 | 0 | 256 | 32 | 81 | 32 | 0 |

Không kernel nào tràn thanh ghi (STL/LDL = 0). v3: 512 FFMA / 32 LDS(.128) = 16:1. v5: 256 HFMA2 nhưng thêm 128 `F2F`/`HADD2` + 192 `FADD` để đổi và cộng tích tạm fp16 vào fp32 mỗi BK = 8 — đó là lý do v5 dừng ở ~100% trần FFMA thay vì gần 200%.

## 5. Sai số (M = 512, |y| trung bình ≈ 0,8; so với tích fp32)

| Shape | cuBLAS fp16 max / mean | v4 max / mean | v5 max / mean |
|---|---|---|---|
| 4864×896 | 1,95e-3 / 1,41e-4 | 1,95e-3 / 1,41e-4 | 3,24e-3 / 3,86e-4 |
| 896×4864 | 1,98e-3 / 1,41e-4 | 1,93e-3 / 1,41e-4 | 2,72e-3 / 3,86e-4 |

v4 = cuBLAS (cả hai bị chặn bởi làm tròn fp16 của đầu ra). v5 sai số trung bình 2,7× (tích tạm 8 số hạng trong fp16). Ngưỡng test công bố: v0–v4 `atol 2e-3, rtol 1e-2`; v5 `atol 1e-2, rtol 2e-2`.

## 6. Chưa đạt / còn mở
- Shape hẹp (k/v N = 128, và N = 896 với M ≤ 256): thua cuBLAS fp32 (lưới 7–28 block). Hướng: split-K, tile 128×64, hoặc gộp qkv (khối 11).
- v5 ở 100% trần FFMA = 50% trần HFMA2: giới hạn là lệnh đổi/cộng fp32. Đoạn tích fp16 dài hơn (BK = 16/32) giảm chi phí đó nhưng tăng sai số — chưa thử.
