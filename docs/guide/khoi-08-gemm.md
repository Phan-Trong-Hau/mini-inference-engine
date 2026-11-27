# Khối 8 (tuần 16–17): GEMM fp16 — từ ngây thơ tới trần FFMA

> Mục tiêu khối: viết phép nhân ma trận cho **prefill** (M = số token của prompt, 64–2 048), từng bước một, mỗi bước đổi đúng một ý và có số đo cho thấy ý đó giúp bao nhiêu. Khối 9 sẽ cắm nó vào engine để thay cuBLAS fp16 — thứ đang làm bước prefill mất 1,5 s (dashboard khối 7).

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `csrc/kernels/gemm.cu` | v0 naive, v1 tile shared, v2 register tiling 4×4, v3 8×8 + nạp 16 B + shared chuyển vị, v4 + double buffering, v5 HFMA2 |
| `engine/ops.py` | `ops.gemm(x, w, b, version=4, tile=0)` |
| `tests/test_gemm.py` | 87 test: shape model, shape lẻ (không chia hết tile, K lẻ, M = 1, N = 1), con trỏ lệch 2 byte, tensor không liền, tràn trung gian |
| `bench/bench_gemm.py` | GFLOP/s theo shape × phiên bản, so cuBLAS fp16/fp32 |
| `docs/notes/gemm.md` | Bảng đầy đủ, ncu, SASS, sai số |
| `docs/adr/0004-hieu-chinh-muc-tieu-gemm.md` | Vì sao bỏ mục tiêu “≥ 70% cuBLAS fp16” |

---

## 1. Vì sao prefill là GEMM và vì sao bản ngây thơ chậm 130×

### Hình dung
Decode (khối 6): một người đọc cả cuốn danh bạ để cộng một cột — chậm vì **lật trang**. Prefill: 512 người cùng cần cả cuốn danh bạ. Nếu mỗi người tự đi mượn sách (bản ngây thơ), thư viện (DRAM/L2) quá tải. Nếu mượn một lần, photo một trang ra bàn chung (shared memory) cho cả nhóm cùng dùng, thời gian chuyển sang **tính**.

### Cơ chế
- `Y = X·Wᵀ`, FLOP = 2MNK. Với gate/up M = 512: 4,46 GFLOP trên 10,7 MB tối thiểu → **416 FLOP/byte**, gấp 25 lần điểm gãy fp32 (16,7) → về lý thuyết **compute-bound**: trần 3 156 GFLOP/s (FFMA đo ở khối 2) → 1,41 ms.
- v0 (`gemm.cu:27`): một luồng một phần tử Y, vòng k đọc `X[m, k]` và `W[n, k]` từ global. Mỗi phần tử X bị đọc N lần, W bị đọc M lần → byte thật gấp ~1 000 lần tối thiểu; cường độ thật ≈ 0,5 FLOP/byte. SASS: 59 `LDG` cho 29 `FFMA`. **24 GFLOP/s (0,8%)**.

### Vì sao không làm đơn giản hơn
cuBLAS fp16 trên máy này đi đường HMMA không có Tensor Core thật: 310–345 GFLOP/s ở mọi shape (10%). cuBLAS fp32 (đổi kiểu trước) 1 500 GFLOP/s — tốt hơn nhưng vẫn chỉ 48% trần, và đổi kiểu tốn thêm một lượt đọc/ghi.

---

## 2. Tiling shared memory (v1)

### Cơ chế (`gemm.cu:42`)
Block 32×32 luồng tính tile 32×32 của Y. Mỗi vòng k0: cả block nạp `As[32][32]` (X) và `Ws[32][32]` (W) — luồng (ty, tx) nạp phần tử `k0 + tx` của hàng ty (coalesce theo k), `__syncthreads`, rồi mỗi luồng cộng 32 tích từ shared. Mỗi phần tử global giờ được đọc M/32 hay N/32 lần thay vì M hay N lần.
- `Ws[T1][T1 + 1]`: cột đệm. Luồng tx đọc `Ws[tx][kk]` — 32 luồng cùng kk, khác hàng → không đệm thì địa chỉ cách nhau 32 float = cùng bank → 32-way conflict. Đệm +1 → bank `(tx·33 + kk) % 32` khác nhau. ncu: 0 xung đột.

### Kiểm chứng
**330 GFLOP/s (10%)**, 14× v0, ngang cuBLAS fp16. ncu: ống LSU **89%**, FMA 10% — mỗi FFMA cần 2 LDS. Giờ nút thắt là **băng thông shared** (1 545 GB/s đo ở khối 2 ≈ 386 G float/s ≈ 193 G FFMA/s nếu 2 LDS/FFMA… khớp bậc độ lớn với 330 GFLOP/s = 165 G FFMA/s).

---

## 3. Register tiling (v2)

### Hình dung
Thay vì mỗi người lấy 2 tờ từ bàn chung cho mỗi phép nhân, mỗi người lấy 4 tờ hàng X và 4 tờ cột W rồi tự làm **16** phép nhân với chúng (tích ngoài 4×4) trong túi áo (thanh ghi).

### Cơ chế (`gemm.cu:65`)
Block 64×64, 256 luồng, mỗi luồng 4×4 phần tử Y. Mỗi bước kk: nạp `a[4]` từ `As[kk][ty·4..]` và `w[4]` từ `Ws[kk][tx·4..]` (shared lưu **chuyển vị** `[k][m]` để 4 phần tử liền nhau → một `LDS.128`), rồi 16 FFMA. SASS: 256 FFMA / 32 LDS mỗi tile BK = 16 → 8 FFMA mỗi LDS (v1: 0,5).

### Bẫy thật: xung đột bank khi **ghi**
Nạp tile: `e = tid + i·256; r = e / 16; c = e % 16; As[c][r] = ...`. 16 luồng liền nhau cùng r, c = 0..15 → ghi vào 16 hàng khác nhau của `As[16][68]`, cách nhau 68 float → bank `(c·68 + r) % 32 = (c·4 + r) % 32` trùng nhau từng nhóm 8 → ncu đếm **2,31 triệu xung đột ghi**, stall `mio_throttle` cao nhất bảng.

### Kiểm chứng
**1 412 GFLOP/s (45%)** ở gate/up M = 512 — 4,3× v1, ngang cuBLAS fp32.

---

## 4. Nạp 16 byte + 8×8 mỗi luồng + ghi chuyển vị không xung đột (v3)

### Cơ chế (`gemm.cu:141`)
- Tile 128×128, BK = 8, 256 luồng, **8×8** mỗi luồng (64 FFMA cho 4 `LDS.128`: 16:1).
- BK = 8 nghĩa là một hàng của tile = đúng 8 half = **một `uint4`**. Luồng `tid` nạp nguyên hàng `tid` (128 hàng X + 128 hàng W = 256 luồng × 1 lệnh `LDG.E.128`), đổi sang 8 float, ghi `As[c][r]` với **r = tid** (`gemm.cu:167`): luồng liền nhau → địa chỉ liền nhau → 0 xung đột ghi.
- Đọc: luồng (ty, tx) giữ hàng `{ty·4..ty·4+3} ∪ {64 + ty·4..}`: hai `float4`. Trong một warp (2 giá trị ty, 16 giá trị tx), đọc As là broadcast, đọc Ws là 16 float4 liền nhau → không xung đột.
- Biên: `load_row8<VEC>` điền 0 khi hàng ≥ M/N hoặc k ≥ K; nạp vector chỉ khi `K % 8 == 0` và con trỏ căn 16 byte (host kiểm), không thì nạp vô hướng — `test_misaligned_and_noncontiguous`.
- Chọn tile (`big_tile`, `gemm.cu:344`): 128×128 chỉ khi lưới ≥ 28 block (2/SM × 14 SM); không thì 64×64 (4×4 mỗi luồng). Ví dụ q/o M = 128: 128² → 7 block (nửa GPU ngồi chơi) 1 055 GFLOP/s; 64² → 28 block 1 343.

### Kiểm chứng
gate/up M = 512: **2 271 GFLOP/s (72%)**; M = 2 048: 2 307 (73%). ncu: ống FMA **81%**, 111 thanh ghi/luồng → chỉ 2 block/SM (48% warp hoạt động), 0 xung đột, không spill.

---

## 5. Double buffering (v4) — kết quả âm

### Hình dung
Trong khi nhóm đang tính trang k, cử người đi photo trang k+1 sẵn — để khi tính xong không phải ngồi chờ.

### Cơ chế (`gemm.cu:203`)
Hai bộ đệm shared. Vòng t: phát lệnh nạp global tile t+1 vào thanh ghi (chưa dùng nên chưa phải chờ), tính tile t từ bộ đệm `cur`, ghi thanh ghi vào bộ đệm `cur ^ 1` (không ai đang đọc), một `__syncthreads`.

### Kiểm chứng và vì sao không giúp
v4 = v3 ±1% ở mọi shape (`results/gemm.json`; ncu 2 139 vs 2 140 µs). Double buffering che **độ trễ nạp** khi warp không có việc khác; ở đây mỗi SM có 16 warp (2 block × 8) và trạng thái stall chủ yếu không phải chờ bộ nhớ — ống FMA đã 81%. Theo quy tắc “tối ưu không có lợi thì gỡ”: engine **không** dùng v4; giữ trong code như một phiên bản học (và vì nó sẽ có lợi khi chuyển sang tile lớn hơn/ít warp hơn).

---

## 6. HFMA2: vượt trần FFMA (v5)

### Hình dung
FFMA làm 1 phép nhân-cộng fp32 mỗi làn mỗi lệnh. HFMA2 làm **2** phép fp16 cùng lúc (half2). Trần đo ở khối 2: fp16x2 6 390 GFLOP/s, gấp đôi FFMA. Cái giá: fp16 chỉ có 11 bit định trị — cộng dồn 896–4 864 tích trong fp16 sẽ mất chính xác.

### Cơ chế (`gemm.cu:242`)
Shared lưu half (không đổi kiểu khi nạp). Mỗi tile BK = 8: tích tạm `p2[TM][TN/2]` kiểu `__half2`, 8 lần `__hfma2(a2[i], w2[j], p2)` (`gemm.cu:309`) — mỗi a nhân với **hai** cột W liền nhau. Hết tile: đổi `p2` sang float và cộng vào `acc` fp32 (`gemm.cu:316`). Sai số chỉ tích luỹ trong 8 số hạng; tổng qua K vẫn fp32.

### Kiểm chứng
gate/up M = 512: **3 079 GFLOP/s (98% trần FFMA)**, M = 2 048: 3 140 (100%), down M = 2 048: 3 194 (101%). Sai số trung bình 3,9e-4 vs 1,4e-4 của v4 (|y| ≈ 0,8; `docs/notes/gemm.md` mục 5). SASS cho thấy vì sao không tới 200%: 256 HFMA2 nhưng thêm 128 F2F/HADD2 + 192 FADD mỗi vòng để đưa tích tạm về fp32.

---

## 7. Đặt lên roofline và so cuBLAS (nghiệm thu tuần 17, đã hiệu chỉnh)

| Shape (0.5B) | cuBLAS fp16 | cuBLAS fp32 | v3 | v5 | v3 / cuBLAS fp32 |
|---|---|---|---|---|---|
| gate/up M=512 | 311 (10%) | 1 506 (48%) | 2 271 (72%) | 3 079 (98%) | 1,51× |
| down M=512 | 343 (11%) | 1 528 (48%) | 2 278 (72%) | 2 966 (94%) | 1,49× |
| q/o M=512 | 342 (11%) | 1 524 (48%) | 2 254 (71%) | 2 915 (92%) | 1,48× |
| gate/up M=128 | 312 | 1 506 | 2 042 (65%) | 2 798 (89%) | 1,36× |
| q/o M=128 | 336 | 1 540 | 1 278 (40%) | 1 607 (51%) | **0,83×** |
| k/v M=512 | 282 | 1 212 | 858 (27%) | 1 031 (33%) | **0,71×** |

(GFLOP/s, % trần FFMA 3 156.) Mục tiêu gốc “≥ 70% cuBLAS fp16” vô nghĩa trên máy này (v1 đã đạt). Theo ADR-0004: **≥ 70% trần FFMA ở shape lớn — đạt (72–75%, v5 92–102%)**; **≥ cuBLAS fp32 ở mọi shape N ≥ 896 — chưa đạt** ở M ≤ 256 với N = 896 (lưới quá ít block). NOT DONE có lý do; k/v sẽ gộp vào qkv ở khối 11.

## 8. Bẫy đã gặp thật

1. **Benchmark treo 20 phút**: khởi động “gọi kernel liên tục 0,3 s” mà không đồng bộ → CPU xếp ~1 000 lần launch v0 (100 ms mỗi lần) vào hàng; GPU chạy hết backlog. Sửa: `synchronize()` trong vòng khởi động (`bench/bench_gemm.py`).
2. **Xung đột bank khi ghi** ở v2 (mục 3) — ncu thấy, SASS không thấy.
3. **`ncu -k regex:gm::`** không khớp gì: ncu so với tên hàm **không có namespace** (`v34`, `v5_hfma2`).
4. Nhầm khoá JSON `fp32_GFLOPs` vs `fp32_GFLOPS` trong `results/roofline.json` — đọc trần sai thì mọi “%” sai.

## 9. Bài tập cho bạn

1. **Viết lại GEMM tiled shared + register tiling 4×4 không nhìn** (45 phút, mục tiêu phỏng vấn), thay thân `v2_reg`; `uv run pytest tests/test_gemm.py -k "version2 or -2]"`; mục tiêu ≥ 1 300 GFLOP/s gate/up M = 512.
2. Sửa xung đột ghi của v2 (gợi ý: mỗi luồng nạp liền 4 phần tử k của một hàng). Đo lại bằng `sudo ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum`.
3. Viết tile 128×64 (8×4 mỗi luồng) cho q/o M = 128 — vượt cuBLAS fp32 được không?
4. v5 với đoạn tích fp16 BK = 16: đo GFLOP/s và sai số; điểm nào bạn chọn?
5. Đọc SASS của v3: `cuobjdump -sass build/ext/gemm.cuda.o | grep -c FFMA` và tìm `LDS.128`, `LDG.E.128.CONSTANT`.

## 10. Câu hỏi phỏng vấn

1. **Viết GEMM tiled và giải thích vì sao nhanh hơn bản ngây thơ.** — Tái dùng dữ liệu trong shared; cường độ số học thật tăng theo kích thước tile.
2. **Register tiling giải quyết nút thắt nào?** — Băng thông shared/LSU: tích ngoài TM×TN cho TM+TN lần đọc shared.
3. **Bank conflict là gì, phát hiện và sửa thế nào?** — 32 bank 4 byte; nhiều làn cùng bank khác địa chỉ → tuần tự hoá; ncu metric; đệm cột hoặc đổi bố trí/cách chia việc.
4. **Double buffering khi nào có ích?** — Khi warp chờ bộ nhớ và không có warp khác che; ở đây không giúp vì đủ warp và FMA đã bận 81%.
5. **Vì sao không so với cuBLAS fp16 trên GTX 1650?** — Không có Tensor Core; HMMA chậm; so roofline và SGEMM.
6. **Tích luỹ fp16 có rủi ro gì?** — 11 bit định trị, tràn 65 504; giải pháp: tích tạm ngắn rồi cộng fp32.
7. **Chọn kích thước tile theo gì?** — Số block đủ lấp SM, thanh ghi/occupancy, tái dùng dữ liệu; tile nhỏ cho M nhỏ.
8. **Occupancy 48% có xấu không?** — Không nhất thiết: ILP trong 8×8 tích ngoài che độ trễ; đo FMA bận 81%.
