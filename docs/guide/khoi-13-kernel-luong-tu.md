# Khối 13 (tuần 27–28): Kernel lượng tử hoá INT8 / INT4

> Mục tiêu khối: decode batch nhỏ bị chặn bởi **byte trọng số** (khối 6: GEMV fp16 đã 93–99% trần DRAM). Muốn nhanh hơn nữa chỉ còn cách **đọc ít byte hơn**: lưu trọng số bằng 8 hoặc 4 bit, giải nén ngay trong thanh ghi. Nghiệm thu: khớp dequant tham chiếu; INT4 nhanh hơn fp16 ở batch 1. Bẫy: giải nén tốn hơn số byte tiết kiệm được — **ta đã rơi đúng bẫy này** rồi mới thoát (mục 5).

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `quant/pack.py` | Lượng tử INT8 per-channel, INT4 group-wise (scale + zero), đóng gói 8 nibble/uint32 bố trí xen kẽ, `QWeight`, tham chiếu dequant torch thuần |
| `csrc/kernels/qgemv.cu` | `q8_gemv` (x fp16), `q8_gemv_dp4a` (W8A8), `q4_gemv` (warp/hàng, v0 fp32 / v1 HFMA2), `q4_gemv_rows` (R = 4 hàng/warp, v2 fp32 / v3 HFMA2), `dequant4/8` cả ma trận |
| `engine/ops.py` | `qgemv_int4`, `qgemv_int8`, `dequant_int4`, `dequant_int8` |
| `tests/test_qgemv.py` | 273 test: đóng gói khứ hồi, bố trí cặp nibble, cận sai số, nhóm toàn 0, mọi shape 0.5B/3B + N lẻ, M 1–8, split-K, dp4a so với tích int chính xác, dequant **bằng từng bit** |
| `bench/bench_qgemv.py` | µs, GB/s thật, GB/s hiệu dụng theo shape × M × biến thể → `results/qgemv.json` |

---

## 1. Lượng tử đối xứng per-channel (INT8)

### Hình dung
Thước đo 255 vạch thay cho thước liên tục. Mỗi hàng trọng số (một kênh đầu ra) có thước riêng, dài vừa đủ để phủ phần tử lớn nhất của hàng đó.

### Cơ chế (`quant/pack.py:quantize_int8`)
`s[n] = max_k |W[n,k]| / 127`, `q = round(W/s)` ∈ [−127, 127], `Ŵ = q·s`. Sai số mỗi phần tử ≤ s/2. Vì s là **một số mỗi hàng**, kernel nhân scale **một lần ở cuối hàng**: `y[n] = s[n] · Σ_k x[k]·q[n,k]` (`qgemv.cu`, `finish(..., rs, ...)`).

### Vì sao chỉ lượng tử trọng số (weight-only)
- Decode: byte trọng số chiếm gần hết lưu lượng (0.5B: 988 MB trọng số vs vài KB activation mỗi token). Lượng tử activation không tiết kiệm byte đáng kể.
- Activation LLM có **kênh ngoại lai** (giá trị lớn gấp trăm lần trung vị); một scale per-token cho cả hàng x làm mọi kênh nhỏ mất độ phân giải. Trọng số phân bố đều hơn nhiều.
- Phép nhân vẫn là fp16×fp16 → fp32: không cần phần cứng số nguyên.

### Vì sao không làm đơn giản hơn
Một scale cho cả ma trận (per-tensor): một hàng có phần tử lớn sẽ kéo bước lượng tử của mọi hàng → sai số tăng hàng chục lần. Per-channel gần như miễn phí (N số fp16).

### Kiểm chứng
`uv run pytest tests/test_qgemv.py -k "int8_error or int8_gemv"`. Bẫy thật đã gặp (mục 6.1): hàng toàn 0.

---

## 2. INT4 group-wise, scale + zero

### Hình dung
16 vạch là quá thô cho cả hàng 896–11 008 phần tử. Chia hàng thành **nhóm 128 phần tử**, mỗi nhóm một thước riêng, và thước không cần đối xứng quanh 0 (có **điểm 0** dịch được).

### Cơ chế (`quant/pack.py:quantize_int4`)
Mỗi nhóm: `lo = min(min, 0)`, `hi = max(max, 0)`, `s = (hi − lo)/15`, `z = round(−lo/s)` ∈ [0, 15] (**số nguyên**), `q = clamp(round(W/s) + z, 0, 15)`, `Ŵ = (q − z)·s`.
- Bao gồm 0 trong khoảng → số 0 biểu diễn chính xác (test `test_int4_error_bound_and_zero_exact`).
- z nguyên → trong kernel `q − z` là phép trừ số nguyên chính xác trong fp16.
- Chi phí phụ: 4 byte (scale + zero fp16) mỗi 128 phần tử = 0,25 bit/phần tử → **4,25 bit**. Ma trận gate_up 3B: 22,5 MB INT4 + 1,4 MB scale/zero, so với 90 MB fp16 (3,77×).

### Vì sao không làm đơn giản hơn
- INT4 per-channel (không nhóm): bước lượng tử = (max−min)/15 trên cả hàng → sai số lớn; nhóm 128 là chuẩn de-facto (GPTQ/AWQ đều dùng).
- Đối xứng INT4 (chỉ scale): mất một nửa vạch khi nhóm lệch về một phía; zero point gần như miễn phí vì nạp cùng scale (một lần nạp 4 byte `half2 (s, z)` — `pack_scale_zero`).
- Nhóm 64 chính xác hơn nhưng tốn 0,5 bit/phần tử; kernel hỗ trợ G là bội của 32 (`test_int4_group64_kernel`).

---

## 3. Đóng gói và giải nén bằng mẹo số mũ fp16 + `lop3`

### Hình dung
Thay vì chuyển từng số nguyên 4 bit sang số thực bằng lệnh chuyển kiểu (đắt), ta **nhét thẳng 4 bit vào phần định trị** của một số fp16 có số mũ cố định: bit pattern `0x6400 | q` chính là số thực `1024 + q`. Một phép trừ 1024 là xong.

### Cơ chế
- fp16: 1 bit dấu, 5 bit mũ, 10 bit định trị. `0x6400` = mũ 25 (−15 = 10) → giá trị 2¹⁰ = 1024, và bước giữa hai số liền kề ở khoảng này là **đúng 1**. Đặt q (0..15) vào 4 bit thấp của định trị: `0x6400 | q` = 1024 + q chính xác.
- Hai giá trị cùng lúc: một `half2` là 32 bit (nửa thấp, nửa cao). Nếu nibble của cặp (v₂ᵢ, v₂ᵢ₊₁) nằm ở bit `4i` và `16+4i`, thì `((w >> 4i) & 0x000F000F) | 0x64006400` là half2 (1024+v₂ᵢ, 1024+v₂ᵢ₊₁). Vì vậy `pack_int4` dùng **thứ tự xen kẽ** `v0:0 v2:4 v4:8 v6:12 | v1:16 v3:20 v5:24 v7:28` (`quant/pack.py:_SHIFT`; test `test_pack_layout_pairs`).
- `(a & b) | c` là **một** lệnh `LOP3.LUT` với bảng tra 0xEA (a=0xF0, b=0xCC, c=0xAA → (0xF0 & 0xCC) | 0xAA = 0xEA) — viết bằng inline PTX ở `qgemv.cu:lop3_and_or`.
- Rồi `__hsub2(h, 1024 + z)` → (q − z) chính xác (số nguyên ≤ 15 trong fp16), nhân scale một lần mỗi đoạn 32 giá trị (cả đoạn thuộc một nhóm vì G chia hết 32).
- INT8 cùng ý: `u = b ⊕ 0x80` (về 0..255), `__byte_perm(u, 0x64646464, 0x4140)` (lệnh `PRMT`) ghép byte 0x64 lên trên → 1024 + u; trừ 1152 = 1024 + 128 → b (`deq_i8`).
- Vì sao **không** trừ 1024 rồi nhân scale bằng một FMA `h·s − 1024·s`: 1024·s lớn, phép trừ hai số lớn gần nhau trong fp16 (11 bit định trị) mất ~10 bit chính xác. Trừ trước (chính xác vì là số nguyên), nhân sau.

### SASS (đọc thật)
`cuobjdump -sass build/ext/qgemv.cuda.o`, hàm `q4_gemv<1,1,false>`: mỗi đoạn 32 giá trị có 16 `LOP3.LUT` (giải nén), 16 `HADD2` (trừ zero), **64 `HADD2.F32`** (đổi half→float cho cả d lẫn x) và 32 `FFMA`. Giải nén chỉ là 32 lệnh; phần đắt là đổi kiểu để nhân fp32 — đó là lý do có biến thể HFMA2.

### Kiểm chứng
`uv run pytest tests/test_qgemv.py -k "dequant_kernels_exact or pack"` — kernel dequant khớp tham chiếu torch **từng bit** (`torch.equal`).

---

## 4. dp4a (W8A8) so với đổi sang fp16

### Cơ chế
`__dp4a(a, b, c)`: tích vô hướng 4 cặp int8 cộng vào int32 — **một lệnh 4 MAC** (có trên sm_61+). Muốn dùng phải lượng tử cả x sang int8 (per-token, `quant_x_int8`, một kernel nhỏ trước), rồi `y = s_w · s_x · Σ q_w q_x` (int32 chính xác).

### Kết quả (µs, `results/qgemv.json`)

| Shape | M | fp16 GEMV | INT8 x fp16 | INT8 dp4a |
|---|---|---|---|---|
| 3B gate_up 22016×2048 | 1 | 486,5 | **247,5** | 251,8 |
| 3B gate_up | 8 | 818,6 | 1 123,5 | **448,6** |
| 0.5B q/o 896×896 | 1 | 12,6 | **7,1** | 10,1 |

- M = 1: hai cách ngang nhau ở ma trận lớn (đều ~96% trần DRAM — đã memory-bound), dp4a thua ở ma trận nhỏ (thêm một kernel lượng tử x = thêm một lần launch + độ trễ).
- M = 8: bản x fp16 thành **issue-bound** (giải nén + 2 lần đổi kiểu cho mỗi m) → chậm hơn cả fp16; dp4a không cần đổi kiểu, 4 MAC/lệnh → 1,8× fp16.
- Cái giá của dp4a: activation bị lượng tử (W8A8) → đổi số học, xem perplexity ở khối 14. Engine dùng bản x fp16 (weight-only) để giữ chất lượng.

---

## 5. Bẫy “giải nén tốn hơn byte tiết kiệm” — gặp thật, chẩn đoán, sửa

### Lần đầu: INT4 chậm hơn INT8
Bản `q4_gemv` (một warp một hàng, như GEMV fp16): 3B gate_up M = 1 **293,7 µs** — nhanh hơn fp16 (486,5) nhưng **chậm hơn INT8** (247,5) dù đọc ít byte gấp đôi; byte thật chỉ đạt **43% trần**. M = 8: 1 921 µs, chậm hơn fp16 2,3×. Thời gian tăng **tuyến tính theo M** → nút thắt nằm trong phần việc lặp theo m, không phải đọc W.

### Thử “nạp trước” (software pipelining) — âm
Nạp đoạn W kế tiếp trước khi giải nén đoạn này: 3B gate_up M = 1 281,9 → 281,9 µs, không đổi. Đã gỡ (PERF ghi âm).

### Chẩn đoán bằng ncu
`sudo ncu --section WarpStateStats ... q4_gemv` (lệnh đầy đủ ở mục Kiểm chứng): M = 8 stall nhiều nhất là **mio_throttle** (9 520) và **lg_throttle** (7 029) — hàng đợi lệnh nạp/ghi của SM đầy. `l1tex__t_sectors_pipe_lsu_mem_global_op_ld` = 45,8 M sector = **1,47 GB qua L1** cho 22,5 MB trọng số. Lý do: mỗi lane nạp 16 B trọng số = **32** giá trị INT4, cần 32 giá trị x = **64 B x** (4 lệnh 16 B), nhân M. Với fp16, 16 B trọng số chỉ cần 16 B x. INT4 nén trọng số 4× nên lượng **x phải nạp trên mỗi byte trọng số tăng 4×** — chính x làm nghẽn đơn vị nạp, không phải DRAM.

### Sửa: R hàng mỗi warp (`q4_gemv_rows`)
Một warp làm **R = 4 hàng liền nhau** cùng đoạn c: nạp đoạn x một lần, dùng cho 4 hàng → lệnh nạp x trên mỗi byte trọng số giảm 4×. Giải nén lặp lại cho mỗi m (ALU đang rảnh: compute 19–40%) thay vì giữ 4×16 half2 trong thanh ghi.

| 3B gate_up (µs) | M=1 | M=2 | M=4 | M=8 |
|---|---|---|---|---|
| fp16 GEMV v3 | 486,5 | – | – | 818,6 |
| INT4 warp/hàng (v0) | 293,7 | 518,7 | 970,3 | 1 921 |
| **INT4 R=4 + HFMA2 (v3)** | **140,9** | 191,0 | 318,9 | **628,7** |

Byte thật M = 1: **90,4% trần DRAM**; băng thông hiệu dụng (byte fp16 gốc / thời gian) **640 GB/s = 3,4× trần fp16**. Nhanh hơn fp16 ở mọi M.

### Vì sao không làm đơn giản hơn
- Đưa x vào shared memory: vẫn là lệnh nạp (LDS) qua cùng hàng đợi MIO — giảm độ trễ, không giảm số lệnh.
- Giải nén ra fp16 vào shared rồi dùng GEMV fp16: ghi + đọc lại 4× byte → mất lợi ích.

---

## 6. Bẫy đã gặp thật

1. **Hàng/nhóm toàn 0 → NaN**: `scale = max(…, 1e-8)` — nhưng 1e-8 làm tròn về **0** trong fp16 (số fp16 nhỏ nhất ~6e-8, chuẩn ~6,1e-5) → 0/0. Test `test_int4_error_bound_and_zero_exact` bắt được ngay lần chạy đầu; sửa: scale = 1 khi khoảng < 6,2e-5.
2. **Cùng tốc độ fp32 và HFMA2** ở bản warp/hàng: dấu hiệu nút thắt không nằm ở phép nhân — dẫn tới chẩn đoán mục 5.
3. **ncu với Python**: như khối 6 — `sudo env PATH=$PWD/.venv/bin:$PATH PYTHONPATH=$PWD ncu ...`, rồi `sudo chown -R $USER build`.
4. Nhiệt: lượt đo kết thúc ở 82 °C, 1 605 MHz, throttle 0x4 (giới hạn công suất) — các dòng 3B cuối có thể thấp hơn vài %.

## 7. Đặt lên roofline

INT4 không đổi trần DRAM (188,5 GB/s) mà **đổi cường độ số học**: FLOP mỗi byte trọng số tăng 3,8× (2 FLOP/phần tử, 0,53 byte/phần tử). M = 1 vẫn nằm sâu dưới điểm gãy (16,7 FLOP/B fp32 / 33,9 fp16x2) → vẫn memory-bound, nên thời gian tối thiểu = byte nén / 188,5 GB/s. 3B gate_up: 23,9 MB → 127 µs; đo 140,9 µs (90%). Nhưng **trần lệnh** dời xuống: mỗi byte giờ cần ~4× số lệnh → M = 8 với INT4 đã chạm trần issue (21% DRAM). Đó là lý do mọi engine thật (Marlin, ExLlama) có kernel INT4 riêng cho batch lớn dùng Tensor Core — thứ GTX 1650 không có.

## 8. Bài tập cho bạn

1. **Viết lại `deq_i4` không nhìn** (15 phút): từ một uint32 xen kẽ ra 4 half2 (q − z). Kiểm: `uv run pytest tests/test_qgemv.py -k "dequant_kernels_exact or int4_gemv"`.
2. Tính bảng tra lop3 cho `(a ^ b) & c` (gợi ý: (0xF0 ^ 0xCC) & 0xAA). Thay vào và đọc SASS.
3. Áp dụng mẹo R hàng/warp cho `q8_gemv` (INT8 x fp16 M = 8 hiện chậm hơn fp16). Đo bằng `uv run python -m bench.bench_qgemv`.
4. Thử R = 2 và R = 8 trong `qgemv_int4` (sửa `constexpr int R`): R nào tốt nhất cho 0.5B q/o (896 hàng → ít block)?
5. Đọc `results/qgemv.json`: vì sao dp4a M = 1 chậm hơn bản x fp16 ở 0.5B q/o nhưng ngang ở 3B gate_up?

## 9. Câu hỏi phỏng vấn

1. **Vì sao weight-only quantization tăng tốc decode mà không tăng tốc prefill?** — Decode memory-bound (byte trọng số); prefill compute-bound, còn phải giải nén thêm.
2. **Giải thích mẹo 0x6400.** — fp16 ở khoảng [1024, 2048) có bước 1; OR 4 bit vào định trị = 1024 + q; trừ 1024.
3. **Vì sao trừ zero trước khi nhân scale?** — Tránh trừ hai số lớn trong fp16 (mất chính xác).
4. **Group size đánh đổi gì?** — Nhỏ hơn: chính xác hơn, nhiều byte scale/zero hơn (G = 128 → +0,25 bit).
5. **Kernel INT4 của bạn chỉ đạt 43% trần — tìm nguyên nhân thế nào?** — Tăng tuyến tính theo M; ncu stall mio/lg throttle; sector L1 ≫ byte trọng số → nạp x; sửa bằng tái dùng x qua nhiều hàng.
6. **dp4a khi nào đáng?** — Khi phép nhân/đổi kiểu là nút thắt (batch lớn); cái giá là lượng tử activation.
7. **Bố trí nibble xen kẽ để làm gì?** — Để một lệnh lop3 lấy ra đúng một cặp liền nhau dưới dạng half2.
