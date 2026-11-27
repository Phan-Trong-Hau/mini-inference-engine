# Khối 2 (tuần 3–4): GPU từ bên trong — cài toolkit, microbenchmark, roofline của chính máy mình

> Mục tiêu khối: không tin thông số quảng cáo. Tự viết chương trình đo từng tầng bộ nhớ và sức tính của GTX 1650, vẽ “roofline” (mái nhà) của máy, rồi đặt bước decode của Qwen lên đó để biết **trước khi tối ưu** rằng trần tốc độ là bao nhiêu.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `docs/adr/0001-cuda-toolkit-13-2.md` | Cài gì, vì sao 13.2, vì sao không đụng driver, ncu cần sudo |
| `csrc/common.cuh` | `CUDA_CHECK`, `time_ms` (cudaEvent, khởi động ≥1 s, 7 lần, trung vị [min,max]) |
| `csrc/bench/device_query.cu` | Thông số thiết bị (JSON) |
| `csrc/bench/vector_add.cu` | Kernel đầu tiên; thử compute-sanitizer; đọc PTX/SASS |
| `csrc/bench/bandwidth.cu` | Băng thông đọc/chép 64 KiB → 1 GiB; L2 (`__ldcg`), L1 |
| `csrc/bench/latency.cu` | Độ trễ L1/L2/DRAM bằng pointer chase |
| `csrc/bench/shared_bw.cu` | Băng thông shared và bank conflict (stride 1…33) |
| `csrc/bench/flops.cu` | FLOPS đỉnh fp32 (FFMA) và fp16 (HFMA2) |
| `csrc/Makefile` | Build cho `sm_75` |
| `bench/roofline.py`, `bench/env.py` | Chạy hết, ghi `results/roofline.json` + nhiệt/xung trước-sau + commit; vẽ `docs/notes/roofline.png` |
| `docs/notes/gpu-basics.md`, `docs/notes/roofline.md` | Ghi chú nộp |

Lệnh tái tạo toàn bộ: `make -C csrc && uv run python -m bench.roofline` (~2 phút).

---

## 1. Cài CUDA Toolkit mà không phá driver

### Hình dung
Driver là “hệ điều hành” của GPU; toolkit là “bộ đồ nghề” (trình biên dịch nvcc, profiler). PyTorch đã mang theo phần runtime CUDA 13.2 của nó; ta chỉ cần đồ nghề **cùng đời** để kernel tự viết nói chuyện được với torch.

### Cơ chế
Repo NVIDIA cho ubuntu2404 + `cuda-keyring` → `apt-get install cuda-toolkit-13-2`. Trước khi cài chạy `apt-get install -s` (giả lập) để chắc không gói driver nào bị kéo theo. Chi tiết và kết quả kiểm: `docs/adr/0001-cuda-toolkit-13-2.md`.

### Vì sao không làm đơn giản hơn
`apt install cuda` là một dòng — nhưng metapackage đó kéo **driver mới**, có thể làm hỏng driver 595 đang chạy desktop. Chọn 13.2 (không phải 13.5 mới nhất) vì torch build với 13.2; lệch minor đôi khi vẫn chạy nhưng là nguồn lỗi khó đoán khi link extension.

### Kiểm chứng
`/usr/local/cuda-13.2/bin/nvcc --version` → `V13.2.86`; `ncu` 2026.1.1; `nsys` 2025.6.3; `nvidia-smi` vẫn driver 595.104.02.

---

## 2. SM, warp, và vì sao 32 luồng chạy cùng một lệnh

### Hình dung
GPU là một nhà máy có 14 phân xưởng (SM). Mỗi phân xưởng có 4 quản đốc (warp scheduler). Công nhân không được giao việc lẻ từng người mà theo **tổ 32 người (warp)**: quản đốc hô một lệnh, cả tổ làm cùng lúc, mỗi người trên dữ liệu của mình. Khi một tổ phải chờ vật liệu từ kho (bộ nhớ), quản đốc quay sang hô cho tổ khác. Nhà máy nhanh không phải vì công nhân nhanh, mà vì **luôn có tổ sẵn sàng làm** trong khi tổ khác chờ.

### Cơ chế
- Kernel `k<<<B, T>>>` → B block × T luồng. Block giao trọn cho một SM; trong block, luồng 0–31 là warp 0, 32–63 là warp 1…
- Mỗi chu kỳ, mỗi scheduler phát 1 lệnh cho 1 warp sẵn sàng. 32 luồng dùng chung bộ đếm lệnh → “cùng lệnh”. Rẽ nhánh khác nhau trong warp → chạy nối tiếp cả hai nhánh (divergence).
- Che độ trễ: DRAM mất ~460 chu kỳ. Little's law: để giữ 188 GB/s cần ~48 KB dữ liệu “đang bay” trên toàn chip — tức hàng trăm warp, mỗi warp vài lệnh nạp 16 byte/luồng đang chờ. Đó là lý do microbenchmark băng thông dùng `float4` và lưới đủ lớn (`csrc/bench/bandwidth.cu`).
- Chi tiết + bảng thông số máy: `docs/notes/gpu-basics.md`.

### Vì sao không làm đơn giản hơn
Có thể nghĩ “mỗi luồng như một CPU nhỏ”. Sai: luồng không có bộ đếm lệnh riêng thực sự (từ Volta có độc lập luồng để tránh deadlock, nhưng hiệu năng vẫn theo warp). Mọi tối ưu ở khối 4, 6 (coalescing, warp shuffle, tránh divergence) đều xuất phát từ việc **warp** là đơn vị, không phải luồng.

### Kiểm chứng
- `build/bench/device_query` → 14 SM, 1024 luồng/SM, 65 536 thanh ghi/SM, L2 1 MiB.
- `build/bench/vector_add` → 67 M phần tử, 4,54 ms, **177 GB/s**, kết quả đúng.
- SASS: `cuobjdump -sass build/bench/vector_add` → 15 lệnh, phân tích từng dòng ở `docs/notes/gpu-basics.md` mục 4.
- `compute-sanitizer`: bản bỏ kiểm biên (`nvcc -DBUG_NO_BOUNDS`) với n = 1 000 003 bị bắt `Invalid __global__ read of size 4 bytes`; bản đúng 0 lỗi.

---

## 3. Băng thông theo kích thước: thấy bậc L2

### Hình dung
Kho hàng có ba tầng: kệ cạnh bàn (L1, nhỏ, cực nhanh), kho tầng trệt (L2, 1 MiB, nhanh vừa), kho ngoài thành phố (DRAM, 4 GB, chậm). Đọc đi đọc lại một mảng nhỏ thì hàng nằm sẵn ở tầng gần.

### Cơ chế
- `read_kernel` (`csrc/bench/bandwidth.cu`): grid-stride loop, mỗi luồng nạp `float4`. Chống xoá vòng lặp: `if (acc == -12345.678f) out[0] = acc` — trình biên dịch không chứng minh được điều kiện sai nên phải tính `acc` thật.
- `reread_kernel<L2_ONLY>`: đọc lặp nhiều lượt trong **một** lần launch. `__ldcg` = “cache global”, chỉ cache ở L2, bỏ qua L1 → đo L2 thuần.
- GB/s = byte cần đọc tối thiểu / thời gian.

### Vì sao không làm đơn giản hơn
- Đo mảng nhỏ bằng nhiều lần launch: mỗi launch tốn ~2 µs cố định, nên 64 KiB cho ra “35 GB/s” — đó là đo **chi phí launch**, không phải bộ nhớ. Phải đọc lặp trong một kernel (`reread_kernel`).
- Mảng toàn số 0 (`cudaMemset`): GPU mới có nén dữ liệu; điền dữ liệu “khó nén” (`fill_kernel`) để chắc. (Trên Turing kết quả như nhau: 188,5 cả hai — ghi nhận là không có hiệu ứng nén ở đây.)

### Kiểm chứng
```
make -C csrc && build/bench/bandwidth
```
| Kích thước | Đọc (launch lặp) | `__ldcg` một launch | nạp thường một launch |
|---|---|---|---|
| 64 KiB | 35 GB/s (chi phí launch) | 286 | 786 |
| 512 KiB | 198 | 370 | 1 475 |
| 1 MiB | 253 | **379** | 1 472 |
| 2 MiB | 163 | 188 | 189 |
| 1 GiB | **188,5** | — | — |

DRAM đọc **188,5 GB/s = 98,2% lý thuyết 192 GB/s** → máy này là bản **GDDR6** (bản GDDR5 trần 128 GB/s). Đối chiếu PyTorch `x.sum()` 1 GiB: 187,8 GB/s. Bậc L2 rơi đúng ở 1 MiB → 2 MiB.

---

## 4. Độ trễ: pointer chase

### Hình dung
Một cuộc truy tìm kho báu: mỗi mẩu giấy ghi chỗ của mẩu giấy tiếp theo. Không thể đi tắt hay đi song song — phải đợi đọc xong mẩu này mới biết mẩu sau ở đâu. Tổng thời gian / số mẩu = thời gian một lần đọc.

### Cơ chế
`csrc/bench/latency.cu`: một luồng, `p = next[p]`, mỗi phần tử cách nhau 128 byte (một dòng cache), thứ tự **hoán vị ngẫu nhiên** thành một vòng. Đo bằng `clock64()` (chu kỳ SM) quanh vòng thứ hai (vòng đầu để nạp cache và TLB).

### Vì sao không làm đơn giản hơn
Duyệt tuần tự `next[i] = i + 1` thì phần cứng có thể đoán trước/gộp truy cập; hoán vị ngẫu nhiên phá điều đó. Đo bằng cudaEvent thì gồm cả chi phí launch; `clock64()` trong kernel chính xác tới chu kỳ.

### Kiểm chứng
`build/bench/latency`:

| Tập làm việc | Chu kỳ / lần nạp | Tầng |
|---|---|---|
| 4–32 KiB | 40 | L1 |
| 64 KiB | 92 | trộn L1/L2 |
| 128 KiB – 1 MiB | 207–211 | L2 |
| 2 MiB | 411 | trộn |
| 4 MiB – 512 MiB | 451–461 | DRAM |

DRAM ≈ 460 chu kỳ ≈ 258 ns ở 1785 MHz. Với `__ldcg` mọi tập nhỏ đều 207 → xác nhận `__ldcg` bỏ qua L1.

---

## 5. Shared memory và bank conflict

### Hình dung
Shared memory là 32 quầy thu ngân (bank). 32 người của một warp đến cùng lúc: nếu mỗi người vào một quầy khác nhau, xong trong một lượt. Nếu 32 người cùng xếp hàng ở một quầy (mà mua món khác nhau), phải 32 lượt.

### Cơ chế
Từ 4 byte thứ k nằm ở bank `k mod 32`. Luồng t đọc phần tử `t·stride + i`: bank = `(t·stride + i) mod 32`. Với stride 32: mọi luồng vào cùng bank → 32-way conflict. Stride 33 (lẻ): `t·33 mod 32 = t` → 32 bank khác nhau. Đó là lý do mẹo “đệm thêm 1 cột” (`float tile[32][33]`) khi chuyển vị ma trận trong shared.

### Vì sao không làm đơn giản hơn
Không thể bỏ qua: GEMM tiled (khối 8) và reduction (khối 4) đều đọc shared theo cột; không đệm là mất tới 32 lần.

### Kiểm chứng
`build/bench/shared_bw`: stride 1 → **1 591 GB/s**; 2 → 797; 4 → 398; 8 → 199; 16 → 100; 32 → **50 (chậm 32×)**; 33 → 1 566. Tỉ lệ khớp đúng lý thuyết 1/s.

---

## 6. FLOPS đỉnh

### Hình dung
Đo sức kéo của động cơ thì phải cho xe chạy không tải: không chở hàng (không chạm bộ nhớ), chỉ quay máy.

### Cơ chế
`csrc/bench/flops.cu`: mỗi luồng 8 bộ tích luỹ độc lập `x[k] = fma(x[k], a, b)` lặp 32 768 lần, tất cả trong thanh ghi. 8 chuỗi độc lập vì một FFMA có độ trễ ~4 chu kỳ: một chuỗi duy nhất thì mỗi lệnh phải chờ lệnh trước (phụ thuộc dữ liệu). fp16 dùng `__hfma2` trên `half2`: một lệnh làm 2 FMA.

### Vì sao không làm đơn giản hơn
Một bộ tích luỹ → chỉ đạt ~¼ đỉnh vì độ trễ. Kết quả không dùng → trình biên dịch xoá cả vòng lặp và “đo” ra vô hạn FLOPS (bẫy trong weeks/Q1.md).

### Kiểm chứng
`build/bench/flops` → fp32 **3 156–3 197 GFLOP/s** (lý thuyết ở 1785 MHz: 14 × 64 × 2 × 1,785 = 3 199 → 99%); fp16x2 **6 390** (đúng 2×). Lưu ý: GTX 1650 không có Tensor Core, nên 6,4 TFLOPS fp16 là trần thật cho GEMM fp16 ở các khối sau.

---

## 7. Roofline và vị trí của decode

### Hình dung
Mái nhà có hai phần: dốc nghiêng bên trái (bị chặn bởi “xe chở hàng” — băng thông) và mái phẳng bên phải (bị chặn bởi “động cơ” — FLOPS). Một bài toán làm ít phép tính cho mỗi byte phải chở thì đứng ở dốc trái: chở nhanh hơn mới nhanh hơn, động cơ mạnh hơn vô ích.

### Cơ chế
`hiệu năng đạt được ≤ min(FLOPS_đỉnh, băng_thông × cường_độ)`, cường độ = FLOP / byte. Điểm gãy = FLOPS / băng thông = 3 156 / 188,5 = **16,7 FLOP/B** (fp32), 33,9 (fp16x2).

Decode Qwen 0.5B batch 1: ~1,03 GFLOP / ~0,99 GB = **1,04 FLOP/B** → nằm ở dốc trái, cách điểm gãy 16×. Thời gian bước tối thiểu = 994 MB / 188,5 GB/s = **5,27 ms** → tối đa ~190 token/s một chuỗi. Batch B dùng mỗi byte trọng số cho B chuỗi → cường độ ≈ B; batch 16 chạm điểm gãy với bước 5,77 ms (16 chuỗi) — đó là lý do continuous batching (khối 5) là đòn bẩy lớn nhất.

Biểu đồ: `docs/notes/roofline.png`; bảng đầy đủ: `docs/notes/roofline.md`.

### Vì sao không làm đơn giản hơn
Dùng thông số quảng cáo (192 GB/s, ~3 TFLOPS) cho tiện — nhưng biến thể laptop GTX 1650 có bản GDDR5 128 GB/s, và xung boost phụ thuộc nhiệt/nguồn. Mọi “% trần” sau này chia cho số **đo được** 188,5 GB/s.

### Kiểm chứng
`uv run python -m bench.roofline` → `results/roofline.json` (có commit, nhiệt/xung trước-sau).

---

## 8. Bẫy đã gặp thật

1. **Xung chưa lên (P8 → P0).** Lần đầu đo shared memory, stride 1 cho 1 211 GB/s còn stride 33 (về lý thuyết như nhau) cho 1 587. Đảo thứ tự chạy thì kết quả đảo theo: cái nào chạy trước thì chậm. GPU nghỉ ở P8 (300 MHz) và cần cỡ 1 giây để lên 1785 MHz; khởi động 3 lần gọi (~5 ms) là không đủ, 200 ms vẫn chưa đủ (median 1,514 ms, min 1,189). Sửa: `time_ms` khởi động **ít nhất 1 giây** (`csrc/common.cuh`). Sau sửa: stride 1 = 1 591, stride 33 = 1 566.
2. **Đo mảng nhỏ = đo chi phí launch** (35 GB/s ở 64 KiB). Sửa bằng `reread_kernel`.
3. **`ncu` báo `ERR_NVGPUCTRPERM`**: driver chỉ cho root đọc bộ đếm hiệu năng. Dùng `sudo ncu`. Thử: `sudo ncu --section SpeedOfLight -k vector_add -c 1 build/bench/vector_add 16777216` → DRAM Throughput 93,2%.
4. **CUDA 13 bỏ `cudaDeviceProp::clockRate`**; `cudaDevAttrClockRate` trả 1515 MHz (danh định), còn xung chạy thật là 1785 MHz. Tính trần lý thuyết phải dùng xung thật từ nvidia-smi.
5. Nhiệt: sau ~2 phút đo, GPU từ 53 °C lên 73 °C, chưa throttle (`clocks_throttle_reasons.active = 0x0`). Laptop chạy lâu hơn (soak) có thể khác — luôn ghi trước/sau.

## 9. Bài tập cho bạn

1. Viết lại `vector_add.cu` không nhìn, kèm `CUDA_CHECK`. Chạy `compute-sanitizer` với n lẻ. Bỏ `if (i < n)` và xem sanitizer bắt.
2. Viết lại pointer chase. Thử **không** hoán vị (`next[i] = i + stride`): độ trễ DRAM đo được có khác không? Giải thích.
3. Sửa `flops.cu` về 1 bộ tích luỹ (`ACC = 1`) và giảm lưới xuống `blocks = sm` (mỗi SM 8 warp). Đo lại; GFLOPS giảm bao nhiêu? Tăng dần `blocks` (sm×2, ×4) tới khi về lại đỉnh. Giải thích bằng “số warp sẵn sàng × ILP phải ≥ độ trễ FFMA × số scheduler”.
4. Đổi shared_bw sang đọc `float2` (8 byte): stride nào bắt đầu xung đột?
5. Tính lại roofline cho Qwen 1.5B (byte trọng số ~3,1 GB fp16): bước decode tối thiểu bao nhiêu ms? Có vừa 4 GB VRAM không?
6. Đọc SASS của `read_kernel` (`cuobjdump -sass build/bench/bandwidth | less`), tìm lệnh `LDG.E.128` — đó là float4.

## 10. Câu hỏi phỏng vấn

1. **Warp là gì, vì sao 32 luồng chạy cùng lệnh?** — Đơn vị lập lịch SIMT; scheduler phát một lệnh cho cả warp; divergence làm chạy nối tiếp các nhánh.
2. **Làm sao đo băng thông DRAM đúng?** — Mảng ≫ L2, khởi động đủ lâu cho xung ổn định, nhiều lần lặp lấy trung vị, nạp vector 16 B, đủ luồng để che độ trễ; đối chiếu với lý thuyết (bus × xung × 2).
3. **Little's law áp dụng cho GPU thế nào?** — Byte đang bay = băng thông × độ trễ (~48 KB trên máy này); cần đủ warp và ILP để có chừng đó yêu cầu đang chờ.
4. **Bank conflict là gì, sửa thế nào?** — Nhiều luồng trong warp truy cập các địa chỉ khác nhau cùng bank → nối tiếp; đệm thêm cột (stride lẻ) hoặc swizzle.
5. **Roofline nói gì về decode LLM batch 1?** — Cường độ ~1 FLOP/B ≪ điểm gãy (~17); chặn bởi băng thông; thời gian tối thiểu = byte trọng số / băng thông.
6. **Vì sao microbenchmark FLOPS cần nhiều bộ tích luỹ độc lập?** — Che độ trễ pipeline FMA bằng ILP.
7. **`__ldcg` khác nạp thường thế nào?** — Chỉ cache ở L2, bỏ L1; dùng cho dữ liệu đọc một lần (streaming) hoặc để đo L2.
8. **Biết card là GDDR5 hay GDDR6 bằng cách nào?** — Xung bộ nhớ báo cáo (6001 vs ~4001 MHz) và quan trọng hơn: đo băng thông (188 vs ~120 GB/s).
