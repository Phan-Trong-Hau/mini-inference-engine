# Khối 4 (tuần 7–8): Reduction, warp shuffle, softmax, RMSNorm, gắn vào PyTorch

> Mục tiêu khối: viết kernel CUDA C++ thật sự đầu tiên, đi từ bản ngây thơ (1% trần) tới gần trần băng thông (99,7%), hiểu **vì sao** mỗi bước nhanh hơn bằng Nsight Compute, rồi gắn RMSNorm và softmax vào Python để khối 5 dùng trong engine.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `csrc/kernels/reduce.cu` | 5 phiên bản tổng mảng (v0…v4) + chương trình đo (`build/bench/reduce`) |
| `csrc/kernels/block_reduce.cuh` | `warp_sum`, `warp_max`, `block_reduce`, gói vector `Pack<T, VEC>` |
| `csrc/kernels/rmsnorm.cu` | RMSNorm fp16/fp32, tích luỹ fp32, vector 16 byte, một block một hàng |
| `csrc/kernels/softmax.cu` | Softmax 3 lượt và online (một lượt max+tổng) |
| `csrc/kernels/reduce_op.cu`, `csrc/ext.cpp` | Gắn vào PyTorch (pybind11) |
| `engine/ops.py` | `torch.utils.cpp_extension.load` (JIT, sm_75, `build/ext/`) |
| `tests/test_kernels.py` | 108 test: 11 shape × dtype × biến thể, shape lẻ, con trỏ lệch, giá trị lớn, -inf, input sai |
| `bench/bench_kernels.py` | GB/s, % trần → `results/kernels_block4.json` |
| `docs/notes/reduction.md`, `docs/PERF.md` | Bảng từng phiên bản + chỉ số Nsight Compute |

---

## 1. Reduction: từ 2,3 GB/s đến 188 GB/s

### Hình dung
Cần đếm tổng tiền trong 64 triệu phong bì với 14 phòng × 1024 người.
- **v0:** mọi người xếp hàng trước **một** két sắt, mỗi người bỏ một phong bì vào và cộng sổ. Song song trên giấy, tuần tự trên thực tế.
- **v1/v2:** mỗi nhóm 256 người, mỗi người cầm một phong bì; cộng theo cặp trong nhóm (cây), 8 vòng, rồi trưởng nhóm cộng vào két. v1 chọn người làm việc theo “số thứ tự chẵn, chia hết cho 4…” nên các tổ 32 người có người làm người nghỉ và tốn thời gian tính phép chia; v2 cho “nửa đầu cộng với nửa sau” nên cả tổ cùng làm hoặc cùng nghỉ.
- **v3:** mỗi người tự cộng **nhiều** phong bì trong đầu (thanh ghi) trước, rồi trong tổ 32 người truyền tay nhau số (shuffle) không cần bảng chung, cuối cùng mỗi nhóm một lần vào két.
- **v4:** như v3 nhưng mỗi lần lấy **4 phong bì một lúc**.

### Cơ chế
- v0 (`csrc/kernels/reduce.cu:15`): `atomicAdd(out, x[i])` — mọi atomic vào cùng địa chỉ được L2 xử lý tuần tự: 117,9 ms / 64 M = 1,76 ns mỗi phép.
- v1 (`:23`), v2 (`:39`): shared memory `s[256]`, vòng `for` 8 bước, mỗi bước `__syncthreads()` để mọi luồng thấy kết quả bước trước.
- Warp shuffle (`:54`): `v += __shfl_down_sync(0xffffffff, v, off)` với off = 16, 8, 4, 2, 1: luồng l đọc thanh ghi của luồng l+off **trực tiếp**, không qua shared, không cần barrier (các luồng trong warp chạy đồng bộ theo lệnh). 5 bước cho 32 số.
- `block_sum` (`:61`): mỗi warp rút gọn → lane 0 ghi `warp_part[wid]` → `__syncthreads` → warp 0 rút gọn 8 giá trị.
- v3 (`:75`): vòng grid-stride `for (i = gtid; i < n; i += gridDim*blockDim) acc += x[i]` — lưới cố định 14 SM × 4 block × 256 luồng (occupancy 100%), mỗi luồng cộng ~4 700 phần tử.
- v4 (`:86`): nạp `float4` (lệnh SASS `LDG.E.128`), xử lý riêng phần đầu chưa căn 16 byte và phần đuôi `n % 4`.

### Vì sao không làm đơn giản hơn
- Dừng ở v2 (“cây chuẩn sách giáo khoa”) chỉ được 23% trần. Nút thắt không phải bộ nhớ mà là **số lệnh**: ncu đếm 215 M lệnh warp cho v2 so với 6,3 M cho v4.
- Dừng ở v3 được 71%: đủ ít lệnh nhưng mỗi lệnh nạp chỉ 4 byte; muốn giữ ~48 KB “đang bay” (Little's law, khối 2) cần nhiều lệnh nạp chờ đồng thời hơn số warp cho phép. `float4` nhân 4 số byte mỗi lệnh.
- `atomicAdd` cuối mỗi block (thay vì kernel thứ hai rút gọn các tổng block) làm thứ tự cộng không cố định → kết quả fp32 có thể lệch vài ULP giữa các lần chạy. Chấp nhận vì test so với tổng double có ngưỡng; nếu cần tái lập bit, dùng hai kernel.

### Kiểm chứng
`make -C csrc && build/bench/reduce` (256 MiB):

| Phiên bản | ms | GB/s | % trần 188,5 |
|---|---|---|---|
| v0 | 117,9 | 2,3 | 1,2% |
| v1 | 9,43 | 28,5 | 15% |
| v2 | 6,18 | 43,4 | 23% |
| v3 | 2,00 | 134,3 | 71% |
| **v4** | **1,43** | **188,0** | **99,7%** |
| torch.sum | 1,44 | 186,7 | 99% |

**Nghiệm thu “≥80% băng thông DRAM”: đạt (99,7%).** `uv run pytest tests/test_kernels.py -k reduce`: 35 ca (7 kích thước từ 1 tới 3 000 001 × 5 phiên bản) + con trỏ lệch.

---

## 2. Đọc Nsight Compute

### Hình dung
Đồng hồ bấm giờ chỉ nói “chậm”. Nsight Compute là máy chụp X-quang: nói kernel đang **chờ cái gì**.

### Cơ chế (chỉ số dùng trong khối này)
- `dram__throughput.avg.pct_of_peak_sustained_elapsed`: bus DRAM bận bao nhiêu %. v4: 97,9%.
- `smsp__inst_executed.sum`: tổng số lệnh warp. Giảm từ 523 M (v1) → 6,3 M (v4).
- `smsp__thread_inst_executed_per_inst_executed.ratio`: số luồng thật sự chạy mỗi lệnh (32 = không phân kỳ). v1: 31,94 — phân kỳ ít hơn ta tưởng.
- Stall reasons (`smsp__average_warps_issue_stalled_*_per_issue_active`): **long_scoreboard** = chờ bộ nhớ global/local; **barrier** = chờ `__syncthreads`; **short_scoreboard** = chờ shared memory/MUFU. v2: barrier 4,6 + long 4,0 + short 3,5 (lẫn lộn, không bên nào bão hoà); v4: long 145 (chỉ còn chờ DRAM — đúng kiểu memory-bound “khoẻ mạnh”).
- Occupancy (`sm__warps_active`): v4 99,97%.

### Vì sao không làm đơn giản hơn
Chỉ nhìn GB/s thì không biết v1 chậm vì phân kỳ hay vì lệnh — và đoán sai (đa số tài liệu nói “phân kỳ”). ncu cho thấy trên máy này `%` và số lệnh là chính.

### Kiểm chứng
Lệnh đầy đủ ở cuối `docs/notes/reduction.md`. Cần `sudo` (ADR-0001). File `.ncu-rep` ở `results/raw/` (không commit).

---

## 3. Softmax ổn định số và online softmax

### Hình dung
Softmax biến điểm số thành xác suất: `exp(x_i) / Σ exp(x_j)`. Với x = 1000, `exp(1000)` tràn vô cực. Mẹo: trừ đi giá trị lớn nhất m trước (`exp(x − m)` ≤ 1) — kết quả không đổi vì thừa số `exp(−m)` triệt tiêu ở tử và mẫu.

### Cơ chế (`csrc/kernels/softmax.cu`)
- **3 lượt:** (1) m = max hàng (`block_reduce<true>`); (2) d = Σ exp(x − m); (3) ghi `exp(x − m) / d`.
- **Online** (Milakov & Gimelshein 2018), `md_merge` (`:14`): duy trì cặp (m, d). Gặp phần tử x: `m' = max(m, x)`, `d' = d·exp(m − m') + exp(x − m')`. Hai cặp gộp được theo cùng công thức → dùng được trong cây shuffle. Đọc x 2 lượt thay vì 3.
- -inf (mask): `exp(-inf − (-inf))` = exp(NaN) → `md_merge` xử lý riêng; hàng toàn -inf trả NaN, **giống** `torch.softmax`.
- Một block một hàng, `threads = min(1024, ⌈N/VEC⌉ làm tròn 32)`, vector 16 byte khi N chia hết và con trỏ căn 16 byte.

### Vì sao không làm đơn giản hơn
- Không trừ max: test `test_softmax_large_logits_and_masks` (x = 1000, 60 000) cho inf/NaN.
- Online softmax là ý tưởng cốt lõi của FlashAttention (khối 10): khi không thể giữ cả hàng, phải gộp từng mảnh. Ở đây nó **chậm hơn** (kết quả âm, mục 5) nhưng cần học ngay vì khối 10 phụ thuộc.

### Kiểm chứng
`uv run pytest tests/test_kernels.py -k softmax` (44 ca + ca đặc biệt). Sai số công bố: fp16 atol 1e-3 / rtol 1e-2 so với softmax fp32 ép fp16; fp32 atol 1e-5.

---

## 4. RMSNorm fp16 vào, tích luỹ fp32

### Hình dung
Như khối 1, nhưng giờ một kernel làm hết: đọc hàng, tính độ lớn trung bình, chia, nhân trọng số, ghi ra.

### Cơ chế (`csrc/kernels/rmsnorm.cu:12`)
1. Mỗi luồng đọc gói 8 half (16 byte), cộng `f*f` vào `ss` **fp32**.
2. `block_reduce<false>` → mọi luồng có tổng; `r = rsqrtf(ss/H + eps)`.
3. Đọc lại hàng (lúc này nằm trong L1/L2), `normed = half(x·r)`, `y = half(normed · w)` — **cùng thứ tự làm tròn** với `engine/model.py:rms_norm` (ép dtype rồi mới nhân w).
- Host (`:46`): kiểm GPU, dtype giống nhau, `w.shape == [H]`, `contiguous()`, chọn VEC=8 (fp16)/4 (fp32) chỉ khi H chia hết và 3 con trỏ căn 16 byte, ngược lại VEC=1.

### Vì sao không làm đơn giản hơn
- Tích luỹ fp16: 896 số cỡ 100 → tổng bình phương ~9·10⁶ ≫ 65 504 (max fp16) → inf. Test `test_rmsnorm_large_values_no_fp16_overflow`.
- Bản PyTorch tự viết của khối 1 chạy ~6 kernel (float, pow, mean, rsqrt, mul, cast, mul) và ghi/đọc tensor trung gian fp32 → 9% trần. Kernel gộp đọc x hai lần (lần hai trúng cache) và ghi y một lần.

### Kiểm chứng
`uv run python -m bench.bench_kernels`:

| Shape | CUDA | PyTorch (engine/model.py) | % trần CUDA |
|---|---|---|---|
| [1, 896] (decode batch 1) | 4,6 µs | 58,2 µs | 0,6% (chặn bởi độ trễ launch) |
| [32, 896] | 4,8 µs | 58,4 µs | 13% |
| [4096, 896] (prefill) | 87 µs | 837 µs | **89,5%** |
| [16384, 4096] | 1 538 µs | 14 874 µs | **92,6%** |

**Nghiệm thu “≥80% băng thông”: đạt ở shape đủ lớn.** Với decode batch 1 (1 hàng = 3,6 KB) không kernel nào đạt nổi: 4,6 µs là chi phí launch + một vòng độ trễ DRAM; chỉ số đúng ở đây là **µs tuyệt đối** (giảm 12,6×). Ý nghĩa trên roofline: RMSNorm có cường độ ~1 FLOP/byte → nằm ở dốc trái; trần của nó là băng thông, và ta đạt 90%.

---

## 5. Kết quả âm: online softmax chậm hơn 3 lượt

| Shape | 3 lượt | Online | torch.softmax |
|---|---|---|---|
| [1, 151936] (logits sampling) | 25,5 µs | 30,4 µs | 45,8 µs |
| [8, 151936] | 58,9 µs | 50,2 µs | 68,9 µs |
| [4096, 4096] | **426 µs (83,6%)** | 584 µs (61%) | 957 µs |
| [7168, 512] (attention 14 head × 512) | **86,9 µs (89,6%)** | 118,7 µs | 95,0 µs |

Vì sao: hàng 8 KB nằm trong L1/L2 sau lượt đầu, nên “đọc 3 lần” thực tế chỉ tốn DRAM 1 lần. Online tốn 2 `expf` + so sánh/nhánh cho **mỗi phần tử** ở lượt đầu → kernel chuyển sang chặn bởi tính toán. Online chỉ thắng khi hàng không vừa cache (ví dụ [8, 151936] = 2,4 MB vượt L2). Giữ cả hai, ghi vào PERF.md.

## 6. Bẫy đã gặp thật

1. **`alignas(16)` trên gói vector**: `struct alignas(16) Pack<T, VEC>` làm `Pack<half, 1>` chiếm 16 byte thay vì 2; `p[i]` nhảy 16 byte → đọc sai hoàn toàn. Test bắt ở shape `(3, 7)` fp16 (lệch 2,49); shape `(4, 1)` lại qua vì chỉ đọc phần tử 0 — **may mà có shape lẻ**. Sửa: `alignas(sizeof(T) * VEC)`.
2. **Thiếu `ninja`**: `cpp_extension.load` báo “Ninja is required”. `uv add ninja`. Biên dịch JIT lần đầu ~77 s.
3. **`exit()` trong extension**: `CUDA_CHECK` của microbenchmark gọi `exit(1)` — trong server sẽ giết cả tiến trình. `csrc/common.cuh` ném `std::runtime_error` khi có `TORCH_EXTENSION_NAME`.
4. **Throttle công suất**: cuối lượt đo kernel, GPU 82 °C, 1365 MHz, `throttle_reasons = 0x4` (SW power cap, 48 W). Các số softmax cuối có thể thấp hơn vài %.
5. `ncu` đo **mọi** lần launch nếu không giới hạn: phải `-k <tên> -c 1`.

## 7. Bài tập cho bạn

1. **Viết lại reduction không nhìn code** (v2 → v3 → v4) trong `scratch/reduce.cu`, test: `uv run pytest tests/test_kernels.py -k reduce` (sau khi trỏ `reduce_op.cu` sang file của bạn). Mục tiêu ≥ 180 GB/s với `build/bench/reduce`.
2. Thêm v5: mỗi luồng 2 `float4` mỗi vòng (unroll ×2). Có nhanh hơn v4 không? Giải thích bằng ncu.
3. Đổi v3 sang lưới `sm * 1` block: GB/s còn bao nhiêu? Liên hệ Little's law.
4. Viết softmax online **chia hai pha**: mỗi luồng tính max cục bộ trước rồi tổng cục bộ (vẫn một lượt đọc, nhưng 1 `expf`/phần tử). Có thắng 3 lượt ở [4096, 4096] không?
5. Viết lại RMSNorm cho trường hợp H ≤ 1024 với một warp một hàng (nhiều hàng mỗi block). So với bản hiện tại ở [32, 896].
6. Chạy `sudo ncu --set full -k rmsnorm_kernel -c 1 ...` trên `[4096, 896]` và đọc mục Memory Workload Analysis: L1 hit rate của lượt đọc thứ hai là bao nhiêu?

## 8. Câu hỏi phỏng vấn

1. **Viết reduction nhanh nhất có thể; vì sao từng bước nhanh hơn?** — Grid-stride trong thanh ghi, vector load, warp shuffle, một atomic mỗi block; nêu số lệnh và byte đang bay.
2. **`__shfl_down_sync` vs `__shfl_xor_sync`?** — down: chỉ lane 0 có tổng; xor (butterfly): mọi lane có tổng — tiện khi mọi luồng cần kết quả (softmax, RMSNorm).
3. **Vì sao cần `__syncthreads` trong cây shared nhưng không cần trong shuffle?** — Shared dùng chung giữa các warp không đồng bộ; shuffle trong một warp, lệnh đồng bộ theo mask.
4. **Softmax ổn định số thế nào; online softmax là gì, dùng ở đâu?** — Trừ max; cặp (m, d) gộp được; FlashAttention, flash-decoding.
5. **Vì sao RMSNorm phải tích luỹ fp32?** — Tràn 65 504 và mất chính xác cộng dồn với mantissa 10 bit.
6. **Đọc Nsight Compute: “long scoreboard” cao nghĩa là gì?** — Warp chờ dữ liệu từ bộ nhớ global; tốt nếu DRAM throughput đã ~100%, xấu nếu không.
7. **Kernel một hàng 896 phần tử có đạt 80% băng thông được không?** — Không: 3,6 KB quá nhỏ, bị chặn bởi độ trễ launch/DRAM; phải gộp (fusion) hoặc batch nhiều hàng.
8. **Khi nào online softmax chậm hơn 3 lượt?** — Khi hàng vừa cache nên đọc lại rẻ, còn online tốn thêm `expf`.
