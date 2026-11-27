# Khối 6 (tuần 11–12): GEMV fp16 — trái tim của decode

> Mục tiêu khối: viết kernel nhân ma trận–vector đọc trọng số **gần trần băng thông**, vì mỗi bước decode thực chất là ~170 phép GEMV đọc ~1 GB trọng số. Thêm “GEMV dày” cho batch 2–8 để sửa đúng chỗ khối 5 bị chặn (cuBLAS fp16 M ≥ 2 chậm 30×).

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `csrc/kernels/gemv.cu` | v0 naive, v1 warp/hàng, v2 + vector 16 B, v3 + split-K + batch M ≤ 8; bản column-major để đo coalescing |
| `engine/ops.py` | `ops.gemv(x, w, b, version, split_k)`, `ops.gemv_colmajor` |
| `tests/test_gemv.py` | 113 test so với `F.linear` (tham chiếu fp32) |
| `bench/bench_gemv.py` | GB/s theo shape × M × phiên bản, W xoay vòng chống L2 |
| `docs/notes/gemv.md` | Bảng đầy đủ + phân tích ncu |

---

## 1. Vì sao decode là GEMV

### Hình dung
Mỗi bước decode, mỗi chuỗi mang đúng **một** vector 896 số đi qua ~170 ma trận. Nhân một vector với ma trận nghĩa là đọc **mọi** phần tử ma trận đúng một lần và mỗi phần tử chỉ dùng cho 1 phép nhân-cộng. Như đọc cả cuốn danh bạ chỉ để cộng một cột: thời gian là thời gian lật trang, không phải thời gian cộng.

### Cơ chế
`y[M, N] = x[M, K]·W[N, K]ᵀ`. Byte ≈ 2NK, FLOP = 2MNK → cường độ ≈ M FLOP/byte. M ≤ 8 nằm sâu dưới điểm gãy 16,7 → trần = 188,5 GB/s. Bảng byte/thời gian tối thiểu từng lớp: `docs/notes/gemv.md` mục 1 (gate/up/down 8,7 MB → 46 µs; lm_head 272 MB → 1,44 ms, tức **27%** mỗi bước decode chỉ riêng lm_head).

### Vì sao không làm đơn giản hơn
Dùng cuBLAS: ở M = 1 cuBLAS đạt 60–77%, ở M ≥ 2 trên máy này rơi xuống 3% (HMMA không có Tensor Core). Đó là toàn bộ lý do continuous batching ở khối 5 chỉ được 1,02×.

---

## 2. Coalescing: bố trí trọng số và cách chia việc

### Hình dung
Bộ nhớ giao hàng theo **thùng 32 byte**. Nếu 32 người trong tổ (warp) mỗi người cần một món nằm ở 32 thùng khác nhau, xe phải chở 32 thùng để dùng 64 byte. Nếu 32 người cần 32 món nằm liền nhau trong 2 thùng, xe chở 2 thùng.

### Cơ chế (`csrc/kernels/gemv.cu`)
- **v0** (một luồng một hàng): luồng t đọc `W[t, k]`; hai luồng liền nhau cách nhau K·2 = 1 792 byte → mỗi lệnh nạp của warp = 32 thùng khác nhau. **11–12% trần.**
- **Column-major** (`gemv_colmajor`, W chuyển vị [K, N], một luồng một **cột**): luồng liền nhau đọc `Wt[k, n]`, `Wt[k, n+1]`… liền nhau → coalesce. 91% ở gate (4 864 luồng) nhưng 30% ở q/o (896 luồng: không đủ warp che độ trễ).
- **v1** (một warp một hàng, giữ row-major của PyTorch): lane l đọc `W[n, l], W[n, l+32], …` → 32 lane đọc 64 byte liền nhau. Rút gọn bằng `warp_sum` (shuffle, khối 4). 93% ở lớp lớn, và **không cần chuyển vị** trọng số.

### Vì sao không làm đơn giản hơn
Chuyển vị W sang column-major lúc nạp model cũng coalesce, nhưng phụ thuộc N lớn để đủ luồng, và làm hỏng bố trí cho prefill (GEMM). Warp/hàng coalesce trên bố trí sẵn có và có N warp (đủ cho mọi lớp trừ k/v).

### Kiểm chứng
`uv run python -m bench.bench_gemv` — cột v0 / col-major / v1 trong bảng ở `docs/notes/gemv.md` mục 2.

---

## 3. Vector load 128-bit, half2, tích luỹ fp32

### Cơ chế
- v2/v3: mỗi lane nạp `uint4` (16 byte = 8 half) bằng `__ldg` (đường read-only), lệnh SASS `LDG.E.128.CONSTANT`. `dot8` (`gemv.cu`) tách thành 4 `__half2` → `__half22float2` → 8 `fmaf` vào bộ tích luỹ **fp32**.
- Điều kiện: K % 8 == 0 và x, W căn 16 byte — host kiểm (`aligned16`), sai thì lùi về v1 (vô hướng). Bẫy weeks/Q1.md: địa chỉ không căn 16 byte → lỗi “misaligned address” (thử: `test_misaligned_falls_back`).

### Vì sao không làm đơn giản hơn
Tích luỹ fp16 (`__hfma2` thẳng): ít lệnh hơn nhưng tổng 896–4 864 tích có thể mất chính xác/tràn; giữ fp32 để khớp `F.linear` (test sai số atol 2e-3 + rtol 1e-2 so với tích fp32).

### Kiểm chứng
Ở lớp lớn, v2 ≈ v1 (đã ở 93%); khác biệt thấy rõ ở số lệnh (ncu). M = 1 gate: 1,48 M lệnh, issue active 36%, stall chủ yếu “long scoreboard” 16 (chờ DRAM) — đúng dáng memory-bound.

---

## 4. Split-K cho ma trận hẹp

### Hình dung
k_proj chỉ có 128 hàng: 128 tổ thợ cho 14 phân xưởng × 32 chỗ = 448 chỗ → xưởng trống 70%. Split-K: mỗi hàng chia cho 2–4 tổ, mỗi tổ làm một đoạn K, cuối cùng cộng lại.

### Cơ chế
`v3_splitk<M, S>`: block 4 warp; S warp liền nhau cùng một hàng, warp `seg` lấy chunk `c ≡ lane + 32·seg (mod 32·S)`. Kết quả từng warp vào `part[wid][m]` (shared), `__syncthreads`, warp `seg = 0` cộng S phần và ghi. `choose_s`: N ≥ 1 024 → S = 1; N ≥ 512 → 2; nhỏ hơn → 4.

### Vì sao không làm đơn giản hơn (và kết quả âm)
Đo thật: k/v 128×896 M = 1: S = 1 → 4,77 µs; S = 2 → 4,60; S = 4 → 4,43 µs — gần như không đổi, 28% trần. Ma trận 229 KB truyền trong 1,2 µs; phần còn lại là độ trễ launch + một vòng DRAM (~3 µs). Split-K đúng về lý thuyết nhưng không phải nút thắt ở đây. Lời giải thật: **gộp q, k, v thành một GEMV** 1 152 × 896 (khối 11, fusion) — một lần trả độ trễ thay vì ba.

---

## 5. GEMV dày (batch 2–8): tái dùng trọng số

### Hình dung
Lật danh bạ một lần nhưng cộng **8 cột** cùng lúc. Chi phí lật trang (đọc W) chia cho 8 chuỗi.

### Cơ chế
Template `M`: mỗi lane giữ `acc[M]`; nạp một đoạn W 16 byte, nhân với M đoạn x tương ứng (x chỉ 896–4 864 half mỗi chuỗi, nằm trong L1). `shfl_xor` cho mọi lane có tổng nên lane m ghi đầu ra của chuỗi m.

### Kiểm chứng (µs; cuBLAS fp16 trong ngoặc)

| Lớp | M=1 | M=2 | M=4 | M=8 |
|---|---|---|---|---|
| gate/up | 49,4 (64) | 50,9 (1 792) | 55,4 (1 795) | 89,5 (1 792) |
| down | 49,1 (63) | 49,9 (1 624) | 53,7 (1 626) | 85,3 (1 629) |
| lm_head | 1 460 (1 883) | 1 475 (50 481) | 1 621 (50 593) | 2 756 (50 470) |

M = 2 gần như **miễn phí** (thêm 3%), M = 4 thêm 12%, M = 8 thêm 80%. ncu M = 8: lệnh 2,7× M = 1, stall chờ DRAM gần 0, issue 57% → hết chờ bộ nhớ, giờ chờ **lệnh** (8 lần nạp x + chuyển kiểu cho mỗi đoạn W). Vẫn nhanh hơn cuBLAS 20×.

---

## 6. Ý nghĩa trên roofline và cho engine

- Lớp lớn đạt 93–99% trần ở M = 1 → GEMV không còn là chỗ để tối ưu ở batch 1. Tổng thời gian GEMV một bước (24 × (2·11,1 + 2·4,4 + 2·49,4 + 49,1) + 1 460 µs) ≈ **5,75 ms**, tức 92% của trần 5,27 ms (khối 2). Phần còn lại của TPOT 14 ms là attention, RMSNorm, RoPE, ghi KV, sampling và **chi phí host**.
- M = 2–8: một bước 8 chuỗi tốn ~1,8× bước 1 chuỗi thay vì ~30× (cuBLAS) → continuous batching có cơ hội đạt mục tiêu ở tuần cổng.

## 7. Bẫy đã gặp thật

1. **Tên namespace trùng tên hàm**: `namespace gemv` và `torch::Tensor gemv(...)` → nvcc “"gemv" has already been declared”. Đổi namespace thành `gk`.
2. **L2 làm đẹp số**: k/v 229 KB nằm gọn trong L2 1 MiB; gọi lặp cùng một W sẽ đo L2 (~380 GB/s), không phải DRAM. Bench xoay vòng ≥16 MiB bản sao W.
3. **`sudo ncu` với Python**: dưới sudo mất PATH của venv → `cpp_extension` báo thiếu ninja; phải truyền `PATH=.venv/bin:$PATH PYTHONPATH=$PWD`, rồi `chown` lại `build/` (root ghi file vào đó).
4. Throttle công suất cuối lượt đo (1455 MHz, 49 W): số lm_head M = 8 có thể thấp hơn vài %.

## 8. Bài tập cho bạn

1. **Viết lại GEMV warp/hàng không nhìn code** (45 phút, mục tiêu phỏng vấn), cắm vào `ops.gemv(version=1)`; `uv run pytest tests/test_gemv.py -k "version1 or 1-"`.
2. Tối ưu M = 8: chuyển đoạn W sang 8 float **một lần** rồi dùng cho cả M chuỗi. Đo lại gate M = 8 — vượt 70% trần được không?
3. Viết bản gộp qkv: nối W_q, W_k, W_v thành [1152, 896] lúc nạp model; so thời gian 1 GEMV với 3 GEMV.
4. Đọc SASS: `cuobjdump -sass build/ext/gemv.cuda.o | grep LDG` — tìm `LDG.E.128.CONSTANT`.
5. Chạy `sudo ncu --set full` cho v0 trên gate và đọc “Memory Workload Analysis”: sectors/request bao nhiêu? (Gợi ý: ~32 so với ~4 của v1.)

## 9. Câu hỏi phỏng vấn

1. **Viết GEMV fp16 đạt gần trần băng thông.** — Warp/hàng, vector 16 B, tích luỹ fp32, shuffle reduce; giải thích coalescing.
2. **Vì sao decode LLM là memory-bound?** — Cường độ ≈ batch FLOP/byte, ≪ điểm gãy; trần = byte trọng số / băng thông.
3. **Row-major vs column-major cho GEMV?** — Row-major: warp/hàng coalesce; column-major: luồng/cột coalesce nhưng cần N đủ lớn.
4. **Split-K khi nào có ích?** — Khi số hàng quá ít để lấp GPU và ma trận đủ lớn; ma trận vài trăm KB bị chặn bởi độ trễ — gộp ma trận tốt hơn.
5. **Batch nhỏ (2–8) khác batch 1 thế nào?** — Tái dùng trọng số; chi phí thêm chủ yếu là lệnh và nạp x; tới một M nào đó thành compute/issue-bound → chuyển sang GEMM.
6. **Vì sao cuBLAS fp16 chậm trên GTX 1650 ở M ≥ 2?** — Heuristic chọn kernel HMMA (Tensor Core) mà TU117 không có Tensor Core thật.
7. **Vector load cần điều kiện gì?** — Căn 16 byte, K chia hết số phần tử gói; có đường lùi.
