# Khối 19 (tuần 40–41): Tensor Core — lý thuyết, và vì sao laptop không dùng được

> Mục tiêu khối: hiểu Tensor Core thay đổi roofline thế nào; viết GEMM bằng WMMA rồi `mma.sync`. Ngân sách cloud = 0 → **không thuê GPU**: phần chạy trên máy có Tensor Core thật là **NOT DONE**. Kết quả trên laptop: WMMA và `mma.sync`+`ldmatrix` **biên dịch ra HMMA.1688 thật, chạy đúng số (0/1 048 576 sai)**, nhưng chỉ **~580–690 GFLOP/s — chậm ~10× so với HFMA2 (6 104)**. Ghi chú sâu: [notes/tensor-core.md](../notes/tensor-core.md).

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `csrc/bench/tensor_core.cu` | (1) thông lượng chuỗi `mma.sync` m16n8k8 f16/f32 vs HFMA2; (2) GEMM WMMA 16x16x16; (3) GEMM `mma.sync` + `ldmatrix`, tile 64x64 / warp 32x32; (4) GEMM FFMA cùng tile; kiểm đúng với tham chiếu CPU |
| `tests/test_tensor_core.py` | biên dịch + chạy, đòi 0 phần tử sai; SASS phải chứa `HMMA.1688.F32` và `LDSM.16.M88.4` |
| `results/tensor_core.txt` | đầu ra đo |
| `docs/notes/tensor-core.md` | các đời Tensor Core, fragment, swizzle, FA2, Hopper, roofline |

## 1. Fragment: ai giữ phần tử nào

### Hình dung
Một lệnh `mma.sync` là cả warp cùng nhân một khối 16x8x8. Không luồng nào giữ cả ma trận; mỗi luồng giữ vài mảnh theo một **bản đồ cố định**. Viết sai bản đồ thì kết quả vẫn ra số — chỉ là số sai.

### Cơ chế
Luồng l: g = l/4, t = l%4. A (16x8, hàng): a0 = A[g][2t..2t+1], a1 = A[g+8][2t..2t+1]. B (8x8, cột): b0 = B[2t..2t+1][g]. C fp32: (c0, c1) ở hàng g, (c2, c3) ở hàng g+8, cột 2t..2t+1. `ldmatrix.x4`: luồng 8j..8j+7 đưa địa chỉ 8 hàng của ma trận j, phần cứng phát dữ liệu về đúng bản đồ trên. Mẹo trong `gemm_mma`: lưu B **chuyển vị** (Bt[N][K]) để toán hạng "col" nạp bằng `ldmatrix` không cần `.trans`.

### Vì sao không làm đơn giản hơn
WMMA giấu bản đồ (đơn giản hơn) nhưng bắt nạp từ bộ nhớ bằng `load_matrix_sync` → không điều khiển được thứ tự shared, không swizzle, không trộn epilogue. Mọi thư viện nhanh (CUTLASS, FlashAttention) dùng `mma.sync`/`wgmma` trực tiếp.

### Kiểm chứng
`uv run pytest tests/test_tensor_core.py` — đầu ra đặt NaN trước khi chạy để ô nào bản đồ bỏ sót sẽ lộ ra.

## 2. Thí nghiệm then chốt: HMMA trên TU117

```
TPUT mma.sync m16n8k8 f16 acc        686.5 GFLOP/s
TPUT mma.sync m16n8k8 f32 acc        581.2 GFLOP/s
TPUT HFMA2 (đối chứng)              6104.3 GFLOP/s
GEMM WMMA 16x16x16 (naive)   3.765 ms  570.4 GFLOP/s  sai 0/1048576
GEMM mma.sync+ldmatrix 64x64 3.875 ms  554.2 GFLOP/s  sai 0/1048576
GEMM FFMA cùng tile          2.042 ms 1051.8 GFLOP/s  sai 0/1048576
```

- Hai GEMM Tensor Core (một bản ngây thơ đọc thẳng global, một bản có shared + ldmatrix) **cùng tốc độ ~560 GFLOP/s** = đúng trần lệnh HMMA đo riêng. Tức cổ chai là chính lệnh HMMA, không phải bộ nhớ.
- ncu: ≈ 296 chu kỳ/lệnh HMMA.1688 mỗi SMSP (T4, theo spec 65 TFLOP/s: ~8). GTX 16xx dùng chung ISA sm_75 với T4 nhưng **cắt bỏ khối Tensor Core**; lệnh vẫn được thực thi (đúng số) bằng đường chậm.
- Đây là nguyên nhân gốc của con số "cuBLAS fp16 M ≥ 2 chậm 33×" từ tuần 6, và là lý do mọi GEMV/GEMM của dự án dùng HFMA2.

## 3. Tensor Core đổi roofline

Điểm gãy laptop 34 FLOP/byte; T4 203; A100 153; H100 296 (bảng ở notes mục 7). Câu trả lời nghiệm thu, một câu: **Tensor Core nâng trần tính 10–150× nhưng không đổi băng thông, nên đẩy điểm gãy sang phải — prefill/batch lớn nhanh lên tương ứng, còn decode B nhỏ (cường độ ~1) không nhanh hơn chút nào; ở máy mới, phần không-matmul (softmax, norm, host) thành cổ chai mới.**

## 4. Bẫy đã gặp thật
1. **Tưởng "sm_75 = có Tensor Core"**. Compute capability là ISA, không phải phần cứng. Phải đo.
2. **Đo thông lượng mma bằng một bộ tích luỹ** → đo độ trễ chứ không phải thông lượng. Bản đo giữ 4 bộ tích luỹ độc lập × 16 warp/SMSP.
3. **`ldmatrix` với tile không đệm**: hàng 64 byte → xung đột bank 4 chiều. `PAD = 8` half.
4. Tham chiếu CPU phải dùng **đúng giá trị fp16 đã làm tròn** (fA = half→float), nếu không sai số làm tròn đầu vào bị tính nhầm là lỗi kernel.

## 5. Bài tập cho bạn
1. Viết lại `gemm_mma` không nhìn (45 phút): chỉ cần đúng. Kiểm: `make -C csrc ../build/bench/tensor_core && build/bench/tensor_core | grep KIEM`.
2. Thay `PAD` bằng swizzle XOR `c ^ (r % 4)` theo đơn vị 16 byte; kiểm đúng như trên, đo bằng `sudo ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum build/bench/tensor_core`.
3. Tính trên giấy: GEMM 4096³ trên T4 mất bao nhiêu ms nếu đạt 70% đỉnh? Trên laptop với HFMA2 80%? Tỷ lệ?
4. Nếu được dùng GPU có Tensor Core (Colab T4 miễn phí cũng được), chạy `build/bench/tensor_core` và điền cột "T4 đo" trong notes mục 3 — **phần này NOT DONE**.

## 6. Câu hỏi phỏng vấn
1. GTX 1650 có compute capability 7.5 như T4. Vì sao cuBLAS fp16 lại chậm trên nó? *Gợi ý: ISA vs phần cứng; HMMA chạy đường chậm; số đo 581 vs 6 104 GFLOP/s.*
2. Bố trí fragment C của m16n8k8? *Gợi ý: g = lane/4, t = lane%4; hàng g và g+8, cột 2t, 2t+1.*
3. `ldmatrix` giải quyết vấn đề gì? *Gợi ý: một lệnh thay 4–8 LDS 32-bit, đúng bố trí, 8 hàng × 16 byte.*
4. Vì sao FA2 nhanh hơn FA1? *Gợi ý: vòng ngoài Q, O trong thanh ghi, trì hoãn chia, chia việc warp theo Q.*
5. TMA và wgmma thay đổi cách viết kernel thế nào? *Gợi ý: chép bất đồng bộ do phần cứng tính địa chỉ; MMA đọc shared trực tiếp; producer/consumer warpgroup.*
6. Tensor Core có giúp decode batch 1 không? *Gợi ý: cường độ ~1 FLOP/byte, memory-bound mọi máy; giúp bằng lượng tử chứ không bằng FLOP.*
7. Swizzle là gì, vì sao hơn padding? *Gợi ý: XOR chỉ số cột theo hàng, không tốn shared, cần cho TMA.*
