# Tensor Core: lý thuyết + bằng chứng đo trên GTX 1650 (khối 19)

> Ngân sách cloud = 0 nên **không thuê GPU** (tuần 41 buổi 1, 3: NOT DONE). Mọi số dưới đây đo trên laptop (GTX 1650 GDDR6, TU117, sm_75). Lệnh tái tạo: `make -C csrc ../build/bench/tensor_core && build/bench/tensor_core` → `results/tensor_core.txt`; test: `uv run pytest tests/test_tensor_core.py`.

## 1. Tensor Core qua các đời

| Đời | Card ví dụ | Lệnh (PTX/SASS) | Kích thước một lệnh (warp) | fp16 dày (đỉnh, ước) | Ghi chú |
|---|---|---|---|---|---|
| Volta sm_70 | V100 | `wmma`, `mma.sync.m8n8k4` / HMMA.884 | 4 "quadpair" × 8x8x4 | 125 TFLOP/s | thế hệ đầu, chỉ fp16 |
| Turing sm_75 | T4, RTX 2080 | `mma.sync.m16n8k8`, `ldmatrix` / HMMA.1688 | 16x8x8 | T4: 65 | thêm INT8/INT4 (IMMA) |
| Turing **TU116/TU117** | GTX 1650/1660 | **cùng ISA sm_75** | — | — | **không có Tensor Core**; HMMA vẫn chạy (mục 3) |
| Ampere sm_80 | A100 | `mma.sync.m16n8k16`, `cp.async` | 16x8x16 | 312 | bf16, tf32, sparsity 2:4 |
| Ada sm_89 | L4, RTX 4090 | như Ampere + fp8 | 16x8x32 (fp8) | 4090: ~165 (fp16 acc fp32) | fp8 |
| Hopper sm_90 | H100 | `wgmma.mma_async` (warpgroup = 4 warp), TMA | đến 64x256x16 / warpgroup | 990 | bất đồng bộ, toán hạng B (và A) đọc thẳng shared |
| Blackwell sm_100 | B200 | `tcgen05.mma`, Tensor Memory | 1–2 SM | ~2 250 | tích luỹ ở bộ nhớ riêng (TMEM) |

Ý chính: mỗi đời **làm to lệnh** (một lệnh làm nhiều FMA hơn) và **tách khỏi thanh ghi** (Hopper đọc từ shared, Blackwell giữ C ngoài thanh ghi) — vì cổ chai chuyển từ "tính" sang "nuôi dữ liệu cho bộ tính".

## 2. Ba tầng lập trình

- **WMMA** (`nvcuda::wmma`, C++): fragment 16x16x16 "mờ" — không biết luồng nào giữ phần tử nào. Dễ, đúng, nhưng không tối ưu được (phải `load_matrix_sync` từ bộ nhớ, không điều khiển layout).
- **`mma.sync`** (PTX): fragment có **bố trí công khai**. m16n8k8 f16: A 16x8 = 2 thanh ghi/luồng (mỗi thanh ghi 2 half), B 8x8 = 1 thanh ghi, C fp32 16x8 = 4 float. Luồng `l`: groupID = l/4, tid_in_group = l%4. A: a0 = A[g][2t..2t+1], a1 = A[g+8][2t..2t+1]. B (col): b0 = B[2t..2t+1][g]. C: c0,c1 = C[g][2t..2t+1], c2,c3 = C[g+8][2t..2t+1]. (Xem `gemm_mma` trong `csrc/bench/tensor_core.cu`, phần ghi C.)
- **`ldmatrix`**: một lệnh warp nạp 1/2/4 ma trận 8x8 b16 từ shared, **luồng 8j..8j+7 cấp địa chỉ 8 hàng của ma trận j**, và dữ liệu đến đúng bố trí fragment ở trên. Không có nó, mỗi luồng phải tự `lds` 32-bit lẻ tẻ với địa chỉ rời rạc.

## 3. Thực nghiệm trên TU117: mma chạy được, nhưng không có Tensor Core

### Biên dịch
`nvcc -gencode arch=compute_75,code=sm_75` chấp nhận cả WMMA lẫn `mma.sync.m16n8k8` + `ldmatrix`. SASS (`cuobjdump -sass build/bench/tensor_core`): **HMMA.1688.F16 ×20, HMMA.1688.F32 ×72, LDSM.16.M88.2 ×8, LDSM.16.M88.4 ×4** — tức đúng là lệnh Tensor Core, không phải trình biên dịch giả lập. ISA giống hệt T4; chỉ phần cứng khác.

### Chạy: đúng số
GEMM 1024³ (A, B fp16 ngẫu nhiên, so với tham chiếu fp32 trên CPU): WMMA và mma.sync+ldmatrix đều **0/1 048 576 phần tử sai**, max|err| 4,2e-5. Ô nhớ đầu ra được đặt NaN trước mỗi lần chạy để lộ ô không ghi.

### Chạy: chậm 9–10× so với HFMA2

| Phép thử | GFLOP/s |
|---|---|
| Chuỗi `mma.sync` m16n8k8, tích luỹ f16 (không chạm bộ nhớ) | **686** |
| Như trên, tích luỹ f32 | **581** |
| HFMA2 cùng cách đo (khối 2: 6 390) | **6 104** |
| GEMM WMMA 16x16x16 thẳng từ global | 570 |
| GEMM mma.sync + ldmatrix, tile 64x64, BK 32 | 554 |
| GEMM FFMA cùng tile (đối chứng thô, chưa tối ưu) | 1 052 |
| (tham khảo) GEMM v5 HFMA2 tự viết, khối 8 | ~5 900–6 500 |

ncu (`sudo ncu --kernel-name regex:mma_tput_f16acc --metrics sm__pipe_tensor_cycles_active...`): mỗi SMSP mất **≈ 296 chu kỳ / lệnh HMMA.1688** (262k lệnh / SMSP trong 77,6 M chu kỳ); pipe "tensor" chỉ báo bận 43%. Đổi ra: 2 048 FLOP / 296 chu kỳ ≈ 7 FLOP/chu kỳ/SMSP, so với HFMA2 = 32 luồng × 4 FLOP / 2 chu kỳ ≈ 64. Tức HMMA trên TU117 được thực thi bởi một đường chậm (NVIDIA không công bố; giải thích hợp lý nhất là các bộ FP16 thường chạy lần lượt phần việc của lệnh). Trên T4 cùng ISA, HMMA.1688 là ~8 chu kỳ/SMSP (65 TFLOP/s).

### Kết luận đo được
1. Không phải "không biên dịch" hay "lỗi khi chạy" — **chạy đúng nhưng chậm ~10×** so với HFMA2.
2. Đó là lý do cuBLAS fp16 M ≥ 2 chậm 33× (BASELINE mục 1, khối 6): cuBLAS chọn kernel HMMA vì sm_75 "có" Tensor Core.
3. Quyết định của dự án (GEMV/GEMM tự viết bằng HFMA2, ADR-0002/0004) được xác nhận bằng số đo trực tiếp.

## 4. Swizzle shared memory
`ldmatrix` đọc 8 hàng × 16 byte. Nếu tile shared [64][32] half (64 byte/hàng), hàng r và r+2 cùng 4 bank → xung đột 4 chiều. Hai cách:
- **Đệm** (`PAD = 8` half → hàng 80 byte): 8 hàng rơi vào 8 nhóm 16-byte khác nhau. Đơn giản, tốn 25% shared. Dùng trong `gemm_mma`.
- **Swizzle XOR**: địa chỉ cột 16-byte `c' = c ^ (r % 8)` — không tốn byte, là cách CUTLASS/FlashAttention làm (`Swizzle<3,3,3>`); cũng cần để TMA/wgmma ở Hopper đọc đúng.

## 5. FlashAttention-2 so với v1 (đọc mã)
- v1: vòng ngoài trên khối K/V, vòng trong trên Q → mỗi bước phải đọc/ghi O và (m, l) ra HBM. v2: **vòng ngoài trên Q**, mỗi block giữ O trong thanh ghi đến hết → không ghi O trung gian.
- v2 **trì hoãn chia cho l** đến cuối (bớt phép không phải matmul — trên A100 FLOP không-matmul đắt gấp 16× FLOP Tensor Core).
- v2 chia việc **trong block theo Q** giữa các warp (v1 chia theo K → phải trao đổi qua shared để cộng), song song thêm theo chiều độ dài chuỗi.
- Kernel attention prefill của mình (khối 10) đã theo kiểu v2 (vòng ngoài Q, chia cuối), nhưng tính bằng FFMA: 31% trần FFMA vì chặn bởi shared.

## 6. Hopper: TMA, wgmma, warp specialization (FlashAttention-3)
- **TMA**: một luồng phát lệnh chép cả tile 2D/5D global → shared (có swizzle), phần cứng tính địa chỉ; báo xong qua mbarrier. Giải phóng thanh ghi và luồng khỏi việc tính địa chỉ.
- **wgmma**: 4 warp cùng phát một MMA bất đồng bộ, B (và A) đọc thẳng từ shared → không cần ldmatrix; chờ bằng `wgmma.wait_group`.
- **Warp specialization**: warpgroup "producer" chỉ phát TMA, warpgroup "consumer" chỉ tính; ping-pong giữa hai consumer để softmax của một nhóm chồng lên GEMM của nhóm kia (FA3). FA3 đạt ~75% đỉnh H100 fp16 so với ~35% của FA2 trên H100.

## 7. Tensor Core đổi roofline thế nào (nghiệm thu khối)

Điểm gãy (ridge) = đỉnh FLOP / băng thông DRAM:

| Máy | Đỉnh fp16 dùng được | DRAM | Điểm gãy |
|---|---|---|---|
| GTX 1650 (đo) | 6,4 TFLOP/s HFMA2 | 188,5 GB/s | **34 FLOP/byte** |
| T4 (spec) | 65 (TC) | 320 | 203 |
| A100 (spec) | 312 (TC) | 2 039 | 153 |
| H100 SXM (spec) | 990 (TC) | 3 350 | 296 |

Hệ quả cho inference:
- **Decode** (GEMV, cường độ ~1 FLOP/byte fp16, ~4 với INT4): luôn nằm xa bên trái điểm gãy ở **mọi** máy → Tensor Core không giúp decode B nhỏ; thắng bằng byte (lượng tử) và MBU. Kết quả khối 6/13 mang sang máy mới gần như nguyên vẹn.
- **Batch decode** B = 64: cường độ ~64 → trên laptop đã compute-bound (vượt 34), trên A100 vẫn memory-bound (dưới 153). Tức trên máy có Tensor Core, **batch lớn gần như miễn phí** đến B ~ 150; trên laptop thì không — đây là lý do CB của mình bão hoà ở ~4,5× chứ không phải 30×.
- **Prefill** (GEMM M = 512, cường độ ~400): compute-bound mọi máy; Tensor Core rút 10× (T4) đến 150× (H100) thời gian. Attention prefill tương tự.
- Mặt trái: khi tính rẻ đi 10×, phần **không** phải matmul (softmax, RMSNorm, sampling, Python) chiếm tỷ trọng lớn hơn — lý do FA2 bớt phép chia và FA3 chồng softmax lên GEMM.

## 8. Còn NOT DONE (cần GPU thật có Tensor Core)
- Chạy lại toàn bộ test + microbenchmark trên máy thuê (tuần 41 buổi 1).
- So GEMM mma.sync với cuBLAS và roofline máy mới (tuần 41 buổi 3).
- `gemm_mma` ở đây là bản tham chiếu đúng số (không double buffer, không swizzle XOR, không `cp.async` vì sm_75 không có) — hiệu năng của nó trên T4 chưa đo.
