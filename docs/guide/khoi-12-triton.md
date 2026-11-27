# Khối 12 (tuần 24–25): Triton để so sánh

> Mục tiêu khối: viết lại ba kernel đã có bản CUDA (softmax, RMSNorm, paged decode attention) bằng Triton, đo cùng phương pháp, và quyết định trung thực bản nào chạy trong engine.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `kernels_triton/softmax.py`, `rmsnorm.py` | Một program một hàng, cả hàng là một khối |
| `kernels_triton/decode_attn.py` | Program (b, head KV, đoạn); `tl.dot` cho G head; split-K, gộp bằng PyTorch |
| `tests/test_triton.py` | 24 test: cùng tham chiếu, và so trực tiếp với bản CUDA |
| `bench/bench_triton.py` | GB/s, lưới BLOCK_N × num_warps, thông tin PTX |
| `docs/notes/triton.md`, ADR-0006 | Bảng so sánh, quyết định |

---

## 1. Mô hình lập trình: khối (Triton) vs luồng (CUDA)

### Hình dung
CUDA: bạn là quản đốc ra lệnh cho **từng công nhân** (luồng): ai lấy hộp nào, ai chuyền cho ai (shuffle), để đồ ở kệ nào (shared). Triton: bạn ra lệnh cho **cả tổ** bằng câu “cộng hai khối 1 024 số này lại”; trình biên dịch tự chia việc cho công nhân, tự chọn kệ.

### Cơ chế
- `tl.program_id(0)` ≈ `blockIdx.x`; không có `threadIdx`. `tl.arange(0, BLOCK)` là một **vector** giá trị; `tl.load(ptr + cols, mask=...)` nạp cả vector (Triton tự sinh `ld.global.v4` khi căn được — thấy trong PTX).
- `tl.max(x, axis=0)`, `tl.sum` — Triton tự sinh rút gọn shuffle + shared như `block_reduce` khối 4.
- `BLOCK` phải là hằng biên dịch (`tl.constexpr`) và lũy thừa 2 → mỗi độ dài hàng khác nhau một bản biên dịch.

### Kiểm chứng
softmax [4 096, 4 096]: Triton 391 µs (91%) vs CUDA 404 µs (88%); RMSNorm [4 096, 896]: 87,7 vs 87,0 µs. Ở kernel băng thông đơn giản, Triton ngang tay viết với **¼ số dòng**.

---

## 2. Nơi Triton thua, và vì sao

1. **Shape decode (1 hàng 896)**: CUDA 4,5 µs, Triton 24,4 µs. Kernel chạy < 3 µs; phần còn lại là chi phí **launch phía Python** của Triton (kiểm tham số, tra cache bản biên dịch). CUDA Graph che được phần này, nhưng engine chủ yếu có những kernel nhỏ như vậy.
2. **Hàng rất dài** (logits 151 936): `BLOCK = 262 144` phần tử giữ trong thanh ghi → **938 spill**, 3 128 µs vs 443. Lời giải là vòng lặp theo khối + online softmax (khối 4) — Triton viết được nhưng phải tự viết, không “miễn phí”.
3. **Decode attention**: tốt nhất 2 372 µs (15%) vs CUDA 639 µs (56%) ở B = 32 ctx 4 096. `tl.dot` yêu cầu mỗi chiều ≥ 16 → 7 head Q đệm lên 16; trên sm_75 không Tensor Core, `tl.dot` fp32 chạy bằng FMA. Bản CUDA làm những việc Triton không cho chỉ định: lane giữ token, nạp V sớm 32 lệnh, đọc p float4.

## 3. Autotune
Lưới BLOCK_N ∈ {16, 32, 64} × num_warps ∈ {2, 4, 8} (`docs/notes/triton.md`): cấu hình tốt nhất đổi theo shape; tệ nhất chậm hơn tốt nhất 2,9×. Ghi cả lưới — một con số “sau autotune” giấu đi độ nhạy này.

## 4. Quyết định (ADR-0006)
Engine giữ CUDA cho mọi kernel. Triton là bản đối chứng và bản nháp nhanh.

## 5. Bẫy đã gặp thật
1. `tl.dot` với chiều < 16 không biên dịch → đệm G lên 16.
2. Đo kernel Triton cực nhỏ bằng cudaEvent vẫn thấy launch Python vì CPU không kịp xếp việc: con số 24 µs là thật với người gọi từ Python.
3. Cảnh báo `TRITON_DEFAULT_FP_FUSION` (Triton 3.9): mặc định sẽ đổi ở 3.10 — kết quả softmax có thể lệch vài ULP khi nâng cấp.

## 6. Bài tập cho bạn
1. **Bấm giờ viết lại RMSNorm bằng Triton và bằng CUDA** không nhìn; ghi thời gian vào `docs/notes/triton.md` (cột “thời gian viết” hiện chưa công bằng).
2. Viết softmax Triton cho hàng dài bằng vòng lặp khối + online softmax; đo lại [64, 151 936].
3. Thêm `@triton.autotune` cho decode attention; so với lưới tay.
4. `kernel.asm["ptx"]`: tìm `shfl.sync` trong PTX của softmax Triton — Triton rút gọn thế nào?

## 7. Câu hỏi phỏng vấn
1. **Triton khác CUDA ở mức trừu tượng nào?** — Block-level vs thread-level; trình biên dịch lo coalescing, shared, shuffle.
2. **Khi nào chọn Triton, khi nào CUDA?** — Triton: kernel băng thông/fusion nhanh, GPU có Tensor Core; CUDA: điều khiển bố trí luồng, shape nhỏ nhạy launch, phần cứng cũ.
3. **Vì sao Triton spill với hàng 151 936?** — Khối là hằng, nằm trong thanh ghi; phải lặp theo khối.
4. **Autotune giải quyết gì, che giấu gì?** — Chọn cấu hình theo shape; che độ nhạy và chi phí biên dịch/lần chạy đầu.
5. **Kernel Triton nhanh hơn 3% trong microbenchmark có nên vào engine?** — Đo trong engine: launch, graph, shape thật.
