# Triton so với CUDA (khối 12)

Lệnh: `uv run pytest tests/test_triton.py` (24 passed), `uv run python -m bench.bench_triton` → `results/triton.json`. Quyết định: [ADR-0006](../adr/0006-triton-hay-cuda.md).

## Bảng so sánh trung thực

| | Softmax | RMSNorm | Paged decode attention |
|---|---|---|---|
| Dòng code CUDA / Triton | 87 / 23 | 66 / 24 | 217 / 67 |
| Lần sửa để đúng (Triton) | 0 | 0 | 0 (test qua lần đầu) |
| Tốc độ shape lớn | ngang (91% vs 88%) | ngang (89% vs 90%) | Triton 3,7× chậm hơn (15% vs 56%) |
| Shape decode / hàng rất dài | Triton 7× chậm (hàng 151 936: 938 spill) | Triton 5× chậm (1 hàng: launch) | Triton 4× chậm (B=1) |
| Độ dễ đọc | Triton: đọc như NumPy theo khối | Triton | Triton: online softmax 15 dòng; CUDA: chia lane/token, shuffle, shared — dài nhưng mọi quyết định hiện rõ |
| Kiểm soát | CUDA: chọn VEC, số luồng | | CUDA: nạp V sớm, đọc p float4, GQA dùng chung K/V trong thanh ghi — không diễn đạt được trong Triton |

Thời gian viết: mỗi bản Triton < 30 phút khi đã có bản CUDA và test sẵn (không công bằng cho CUDA, vốn tốn nhiều vòng đo/ncu ở khối 4 và 10). Người làm nên tự bấm giờ khi viết lại (bài tập guide khối 12).

## PTX Triton sinh ra
| Kernel | Dòng PTX | `ld.global.v4` | Thanh ghi | Spill |
|---|---|---|---|---|
| softmax (BLOCK 1 024) | 514 | 1 | 24 | 0 |
| RMSNorm | 444 | 2 | 27 | 0 |
| decode attention | 1 681 | 6 | 127 | 0 |
| softmax (BLOCK 262 144, hàng logits) | | | 64 | **938** |
Triton tự vector hoá nạp 16 byte (như `Pack<half, 8>` của ta) và tự chọn rút gọn qua shuffle + shared.

## Autotune làm tay (decode, B = 32, ctx = 4 096, µs)
| BLOCK_N \ warp | 2 | 4 | 8 |
|---|---|---|---|
| 16 | 3 903 | 3 781 | 6 792 |
| 32 | **2 372** | 3 814 | 4 135 |
| 64 | 2 784 | 2 438 | 4 535 |
Cấu hình tốt nhất đổi theo shape (B = 32 ctx 1 024: BLOCK_N 32 × 2 warp; B = 8: 64 × 4) — đúng lý do Triton có `@triton.autotune`; ta ghi cả lưới thay vì chỉ cái thắng.

## Giới hạn sm_75 gặp phải (ghi lại thay vì vật lộn)
- `tl.dot` cần mỗi chiều ≥ 16: G = 7 head Q phải đệm lên 16 (56% việc thừa); fp32 `input_precision="ieee"` chạy bằng FMA (không Tensor Core).
- Không có cách giữ “cả hàng trong thanh ghi” cho hàng 151 936 phần tử mà không spill — cần viết vòng lặp theo khối (online softmax) như bản CUDA.
