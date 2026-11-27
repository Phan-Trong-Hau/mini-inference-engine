# ADR-0006: Engine giữ kernel CUDA tự viết; Triton chỉ để so sánh

Ngày: 2026-11-27 (khối 12). Trạng thái: đã áp dụng (engine không import `kernels_triton/`).

## Bối cảnh
Khối 12 viết lại softmax, RMSNorm và paged decode attention bằng Triton 3.9 trên sm_75 (`kernels_triton/`), test cùng tham chiếu (`tests/test_triton.py`, 24 test) và đo cùng phương pháp (`results/triton.json`).

## Số đo (µs; % trần DRAM 188,5 GB/s)
| Kernel / shape | CUDA | Triton tốt nhất | Ghi chú |
|---|---|---|---|
| softmax [4096, 4096] | 404 (88%) | **391 (91%)** | ngang |
| RMSNorm [4096, 896] | 87,0 (90%) | 87,7 (89%) | ngang |
| RMSNorm [1, 896] (shape decode) | **4,5** | 24,4 | Triton: chi phí launch phía Python ~20 µs |
| softmax [64, 151 936] (logits) | **443** | 3 128 | cả hàng trong thanh ghi → 938 spill |
| decode attn B=32 ctx=4096 | **639 (56%)** | 2 372 (15%, BLOCK_N 32, 2 warp) | `tl.dot` fp32 không Tensor Core, G=7 đệm lên 16; gộp split bằng PyTorch |
| decode attn B=1 ctx=4096 | **31** | 123 | |
Dòng code (bỏ chú thích): softmax 87 vs 23, RMSNorm 66 vs 24, decode attention 217 vs 67.

## Quyết định
Engine dùng bản CUDA cho mọi kernel. Lý do: ở shape của engine (decode: hàng đơn, vài µs) Triton thua vì chi phí launch Python (và CUDA Graph che được phần này, nhưng kernel decode attention vẫn chậm 4–6×); kernel quan trọng nhất (decode attention) cần điều khiển cách chia lane/token và shared memory mà Triton không cho trên sm_75 (không có `tl.dot` nhanh khi không Tensor Core).

## Hệ quả
- Triton giữ làm bản đối chứng và bản nháp nhanh: viết ít hơn 3–4× dòng, đúng ngay lần đầu, ngang CUDA với kernel băng thông đơn giản ở shape lớn.
- Xem lại khi có GPU có Tensor Core (khối 19, cloud) — `tl.dot` fp16 khi đó dùng mma.
