# Roofline của một chiếc laptop: vì sao token thứ 2 không thể nhanh hơn 5,27 ms

*Bài chủ đề 1/4 của Mini Inference Engine. Số đo trên GTX 1650 GDDR6 4 GB; tái tạo: `make -C csrc && uv run python -m bench.roofline`.*

## Câu hỏi
Bạn chạy Qwen2.5-0.5B (988 MB trọng số fp16) trên GPU laptop. GPU này làm được hơn 6 nghìn tỷ phép tính mỗi giây; sinh một token cần chừng 1 tỷ phép. Vậy một token phải mất 0,16 ms? Thực tế: **6,3 ms**, và đó đã là 83% mức tốt nhất có thể. Bài này giải thích vì sao, bằng số đo chứ không bằng thông số quảng cáo.

## Hai cái trần
Mô hình roofline (Williams et al., 2009) nói: một kernel bị chặn bởi một trong hai thứ — **sức tính** (FLOP/s) hoặc **sức chở** (byte/s từ bộ nhớ). Cái nào thấp hơn quyết định.

Dự án tự đo cả hai trên đúng chiếc máy này (`csrc/bench/bandwidth.cu`, `flops.cu`):

| Trần | Đo | Thông số |
|---|---|---|
| Băng thông DRAM (đọc 1 GiB, float4) | **188,5 GB/s** | 192 (98%) |
| FFMA fp32 | **3 156 GFLOP/s** | 14 SM × 64 × 2 × 1,785 GHz = 3 199 |
| HFMA2 fp16 | **6 390 GFLOP/s** | 2× fp32 |
| Tensor Core fp16 (`mma.sync`, khối 19) | **581–686 GFLOP/s** | — (TU117 không có Tensor Core) |

Dòng cuối là bất ngờ của dự án: GTX 1650 "hỗ trợ" lệnh Tensor Core (cùng ISA sm_75 với T4) nhưng chạy chúng **chậm hơn 10×** so với phép nhân fp16 thường. Không đo thì không biết.

## Điểm gãy
Cường độ số học I = FLOP / byte. Kernel có I thấp hơn **điểm gãy** = 6 390 / 188,5 ≈ **34 FLOP/byte** thì băng thông là trần; cao hơn thì sức tính là trần.

## Đặt decode lên roofline
Sinh một token cho một người (batch 1): mỗi trọng số fp16 (2 byte) được dùng cho đúng một phép nhân-cộng (2 FLOP). I ≈ **1 FLOP/byte** — thấp hơn điểm gãy 34 lần. GPU dùng chưa tới 3% sức tính; nó **ngồi chờ 988 MB chảy qua đường 188,5 GB/s**:

    thời gian tối thiểu = 988 MB / 188,5 GB/s ≈ 5,27 ms / token ≈ 190 tok/s

Không kernel nào, dù viết khéo đến đâu, vượt được con số này với fp16 batch 1. Engine đạt **6,3 ms (83%)** sau CUDA Graph và fusion (khối 9–11); 17% còn lại là kernel nhỏ bị chặn bởi độ trễ (k/v_proj 128 × 896 chỉ 229 KB) và khoảng trống giữa kernel.

## Ba cách duy nhất để nhanh hơn
Roofline không chỉ nói "không thể", nó chỉ đường:
1. **Đọc ít byte hơn** → lượng tử hoá. INT8: 3,78 ms (1,69×); INT4 AWQ: 2,91 ms (2,19×) — khối 14.
2. **Dùng mỗi byte cho nhiều người** → batching. B người dùng chung một lần đọc trọng số: I ≈ B. Trên máy này, continuous batching đạt **4,57×** thông lượng (687,8 vs 150,6 tok/s).
3. **Dùng mỗi byte cho nhiều token** → speculative decoding: kiểm k+1 token một lượt đọc (1,21×, khối 18).

## Vì sao batching bão hoà sớm trên laptop
Ở B = 32, I ≈ 32 — đã chạm điểm gãy 34. Thêm người nữa thì GPU bắt đầu bị chặn bởi sức tính, mỗi bước dài ra tuyến tính. Trên A100 (điểm gãy ~153 với Tensor Core), batch 128 vẫn còn "miễn phí". Đây là lý do con số 4,57× của dự án không phải 30× như trên máy chủ — và là ví dụ tốt nhất cho câu "con số chỉ có nghĩa kèm phần cứng của nó".

## Bài học
- Đo trần của chính máy mình trước khi tối ưu bất cứ gì; mọi "% trần" trong dự án tính trên số đo, không trên spec.
- Hỏi "kernel này đang chờ gì?" trước khi hỏi "làm sao nhanh hơn?". Decode chờ byte; prefill chờ phép tính.
- Đừng tin compute capability: sm_75 không có nghĩa là có Tensor Core.

*Đọc tiếp: [GEMV](02-gemv.md) · ghi chú gốc: [notes/roofline.md](../notes/roofline.md), [notes/tensor-core.md](../notes/tensor-core.md).*
