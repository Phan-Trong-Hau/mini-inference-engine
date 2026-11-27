# Tuần 39: Cổng Q3 (v0.3)

> Đo lại toàn bộ, ADR, tự phỏng vấn, tag. Số đo đầy đủ và lệnh: [notes/cong-q3.md](../notes/cong-q3.md).

## 1. Kết quả theo nghiệm thu từng khối

| Khối | Nghiệm thu | Kết quả |
|---|---|---|
| 13 | Khớp dequant tham chiếu; INT4 nhanh hơn fp16 ở batch 1 | Đạt: dequant khớp từng bit; 3,45× ở 3B gate_up |
| 14 | INT8 ppl ≤ +2%; 3B INT4 chạy được | Đạt: −0,2%; 1 564 MiB, 84 tok/s |
| 15 | Hết sync không cần; chi-square | Đạt (1 sync/bước); chồng stream: NOT DONE (lý do khối 15 mục 6) |
| 16 | TTFT −50% khi trùng ≥ 80%; p99 TPOT ổn định | Đạt: −86% p50; ITL p99 0,87 → 0,14 s |
| 17 | CPU/bước giảm, GPU bận hơn | Đạt nhưng nhỏ (GPU đã bận 98%) |
| 18 | ≥ 1,3× cho 1.5B; JSON 100% | Speculative **NOT DONE** (1,21×/1,29×); JSON đạt 30/30 |

## 2. Đường fp16 không hồi quy
Tuần tự 150,6 tok/s (Q2 154,4 — chênh trong biến thiên nhiệt/công suất, throttle 0x4), CB 4,57×, HTTP 4 req/s TTFT p99 0,108 s, 16/16 khớp HF. Lượng tử hoá không thay đường fp16; mọi tính năng mới (prefix cache, chunked) mặc định tắt (ADR-0008).

## 3. Bài học xuyên quý
1. **Đo sai trước khi tối ưu sai**: hai lần (khối 17, 18) “chi phí” thật ra là ghi CUDA Graph lọt vào vùng đo.
2. **Bỏ đồng bộ là đổi bất biến**: bộ đệm pinned an toàn chỉ vì có sync; bỏ sync (khối 18) → race. Triệu chứng là số xấu đi chứ không phải crash.
3. **Byte ít hơn ≠ nhanh hơn tương ứng**: INT4 giảm byte 3,8× nhưng nút thắt dời sang nạp x / lệnh (khối 13), và phần cố định của bước (khối 14).
4. **Thuật toán phục vụ thắng ở tải thật, không ở microbenchmark**: prefix cache, fair — lợi ích chỉ xuất hiện khi có tiền tố chung / quá tải.

## 4. Tự phỏng vấn — CHO NGƯỜI LÀM
Câu hỏi ở [notes/cong-q3.md](../notes/cong-q3.md) mục 3. Máy không thể làm thay phần này.

## 5. Câu hỏi phỏng vấn tổng hợp
1. Trình bày đường đi của một token trong engine, từ HTTP tới sampling GPU, kể cả khi có prefix cache.
2. GPU 4 GB: phục vụ 3B hay 0.5B? Đưa số (ppl, tok/s, VRAM).
3. Khi nào speculative decoding không đáng?
4. Bạn đo thế nào để biết hệ thống bị chặn ở CPU hay GPU?
5. Kể một lỗi tinh vi bạn gặp và cách test bắt nó (race pinned; id() cache; seed cố định).
