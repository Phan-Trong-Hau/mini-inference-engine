# ADR-0008: Thuật toán phục vụ Q3 — sampling GPU, prefix cache, chunked prefill, chính sách, speculative, structured output

Ngày: 2026-11-27 (cổng tuần 39). Trạng thái: đã áp dụng như mô tả dưới.

## Quyết định và lý do (số đo trong PERF.md, results/)
1. **Sampling trên GPU bật mặc định** (`use_gpu_sampling`): 1 sync/bước decode; B = 16 có lấy mẫu −19%. Seed mặc định từ `secrets` (rà soát bảo mật: seed cố định giữa các lần khởi động làm đầu ra đoán được). Cùng seed cho kết quả khác bản Python — chủ đích, ghi trong guide khối 15.
2. **Prefix cache: có, mặc định TẮT** (`enable_prefix_cache`). Không đổi đầu ra (test), TTFT −86% khi trùng tiền tố. Tắt mặc định vì: (a) block nằm lại trong cây — công cụ/test “pool trống sau khi xong” và chỉ số kv_used của server phải hiểu “block giữ bởi cache” trước; (b) với tải không có tiền tố chung, lợi ích 0 mà thêm chi phí chèn cây. Bật khi triển khai có system prompt chung.
3. **Chunked prefill: có, mặc định TẮT**: ITL p99 0,87 → 0,14 s nhưng TTFT prompt dài 0,9 → 2,8 s (chunk 256). Chọn theo SLO của nơi triển khai; không có giá trị đúng cho mọi tải.
4. **Chính sách mặc định fcfs**; `fair` khuyến nghị khi nhiều client (light đạt SLO 25% → 100% khi quá tải, không cần khai báo ưu tiên).
5. **Speculative decoding: thư viện riêng (`engine/speculative.py`), batch 1, KHÔNG vào LLMEngine**: 1,21× (decode 1,29×) với cặp 1.5B INT8 / 0.5B INT4 — chưa đạt 1,3×; với batch > 1 lợi ích giảm (decode thôi memory-bound). Ghép vào scheduler chỉ khi có nháp rẻ hơn (c ≪ 0,27).
6. **Structured output trong engine** (`SamplingParams.json_schema`): tập con JSON Schema, giới hạn kích thước/độ sâu/trạng thái, mask LRU 256, `max_tokens ≥ độ dài tối đa` để bảo đảm 100% hợp lệ.
7. **Kernel lượng tử** (ADR-0007) thêm `q8_gemv_rows` (INT8 R = 4) làm mặc định cho INT8.
8. **Host C++ cho đầu vào graph bật mặc định** (−1% B = 1, CPU −60% B = 32); bộ đệm pinned là **vòng 4 + event** — điều kiện để bỏ đồng bộ giữa các lần phát (race đã gặp ở khối 18).

## Hệ quả
- Đường fp16 vẫn khớp HF 16/16 (cổng Q3); đường lượng tử đo bằng perplexity, không so token.
- Còn mở: N4 decode attention 56% < 60%; speculative < 1,3×; chồng bước kế (lập lịch bất đồng bộ) chưa làm vì GPU bận 98%.
