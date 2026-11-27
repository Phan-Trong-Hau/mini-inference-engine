# Khối 23 (tuần 48–49): Viết — case study, GIAI-THICH, bài chủ đề

> Mục tiêu khối: biến 47 tuần làm thành văn bản người khác đọc được: một case study (bài toán, kiến trúc, số đo, kết quả âm), một tài liệu giải thích toàn bộ dự án cho người chưa quen lĩnh vực mà vẫn đủ kỹ thuật, và 3–4 bài theo chủ đề.

## 0. Đã viết gì

| File | Cho ai | Nội dung |
|---|---|---|
| [docs/case-study.md](../case-study.md) | nhà tuyển dụng, kỹ sư đọc 10 phút | bài toán → ràng buộc → kiến trúc → 6 quyết định có số → kết quả âm → so sánh với llama.cpp/Ollama/vLLM → điều sẽ làm khác |
| [docs/GIAI-THICH.md](../GIAI-THICH.md) | người chưa quen lĩnh vực, đọc 2–3 giờ | 23 mục, mỗi khái niệm “Hình dung → Cơ chế → Vì sao không làm đơn giản hơn → Kiểm chứng”; điểm yếu đã biết; 27 câu hỏi phỏng vấn có gợi ý |
| [docs/articles/01-roofline-cua-laptop.md](../articles/01-roofline-cua-laptop.md) | blog | vì sao 5,27 ms là trần; ba cách duy nhất để nhanh hơn |
| [docs/articles/02-gemv.md](../articles/02-gemv.md) | blog | 4 phiên bản GEMV, thắng cuBLAS 20–35× |
| [docs/articles/03-paged-attention.md](../articles/03-paged-attention.md) | blog | KV > trọng số; block table; split-K |
| [docs/articles/04-int4.md](../articles/04-int4.md) | blog | bẫy “giải nén tốn hơn byte tiết kiệm”, AWQ, 3B trong 4 GB |

## 1. Nguyên tắc đã theo
1. **Mỗi con số có nguồn**: lệnh tái tạo nằm trong PERF.md; bài viết chỉ trích, không đo mới.
2. **Kết quả âm có chỗ đứng ngang kết quả dương**: case study có hẳn mục “điều không thành”.
3. **Không đơn giản hoá đến mức sai**: GIAI-THICH dùng hình dung để mở đầu, nhưng cơ chế viết đúng như mã (tên file, tên hàm, công thức).
4. **Điểm yếu nói trước**: GIAI-THICH mục 22, drills/weakness-checklist.md.

## 2. Bẫy khi viết (đã gặp thật trong khối này)
- **Viết theo trí nhớ thay vì theo ghi chú**: bản nháp bài INT4 kể nguyên nhân 43% trần là “giải nén tốn lệnh”; guide khối 13 (số đo ncu thật) cho thấy nguyên nhân chính là **lượng x phải nạp trên mỗi byte trọng số tăng 4×** (`mio_throttle`, `lg_throttle`). Đã sửa bài theo ghi chú. Bài học: mỗi câu “vì sao” phải trỏ được tới một số đo.
- So sánh với hệ thống khác phải ghi **phiên bản, cấu hình, ai được chỉnh** (khối 20).

## 3. Bài tập cho bạn (người làm)
1. Đọc to case study trong 10 phút cho một người ngoài ngành; ghi lại 3 chỗ họ hỏi lại → sửa.
2. Viết bài chủ đề thứ 5 “Tensor Core trên GTX 1650” từ docs/notes/tensor-core.md (≤ 1 000 chữ).
3. Lấy 5 câu bất kỳ trong GIAI-THICH mục 23, trả lời trong 2 phút mỗi câu, ghi âm, nghe lại.
4. Kiểm mọi link: `grep -o '](\.\./[^)]*)' -r docs/articles docs/case-study.md docs/GIAI-THICH.md` rồi mở từng file.

## 4. Câu hỏi phỏng vấn
1. Kể dự án trong 2 phút. *Gợi ý: bài toán → ràng buộc 4 GB không Tensor Core → 3 con số (83% MBU, 4,57×, TTFT p99 0,1 s) → một kết quả âm.*
2. Quyết định kỹ thuật bạn tự hào nhất? *Gợi ý: GEMV tự viết thay cuBLAS, có số đo gốc rễ (khối 6, 19).*
3. Một lần bạn sai? *Gợi ý: double buffering, softmax online, race bộ đệm pinned (khối 18).*
4. Engine của bạn so với llama.cpp/vLLM? *Gợi ý: số ở PERF khối 20, và vì sao.*
5. Nếu làm lại? *Gợi ý: scheduler một biến `num_computed_tokens` (ADR-0009), lập lịch bất đồng bộ.*
