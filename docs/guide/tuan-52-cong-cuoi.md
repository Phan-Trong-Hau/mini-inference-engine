# Tuần 52: Cổng cuối (v1.0)

> Đo lại toàn bộ sau soak 8 giờ, STATUS trung thực cho mọi tuần, README, tag `v1.0` (local). Số đo: [notes/cong-q4.md](../notes/cong-q4.md).

## 1. Đo lại: không hồi quy
| | Q3 | **v1.0** |
|---|---|---|
| Tuần tự | 150,6 tok/s | **156,7 tok/s** (TPOT 6,17 ms) |
| Continuous batching | 687,8 (4,57×) | **710,3 (4,53×)** |
| Bước decode B=1 | 6,54 ms | **6,27 ms, MBU 83,9%** |
| HTTP 4 req/s | TTFT p99 0,108 s | **0,102 s**, TPOT p99 13,4 ms |
| Khớp HF | 16/16 | **16/16** |
| Test | xanh | **916 passed** (`uv run pytest`), ruff sạch |

Lệnh: xem bảng trong notes/cong-q4.md (một script chạy nối tiếp, GPU một mình).

## 2. STATUS trung thực
Mọi tuần 1–52 có trạng thái Xong / Một phần / NOT DONE trong [STATUS.md](../STATUS.md). Q4 còn NOT DONE:
- **Cloud (ngân sách 0):** Tensor Core trên GPU thật (tuần 41), 2 GPU thật với NCCL (tuần 45).
- **Của người làm:** 4 bài kernel bấm giờ ≤ 45 phút (tuần 50), sửa điểm yếu và phỏng vấn thử (tuần 51), tự phỏng vấn cuối.
- Mục tiêu số còn mở từ trước: decode attention 56% < 60%; speculative 1,21× < 1,3×; CUDA Graph −18% < −30%.

## 3. Bài tập cho bạn
1. Chạy lại cổng: các lệnh ở notes/cong-q4.md mục 1; lệch > 5% → ghi nhiệt độ và lý do.
2. Làm drills/ theo luật, điền bảng kết quả.
3. Trình bày dự án 10 phút từ docs/case-study.md cho một người khác.

## 4. Câu hỏi phỏng vấn
1. Con số nào của dự án bạn tin nhất, và vì sao? *Gợi ý: 83,9% MBU — có trần đo được và lệnh tái tạo.*
2. Con số nào yếu nhất? *Gợi ý: so sánh với vLLM — một chip lệch chuẩn, chưa profile vách đá.*
3. Soak chứng minh được gì và không chứng minh được gì? *Gợi ý: phẳng ở 1 req/s; chưa ở tải bão hoà.*
4. Nếu có 1 giờ GPU A100, bạn đo gì trước? *Gợi ý: tensor_core, compare_engines, roofline — kiểm kết luận có đảo ngược không.*
