# Bài luyện phỏng vấn bấm giờ (khối 24, tuần 50–51)

> **Phần bấm giờ là của người làm.** Máy chỉ chuẩn bị đề, khung chấm và đáp án (đã kiểm: `uv run pytest tests/test_drills.py`). Ghi kết quả của bạn vào bảng cuối file.

## Luật chơi
1. Đóng mọi tài liệu, ghi chú, repo này (trừ file bài). Không mở `solutions/`.
2. Bấm giờ 45 phút cho mỗi bài. Chỉ sửa phần `TODO` (kernel + `launch`).
3. Chạy test **một lần** khi bạn tin là xong. Nghiệm thu của kế hoạch: **đúng ngay lần chạy đầu**, ≤ 45 phút.
4. Sau đó mới được so với đáp án và ghi điểm yếu.

| Bài | File | Lệnh chấm | Mục tiêu hiệu năng (sau khi đúng) | Đáp án đạt (GTX 1650) |
|---|---|---|---|---|
| 1. Reduction | `01_reduction.cu` | `make -C drills 01 && build/drills/01` | ≥ 150 GB/s (80% trần 188,5) | 183,6 GB/s |
| 2. Softmax theo hàng | `02_softmax.cu` | `make -C drills 02 && build/drills/02` | ≥ 100 GB/s ở [4096, 4096] | 106,5 GB/s (3 lượt) |
| 3. GEMV fp16 | `03_gemv.cu` | `make -C drills 03 && build/drills/03` | ≥ 150 GB/s ở 4864 × 896 | 169,1 GB/s |
| 4. GEMM tiled fp32 | `04_gemm.cu` | `make -C drills 04 && build/drills/04` | ≥ 1 000 GFLOP/s ở 1024³ | 1 112 GFLOP/s |

Đáp án: `make -C drills SOL=1 01 && build/drills/01_sol` (tương tự 02–04).

Khung chấm cố ý bắt các lỗi hay gặp: n lẻ (đuôi reduction), cols = 1 / 7 / 151 936 và giá trị ±20 (softmax không trừ max sẽ tràn), K không chia hết 8 (GEMV nạp 16 byte lệch căn), M/N/K không chia hết tile và đầu ra khởi tạo NaN (GEMM quên ô biên).

## Phỏng vấn system design
Đề và đáp án tham khảo: [system-design.md](system-design.md). Tự trả lời trên giấy 45 phút trước khi đọc đáp án.

## Danh sách điểm yếu
[weakness-checklist.md](weakness-checklist.md) — tự đánh dấu sau mỗi lần luyện.

## Kết quả của bạn (người làm điền)

| Ngày | Bài | Thời gian | Đúng lần đầu? | Hiệu năng | Lỗi đã mắc |
|---|---|---|---|---|---|
| | 1 | | | | |
| | 2 | | | | |
| | 3 | | | | |
| | 4 | | | | |
