# Khối 24 (tuần 50–51): Luyện phỏng vấn

> Mục tiêu khối: viết 4 kernel (reduction, softmax, GEMV, GEMM tiled) **không nhìn tài liệu, ≤ 45 phút mỗi bài, đúng ngay lần chạy test đầu**; một bài system design; ghi và sửa điểm yếu; phỏng vấn thử. **Phần làm bài bấm giờ và phỏng vấn thử là của người làm — máy chưa làm và không thể làm thay.** Máy đã chuẩn bị: đề + khung chấm + đáp án đã kiểm (`drills/`), đề system design có đáp án tham khảo, danh sách điểm yếu.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `drills/01_reduction.cu` … `04_gemm.cu` | Đề: chỉ có chữ ký kernel + `launch` với `TODO` |
| `drills/harness.cuh`, `drills/main_0N.inc` | Khung chấm: sinh dữ liệu, tham chiếu CPU (double), dung sai, đo thời gian và băng thông |
| `drills/solutions/` | Đáp án (đừng mở trước khi làm) |
| `drills/Makefile` | `make -C drills 01` (đề) / `make -C drills SOL=1 01` (đáp án) |
| `tests/test_drills.py` | Kiểm khung chấm: đáp án **qua**, đề rỗng **trượt** |
| `drills/system-design.md` | “Phục vụ 70B cho 1 000 người dùng” + đáp án tham khảo + thang tự chấm |
| `drills/weakness-checklist.md` | Danh sách điểm yếu theo chủ đề + điểm yếu thật của dự án |

## 1. Khung chấm bắt lỗi gì (đã kiểm bằng đáp án, GTX 1650)

| Bài | Ca bẫy | Đáp án đạt |
|---|---|---|
| Reduction | n = 2²⁶ + 3 (đuôi không chia hết float4) | 183,6 GB/s (97% trần) |
| Softmax | cols = 1, 7, 151 936; giá trị ±20 (không trừ max → `exp` tràn) | [4096, 4096] 106,5 GB/s |
| GEMV | K = 13, 1 001 (nạp 16 byte lệch căn), N = 37 | 4864 × 896: 169,1 GB/s (90%) |
| GEMM | 1×1×1, 67×129×33 (biên tile), đầu ra khởi tạo NaN | 1024³: 1 112 GFLOP/s |

Đáp án cố ý **không** là bản nhanh nhất của dự án (GEMM v3 khối 8 đạt ~2 300 GFLOP/s): trong 45 phút, mục tiêu là đúng + cấu trúc đúng; tối ưu thêm là phần nói miệng.

## 2. Cách luyện (người làm)
1. Mỗi buổi 2 bài. Đóng mọi thứ. Bấm giờ.
2. Viết xong → chạy **một lần**: `make -C drills 01 && build/drills/01`. Ghi “đúng lần đầu?” vào bảng cuối `drills/README.md`.
3. Sai → sửa, ghi lỗi gốc (quên đuôi? quên `__syncthreads` trước khi dùng lại shared? chỉ số biên?) vào checklist.
4. Sau cùng so đáp án và giải thích to tiếng vì sao đáp án đạt % trần đó (dùng roofline: 188,5 GB/s, 3 156 GFLOP/s).

## 3. Bẫy hay gặp (rút từ chính lịch sử dự án)
1. **Dùng lại shared giữa hai lần rút gọn mà không `__syncthreads()` trước khi ghi** — đáp án softmax có đúng dòng này; bỏ đi, kết quả sai ngẫu nhiên ở hàng dài.
2. Quên phần đuôi khi nạp `float4`/`int4`.
3. Ép `int4` lên địa chỉ không chia hết 16 byte → lỗi “misaligned address” (khung GEMV có K = 13 để bắt).
4. GEMM: nạp tile không kiểm biên → đọc rác; ghi C không kiểm biên → ghi tràn.
5. `atomicAdd` từ mọi luồng (đúng nhưng 100× chậm) — đúng lần đầu nhưng trượt mục tiêu hiệu năng.

## 4. Bài tập
1. Làm cả 4 bài theo luật ở `drills/README.md`. Lệnh: `make -C drills 0N && build/drills/0N`.
2. Softmax một lượt (online) trong 45 phút; so với 3 lượt trên [4096, 4096]. Giải thích vì sao online **không** nhanh hơn trên máy này (khối 4).
3. GEMM: nâng đáp án lên 8×8/luồng + nạp `float4`, đạt ≥ 2 000 GFLOP/s (`make -C drills 04`).
4. System design: trả lời trên giấy 45 phút, tự chấm theo thang trong `drills/system-design.md`.
5. Phỏng vấn thử với người khác (tuần 51 buổi 4): dùng ngân hàng câu hỏi ở `docs/GIAI-THICH.md` mục 23.

## 5. Câu hỏi phỏng vấn
1. Viết reduction; vì sao cần một `atomicAdd` mỗi block chứ không mỗi luồng? *Gợi ý: tuần tự hoá trên một địa chỉ.*
2. Softmax ổn định số: chứng minh trừ max không đổi kết quả. *Gợi ý: nhân tử số và mẫu số với e^(−m).*
3. GEMV một warp một hàng vs một luồng một hàng: cái nào coalesce? *Gợi ý: luồng liền nhau phải đọc địa chỉ liền nhau.*
4. GEMM: tile BM × BN × BK và TM × TN quyết định cường độ số học tại shared thế nào? *Gợi ý: mỗi phần tử shared dùng TM (hoặc TN) lần.*
5. Bạn chỉ có 45 phút: tối ưu gì trước? *Gợi ý: đúng → coalescing → đủ song song → vector hoá → register tiling.*
6. System design: KV cache 70B mỗi token bao nhiêu? *Gợi ý: 2 × 80 × 8 × 128 × 2 = 327 KB.*
7. Điểm yếu lớn nhất của bạn qua các lần luyện? *Gợi ý: trả lời từ bảng của chính bạn trong drills/README.md.*
