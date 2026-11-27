# Paged attention trên 4 GB: bộ nhớ ảo cho KV cache, và kernel đọc thẳng block table

*Bài chủ đề 3/4. Mã: `engine/kv_cache.py`, `csrc/kernels/attn_decode.cu`; test `uv run pytest tests/test_scheduler.py tests/test_attention.py`.*

## Vấn đề: KV cache mới là thứ chiếm bộ nhớ
Mỗi token đã sinh để lại K và V ở mọi layer. Với Qwen2.5-0.5B: 2 × 24 layer × 2 head KV × 64 × 2 byte = **12 KB/token**. Một chuỗi 4 096 token = 50 MB. Nếu cấp sẵn chỗ cho độ dài tối đa của mỗi chuỗi (cách làm "liền mạch"), 3 GB VRAM còn lại chỉ chứa ~60 chuỗi — dù phần lớn chuỗi chỉ dài vài trăm token. (Với model 70B, KV mỗi token là 327 KB; KV của 1 000 người lớn hơn trọng số 4 lần — xem drills/system-design.md.)

## Ý tưởng: trang và bảng trang
Giống bộ nhớ ảo của hệ điều hành (Kwon et al., PagedAttention, 2023):
- Một **pool** chung mỗi layer `[num_blocks × 16, kv_heads, head_dim]`.
- Mỗi chuỗi có **block table**: danh sách số hiệu block. Token vị trí p nằm ở slot `table[p // 16] × 16 + p % 16`.
- Cấp block khi chuỗi dài thêm 16 token; trả về khi chuỗi xong. Lãng phí < 1 block/chuỗi (≤ 10% với chuỗi ~130 token).
- Hết block → **preempt** chuỗi đến sau cùng (LIFO) và tính lại sau (ADR-0003: recompute rẻ hơn chép qua PCIe x8 của laptop).

## Kernel phải đọc theo bảng
Bản Q1 gom K/V từ các block rời thành tensor liền rồi gọi SDPA: mỗi bước chép lại **toàn bộ** KV của batch. Bản cuối (`attn_decode.cu`):
1. Mỗi block CUDA xử lý một (chuỗi, head KV, đoạn ngữ cảnh). Đọc slot qua block table — một lần tra bảng mỗi 16 token, phần còn lại là đọc liền mạch 16 × 64 × 2 = 2 KB.
2. **GQA**: 7 head Q dùng chung 1 head KV → đọc K/V **một lần** cho cả 7 head (giảm byte 7×).
3. **Split-K**: chuỗi dài, batch nhỏ → quá ít block CUDA cho 14 SM. Chia ngữ cảnh thành S đoạn, mỗi đoạn ra (max, tổng, đầu ra chưa chuẩn hoá), một kernel nhỏ gộp lại bằng công thức softmax online. Tự tắt ở ctx ≤ 256.

Kết quả B = 32, ctx = 4 096: **637 µs = 56,0% trần DRAM**, nhanh hơn bản gom 85×. Mục tiêu 60% chưa đạt: ncu cho thấy phần gộp split-K và tra bảng ở chuỗi ngắn chiếm phần còn lại.

## Đúng trước, nhanh sau
Test then chốt: **paged = liền mạch** với block size 1, 3, 16, 64 (block size 1 và 3 bắt mọi lỗi chia/lấy dư), pool **xáo trộn** thứ tự block, batch trộn độ dài, double free bị bắt từng block, 1 000 lần client ngắt giữa chừng → 0 block rò.

## Trong hệ thống
Attention tự viết vào engine (khối 11): TPOT tuần tự 9,24 → 6,31 ms, MBU B = 1 **83%**, 16/16 prompt khớp HF.

## Bài học
- KV, không phải trọng số, quyết định số người phục vụ được.
- Trừu tượng hoá bộ nhớ (block table) chỉ có giá trị nếu kernel **đọc thẳng** qua nó; nếu phải gom lại, bạn trả giá của cả hai.
- Block size là đánh đổi: nhỏ → ít lãng phí, nhiều lần tra bảng; 16 là điểm cân bằng phổ biến (vLLM cũng dùng 16).

*Đọc tiếp: [INT4](04-int4.md) · ghi chú gốc: [notes/attention.md](../notes/attention.md), [ADR-0003](../adr/0003-preemption-recompute.md).*
