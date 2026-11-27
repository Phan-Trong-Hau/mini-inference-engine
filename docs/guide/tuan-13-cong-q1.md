# Tuần 13: Cổng Q1 (v0.1) — cắm GEMV vào decode, đo lại, giải thích từng ms

> Câu hỏi của cổng: **từ roofline của máy, vì sao engine đạt tốc độ hiện tại và còn cách trần bao xa?** Bài này trả lời bằng số đo, không bằng ước đoán.

## 0. Đã làm gì

| File | Vai trò |
|---|---|
| `engine/model.py` (`_linear`, `use_custom_kernels`) | Mọi linear có M ≤ 64 đi qua GEMV tự viết (M > 8 chia nhóm 8) |
| `engine/engine.py` | `EngineConfig.use_custom_gemv` |
| `tests/test_engine_gpu.py` | Kernel tự viết khớp đường cuBLAS ≥ 90% token; batch = một mình trên GPU |
| `tools/profile_step.py` | Phân rã một bước theo nhóm kernel + host |
| `docs/adr/0002-…`, `0003-…` | Quyết định GEMV cho linear; preemption recompute |
| `docs/notes/giai-thich-tung-ms.md` | Bảng từng ms + câu hỏi tự phỏng vấn |
| `docs/BASELINE.md` (phần v0.1), `docs/PERF.md` | Đo lại toàn bộ |

---

## 1. Cắm GEMV vào decode

### Hình dung
Khối 5 có “thang máy liên tục” nhưng mỗi tầng dừng 218 ms vì cửa (cuBLAS fp16) kẹt. Khối 6 chế ra cửa mới. Tuần này lắp cửa vào thang.

### Cơ chế
`Qwen2._linear` (`engine/model.py`): fp16 + GPU + extension sẵn + M ≤ 64 → `ops.gemv(x, w, b)`; M > 8 → `torch.cat` các nhóm 8 hàng (mỗi nhóm đọc W một lần). M > 64 (prefill dài) → `F.linear`. Lý do ngưỡng và phương án: ADR-0002.

### Vì sao không làm đơn giản hơn
- Chỉ dùng GEMV cho M = 1: continuous batching vẫn chạy qua cuBLAS M ≥ 2 → vẫn 218 ms/bước.
- Dùng GEMV cho mọi M: prefill 296 token = 37 nhóm × 5,75 ms ≈ 213 ms — tốt hơn cuBLAS fp16 (920 ms) nhưng đó là việc của GEMM tự viết (khối 8–9); giữ ngưỡng 64 và ghi nhận nghẽn.

### Kiểm chứng
- `uv run pytest tests/test_engine_gpu.py` (2 passed) và toàn bộ test fp32 CPU vẫn xanh (khớp HF).
- `uv run python -m tools.gpu_agreement --custom-kernels` → 15/16 prompt khớp trọn 32 token với HF fp32; prompt “Định nghĩa thuật toán.” lệch từ token 12 (hai token gần bằng điểm, thứ tự cộng fp32 khác cuBLAS).

| `bench.throughput` (16 × 128 token) | Tuần tự | Continuous | Tăng tốc |
|---|---|---|---|
| Trước (cuBLAS) | 69,1 tok/s | 70,3 | 1,02× |
| **Sau (GEMV)** | **86,1** | **297,6** | **3,46×** — đạt N1 ≥ 3× |

---

## 2. Giải thích từng ms (chi tiết: `docs/notes/giai-thich-tung-ms.md`)

### Hình dung
Hoá đơn của một bước decode: trần là 5,27 ms “tiền hàng” (đọc trọng số), hoá đơn thật 14,6 ms. Phải chỉ ra từng dòng phí.

### Cơ chế đo
`torch.profiler` (CUPTI) cộng thời gian từng kernel theo nhóm; thời gian tường đo **không** có profiler (profiler tự nó làm chậm host ~6 ms — bẫy). Host = tường − tổng kernel.

### Kết quả (decode batch 1, ngữ cảnh ~100)

```
 trần roofline        |█████ 5,27 ms (đọc 994 MB @ 188,5 GB/s)
 GEMV (169 lần)       |█████▋ 5,69 ms   ← 93% trần: phần này đã gần tối ưu
 attention + gom KV   |██ 1,97 ms        ← khối 10–11 (paged decode attention)
 elementwise          |▊ 0,82 ms         ← khối 11 (fusion RoPE + ghi KV)
 rmsnorm + sampling   |▏ 0,13 ms
 host (Python/launch) |█████▊ ~5,8 ms    ← khối 9 (CUDA Graphs)
 ─────────────────────────────────────────
 bước thật            14,6 ms  → MBU 36%
```

Ở batch 8, attention (9,96 ms) vượt GEMV (8,55 ms) thành nút thắt số một. Prefill batch 8 (296 token) mất 957 ms vì linear M > 64 vẫn đi cuBLAS fp16 — nguồn của ITL p99 1 s dưới tải.

### Vì sao không làm đơn giản hơn
Chỉ nhìn TPOT thì không biết nên tối ưu gì tiếp. Phân rã cho thấy: tối ưu GEMV thêm nữa gần như vô ích (đã 93%); 40% bước là host — cái mà không kernel nào sửa được.

---

## 3. Bảng đo lại toàn bộ

Xem `docs/BASELINE.md` (phần v0.1) và `docs/PERF.md`. Tóm tắt so với mốc khối 3:

| | Khối 3 | v0.1 |
|---|---|---|
| TPOT batch 1 | 19 ms | 11,4 ms |
| Continuous / tuần tự (offline) | — | 3,46× |
| Throughput 4 req/s | — (tuần tự 69,9) | 153,7 tok/s |
| TTFT p99, 1 req/s | 5,89 s | 0,60 s |

## 4. Trả lời câu hỏi cổng

Máy đọc được 188,5 GB/s; mỗi bước decode phải đọc 994 MB, nên không bước nào nhanh hơn 5,27 ms. Engine v0.1 mất 14,6 ms ở batch 1: 5,7 ms là đọc trọng số (93% trần — đã tối ưu), ~2,8 ms là attention/gom KV/elementwise chưa tối ưu, và ~5,8 ms là CPU điều phối 1 174 kernel. Batching chia 5,7 ms đọc trọng số cho nhiều chuỗi (batch 8: 2,98 ms/token), nên continuous batching đạt 3,46× khi bước batch không bị cuBLAS fp16 kéo chậm. Khoảng cách còn lại tới trần: host (CUDA Graphs), attention (kernel paged decode), và prefill dài (GEMM tự viết).

## 5. Bẫy đã gặp thật

1. **Nhóm kernel sai**: tên kernel attention của PyTorch là `fmha_cutlassF_*` — chứa “cutlass” nên lần đầu bị xếp vào nhóm “cuBLAS GEMM” (1,46 ms “cuBLAS” trong decode — vô lý vì decode toàn GEMV). Sửa thứ tự so khớp.
2. **Profiler làm chậm host**: bước decode đo trong profiler 20,8 ms, ngoài profiler 14,6 ms. Phải đo tường riêng.
3. `argparse` hiểu `--tag -gate` là cờ mới → lỗi; phải viết `--tag=-gate`.
4. Lệnh nền chạy >3 phút bị chuyển sang background: phải chờ bằng điều kiện file, không giả định đã xong.

## 6. Bài tập cho bạn

1. Bỏ ngưỡng 64 (cho mọi M qua GEMV) và đo prefill batch 8 bằng `tools.profile_step`. Nhanh hơn 920 ms bao nhiêu? Có lý do gì để không làm vậy?
2. Tự trả lời 8 câu trong `docs/notes/giai-thich-tung-ms.md` mục 5, bấm giờ, ghi âm.
3. Ước lượng: nếu CUDA Graphs xoá hết host overhead, TPOT batch 1 và MBU là bao nhiêu?
4. Chạy `bench.loadgen --mode continuous --rate 8 --n 64` và tìm điểm gãy của đường throughput–latency.

## 7. Câu hỏi phỏng vấn

1. **Giải thích từng ms của một bước decode trong engine của bạn.** — Dùng bảng mục 2.
2. **MBU là gì? Engine của bạn bao nhiêu, vì sao chưa cao hơn?** — 36%; host 40%, attention chưa tối ưu.
3. **Vì sao kernel tự viết thắng cuBLAS ở đây?** — Heuristic cuBLAS chọn HMMA trên GPU không Tensor Core; GEMV dày đúng hình dạng bài toán.
4. **Khi continuous batching tăng throughput, độ trễ token (TPOT) thay đổi thế nào?** — Tăng (12 → 93 ms ở 4 req/s) vì bước lớn hơn và prefill chen vào; cần chunked prefill để giới hạn ITL.
5. **Bạn sẽ tối ưu gì tiếp theo và vì sao theo thứ tự đó?** — Host (CUDA Graphs) và attention (paged decode) vì là hai phần lớn nhất sau GEMV; prefill GEMM cho ITL dưới tải.
