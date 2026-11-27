# Khối 11 (tuần 22–23): Attention tự viết vào engine, fusion

> Mục tiêu khối: bỏ attention tham chiếu (gom K/V + mask + SDPA) khỏi engine, dùng hai kernel khối 10 đọc thẳng pool paged; rồi gộp các phép nhỏ quanh GEMV (RoPE + ghi KV, residual + RMSNorm, SiLU × up, gộp ma trận qkv và gate|up) để số kernel mỗi bước giảm và TPOT giảm. Đo MBU toàn bước.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `engine/model.py` | `AttnMeta.build_paged` (`:46`): chỉ block table + độ dài + slot ghi; `_attention` gọi kernel tự viết (`:309`); `_merge_weights` (`:151`); `_forward_fused` (`:274`) |
| `csrc/kernels/fused.cu` | `rope_kv_write` (`:24`), `add_rmsnorm` (`:54`), `silu_mul` (`:87`) |
| `engine/graphs.py` | Graph dùng block table tĩnh (`ctx_paged`), không còn gom K/V theo bucket C |
| `engine/engine.py` | `use_custom_attn`, `use_fused` (mặc định bật) |
| `tests/test_fused.py` | 17 test so với chuỗi phép PyTorch được thay; `tools/count_kernels.py` đếm kernel một bước |
| `tools/gpu_agreement.py --engine` | Độ khớp với HF qua **toàn bộ** engine (paged attention, gộp, graph) |

---

## 1. Thay attention trong engine

### Cơ chế
- `AttnMeta.build_paged`: bản tham chiếu dựng `kv_slots` bằng vòng Python `for p in range(ctx)` cho mỗi chuỗi mỗi bước — O(tổng ngữ cảnh) phép Python; bản mới chỉ chép block table (O(số block)).
- `_attention` (`model.py:309`): `decode_only` → `ops.attn_decode` (split-K tự chọn theo `max_ctx`); còn lại (prefill hoặc **batch trộn**) → **một** lời gọi `ops.attn_prefill`, vì chuỗi decode chỉ là chuỗi có n = 1.
- Hai lời gọi hay một cho batch trộn (tuần 22 buổi 2)? Chọn **một**: hai lời gọi cần tách q/o theo chỉ số (2 gather + 1 scatter mỗi layer) để đổi lấy kernel decode nhanh hơn cho vài hàng decode; bước trộn xảy ra ít (chỉ khi có request mới) và bị chi phối bởi phần prefill. Chưa đo bản hai lời gọi — ghi lại như một giả định.
- CUDA Graph: tensor tĩnh giờ là `block_tables [B, C/16]` + `ctx_lens`; bucket C chỉ còn để cố định độ rộng block table và số đoạn split-K (bẫy weeks/Q2.md “quên cập nhật CUDA Graph sau khi đổi kernel”: test `tests/test_graphs.py` chạy lại với kernel mới, vẫn trùng eager từng token).

### Kiểm chứng
| Một bước decode (eager, torch.profiler) | Kernel | Thời gian GPU |
|---|---|---|
| B = 1, SDPA tham chiếu | 1 054 | 9,84 ms |
| B = 1, attention tự viết | 788 | 6,96 ms |
| B = 32, SDPA tham chiếu | 1 729 | 113,1 ms |
| B = 32, attention tự viết + gộp | 624 | 37,0 ms |
`uv run python -m tools.count_kernels [--no-attn] [--no-fused] [--batch 32]`

---

## 2. Fusion

### Hình dung
Mỗi kernel elementwise là một chuyến xe chở vài KB: thời gian là thời gian **khởi hành** (launch 3–5 µs + một vòng DRAM), không phải thời gian chở. Gộp 5 chuyến thành 1 chuyến tiết kiệm 4 lần khởi hành. Ở decode batch 1, activation chỉ 896 số — gần như toàn bộ chi phí các phép nhỏ là khởi hành.

### Cơ chế
1. **Gộp ma trận** (`_merge_weights`): `cat(W_q, W_k, W_v)` → `qkv [1 152, 896]` và `cat(W_gate, W_up)` → `[9 728, 896]`; tensor gốc được thay bằng **view** vào tensor gộp → không tốn thêm VRAM (bẫy thật: dùng `data_ptr()` để đếm byte trọng số thì đếm trùng view → “MBU 101%”; phải đếm theo storage). k/v 128×896 (28% trần ở khối 6, chặn bởi độ trễ) giờ là một phần của một GEMV 1 152 hàng.
2. **RoPE + ghi KV** (`fused.cu:24`): một block mỗi token; luồng xử lý một cặp (i, i + D/2) của một head: q → ghi tensor q xoay; k → xoay và ghi thẳng `k_cache[slot]`; v → chép thẳng `v_cache[slot]`. Thay ~12 kernel (cắt q/k/v, cat, 2 nhân, cộng, 3 đổi kiểu × 2, 2 index_put). cos/sin tính **một lần mỗi forward** ở PyTorch (không trong kernel: `--use_fast_math` biến `cosf` thành `__cosf`, sai với góc pos·inv_freq tới ~4 000 rad).
3. **Residual + RMSNorm** (`fused.cu:54`): `x += d` tại chỗ (cộng fp16 y hệt `x = x + y` của PyTorch — test so **bằng tuyệt đối**), rồi chuẩn hoá. Norm đầu vào của layer i+1 gộp với residual MLP của layer i.
4. **SiLU × up** (`fused.cu:87`) trên đầu ra gate|up gộp.
Mỗi layer còn 7 lời gọi: qkv · rope_kv · attention · o · add_norm · gate_up · silu_mul · down · add_norm (GEMV chia nhóm khi B > 8).

### Vì sao không làm đơn giản hơn
`torch.compile` có thể gộp các phép elementwise, nhưng (1) quy tắc dự án: lõi tự viết; (2) graph capture + paged attention tự viết + GEMV tự viết dễ bị “graph break”; (3) mục tiêu là hiểu gộp cái gì và đo từng cái.

### Kiểm chứng (decode, ctx 200, `bench.step_time`, ms/bước, có graph)
| B | Khối 10 (attention SDPA) | + attention tự viết, chưa gộp | + gộp | MBU (gộp) |
|---|---|---|---|---|
| 1 | 10,36 | 7,54 | **6,33** | **83,0%** |
| 8 | 31,38 | 12,19 | **10,93** | 49% |
| 16 | 61,07 | 23,33 | **21,51** | 25% |
| 32 | 120,37 | 45,59 | **42,92** | 13% |

Kernel mỗi bước B = 1: **788 → 237**. MBU B = 1: (988 MB trọng số + 1 MB KV) / 6,33 ms / 188,5 GB/s = 83% — trần 5,27 ms còn cách 1,06 ms. MBU ở B > 1 thấp theo định nghĩa (byte tối thiểu chia thời gian) vì GEMV nhóm 8 đọc W ⌈B/8⌉ lần — đó là chỗ của GEMM/tile M cho decode batch lớn.

---

## 3. Kết quả engine (2026-11-27; GPU 69 → 75 °C, cuối lượt xung 1 500 MHz do giới hạn công suất)

| Đo | Cổng Q1 | Khối 9 | **Khối 11** | Lệnh |
|---|---|---|---|---|
| Tuần tự (TPOT) | 86,1 tok/s (11,4 ms) | 105,8 (9,24) | **153,3 tok/s (6,31 ms)** | `uv run python -m bench.throughput --n 16 --max-tokens 128` |
| CB 16 chuỗi | 297,6 | 339,9 | **687,4 tok/s (4,48×)** | như trên |
| Open-loop 4 req/s | 153,7 tok/s; TTFT p99 1,94 s; TPOT p99 231 ms* | 172,5; 0,20 s; 88,8 ms | **261,5 tok/s; TTFT p99 0,117 s; TPOT p99 12,4 ms; ITL p99 50 ms** | `uv run python -m bench.loadgen --mode continuous --rate 4 --n 32 --seed 0 --tag=-b11` |
| Prefill M = 2 048 | 4 991 ms | 1 124 | **658 ms** | `bench.step_time` |
| Độ khớp HF fp32 (16 prompt × 32 token) | 15/16 | 16/16 (GEMM) | **16/16 qua engine** | `uv run python -m tools.gpu_agreement --custom-kernels --engine` |
\* khối 5. Ở 4 req/s hệ thống **không còn bão hoà**: thông lượng 261 tok/s = tải đưa vào.

**Nghiệm thu tuần 22 (“TPOT giảm, có số MBU”): đạt** — TPOT tuần tự 9,24 → 6,31 ms, MBU 83%. **Tuần 23 (“số kernel giảm, TPOT giảm”): đạt** — 788 → 237 kernel, 7,54 → 6,33 ms.
**Xem lại mục tiêu khối 9 (−30% bước decode B = 1):** bước B = 1 giờ 6,33 ms so với 12,67 ms trước khối 9 (−50%). Nhưng **phần riêng của CUDA Graph** với kernel mới chỉ còn 6,60 → 6,33 ms (−4%): khi một bước chỉ còn 237 kernel, chi phí launch không còn đáng kể. Ghi trung thực: mục tiêu “−30% nhờ graph” không đạt theo nghĩa hẹp; đạt theo nghĩa bước decode B = 1 nhờ graph + kernel.

## 4. Bẫy đã gặp thật
1. **MBU 101%**: đếm byte trọng số theo `data_ptr()` sau khi q/k/v thành view vào qkv.
2. cos/sin trong kernel với `--use_fast_math` (tránh từ đầu bằng cách đọc tài liệu `__cosf`: sai số lớn ngoài [−π, π]).
3. `x += d` tại chỗ đụng tensor `x` mà `trace` (công cụ khoanh lỗi từng layer) giữ — nhánh gộp tắt khi có `trace`.

## 5. Bài tập cho bạn
1. **Viết lại `add_rmsnorm` không nhìn** (dựa trên RMSNorm khối 4): `uv run pytest tests/test_fused.py -k add_rmsnorm`.
2. Đo bản batch trộn “hai lời gọi” (decode kernel cho hàng decode, prefill kernel cho phần còn lại) trong một bước có 16 chuỗi decode + 1 prompt 512 token.
3. Gộp thêm: `silu_mul` vào đầu vào của GEMV down (GEMV đọc gu và tự tính silu·u). Kernel giảm bao nhiêu, µs giảm bao nhiêu?
4. Dùng `tools.count_kernels --batch 32` liệt kê 12 kernel tốn nhất; cái nào là mục tiêu kế tiếp?

## 6. Câu hỏi phỏng vấn
1. **Vì sao fusion giúp decode nhiều hơn prefill?** — Decode: activation nhỏ, chi phí là launch + vòng DRAM; prefill: compute-bound ở GEMM.
2. **Gộp qkv có lợi gì ngoài bớt launch?** — Ma trận lớn hơn lấp GPU tốt hơn (k/v 128 hàng chặn bởi độ trễ).
3. **MBU 83% ở batch 1 — phần còn lại đi đâu?** — Kernel nhỏ (norm, rope, attention ngữ cảnh ngắn chặn bởi độ trễ), sampling + chép logits, khoảng trống giữa graph.
4. **Khi thêm kernel attention mới, CUDA Graph cần gì?** — Tensor tĩnh mới (block table, độ dài), lưới cố định (split chọn theo bucket), ghi lại graph.
5. **Batch trộn prefill + decode: một hay hai kernel?** — Đánh đổi gather/scatter vs kernel chuyên biệt; đo.
