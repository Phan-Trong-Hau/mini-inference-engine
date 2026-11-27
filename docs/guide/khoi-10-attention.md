# Khối 10 (tuần 20–21): Attention — prefill kiểu FlashAttention và decode paged

> Mục tiêu khối: thay attention tham chiếu (gom K/V thành tensor đệm + mask n×n + SDPA) bằng hai kernel đọc **thẳng pool KV phân trang**: một cho prefill (nhiều query mỗi chuỗi, causal, không tạo ma trận n×n), một cho decode (một query mỗi chuỗi, split-K cho ngữ cảnh dài). Khối 9 cho thấy attention SDPA chiếm 2,7 ms/bước ở batch 1 và 74 ms/bước ở batch 32.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `csrc/kernels/attn_prefill.cu` | Online softmax theo tile 32 khoá, BQ = 32 (D = 64) / 16 (D = 128) query mỗi block, causal, GQA, paged |
| `csrc/kernels/attn_decode.cu` | Lưới (B, KVH, S), một block = một head KV × cả nhóm G head Q, split-K + kernel gộp |
| `engine/ops.py` | `ops.attn_prefill(q, kc, vc, cu_q, ctx_lens, block_tables, bs, max_n, scale)`, `ops.attn_decode(q, kc, vc, block_tables, ctx_lens, bs, max_ctx, scale, splits)` |
| `tests/test_attention.py` | 104 test: độ dài 1…4 096, lẻ, < 1 block; G = 7 (0.5B), G = 6 với D = 128 (1.5B), G = 1; block table xáo trộn; batch trộn prefill + decode; tràn fp16; bộ nhớ không n² |
| `bench/bench_attn.py`, `docs/notes/attention.md` | Số đo và từng bước tối ưu |

---

## 1. Online softmax theo khối (nền của cả hai kernel)

### Hình dung
Bạn chấm điểm 4 096 bài thi nhưng chỉ có chỗ để 32 bài trên bàn. Muốn ra “điểm chuẩn hoá” (softmax) mà không giữ cả 4 096 bài: giữ **điểm cao nhất đã thấy** m và **tổng đã quy đổi** l. Gặp lô mới có điểm cao hơn thì quy đổi lại tổng cũ bằng một hệ số — không cần xem lại bài cũ.

### Cơ chế
Với lô khoá mới có điểm s_j: `m' = max(m, max_j s_j)`; `l' = l·e^{m−m'} + Σ_j e^{s_j−m'}`; `acc' = acc·e^{m−m'} + Σ_j e^{s_j−m'}·v_j`. Cuối cùng `o = acc / l`. Gộp hai phần độc lập (hai warp, hai đoạn split-K) dùng cùng công thức: `M = max(m₁, m₂)`, `L = l₁e^{m₁−M} + l₂e^{m₂−M}`, `A = a₁e^{m₁−M} + a₂e^{m₂−M}`.
- Phần rỗng (không khoá hợp lệ) có m = −∞: hệ số e^{−∞−M} phải là 0, và e^{(−∞)−(−∞)} = NaN phải tránh (`corr = mn == −FLT_MAX ? 1 : …`, `attn_prefill.cu:133`, kernel gộp `attn_decode.cu:199`).
- Tràn fp16 (bẫy weeks/Q2.md): Q·K tính **fp32**; 1/√D nhân sẵn vào q khi nạp. Test `test_large_scores_no_fp16_overflow`: |q·k| = 57 600 ≈ trần fp16 65 504.

### Vì sao không làm đơn giản hơn
Softmax 3 lượt (khối 4) cần cả hàng điểm n phần tử: với n = 4 096 × 14 head là ma trận n×n — 57,8 MiB bộ nhớ thêm ở bản engine Q1 và đọc/ghi nó nhiều lần.

---

## 2. Prefill (`attn_prefill.cu`)

### Cơ chế
- Lưới (⌈max_n/BQ⌉, H, B); block không có query (tile ≥ n của chuỗi ngắn) thoát ngay ở đầu (`:50`) — cả block cùng thoát, không kẹt `__syncthreads`.
- Mỗi tile 32 khoá: cả block nạp K, V từ pool paged (tra block table, 16 byte/lệnh) vào shared fp32. `ks[KT][D+1]` (`:56`): lane l đọc `ks[l][d]` — không đệm thì 32 lane cùng d cách nhau D float = cùng bank.
- Điểm: lane l lo khoá l; với mỗi đoạn 32 chiều nạp `ks[l][đoạn]` vào thanh ghi **một lần** (`:117`) rồi dùng cho cả R = BQ/4 hàng query của warp (q đọc float4 broadcast) → 1 LDS.128 cho 4 FFMA.
- Causal: query i ở vị trí `qp = ctx − n + i`; khoá `kp ≤ qp` (`:133`). Vòng khoá dừng ở `kend` = vị trí query cuối của tile + 1 (`:77`): tile đầu của chuỗi dài không quét hết khoá.
- `o += p·V`: lane sở hữu D/32 chiều; duyệt 32 khoá, `p_t` lấy bằng shuffle từ lane t (`:151`).
- Batch trộn: chuỗi decode chỉ là chuỗi có n = 1 → kernel prefill chạy được cả batch trộn (khối 11 dùng điều này).

### Kiểm chứng (`docs/notes/attention.md` mục 1)
n = 4 096: **30,6 ms** so với SDPA causal 53,9 ms và bản engine Q1 105,5 ms; bộ nhớ thêm 7,8 MiB (chỉ đầu ra) so với 57,8 MiB. 983 GFLOP/s = **31% trần FFMA**: chặn bởi shared memory (2 LDS-ish mỗi 4 FMA, mỗi lần đổi tile hai `__syncthreads`). Không có Tensor Core thì đây là vùng của GEMM v2 khối 8; tối ưu tiếp: register tiling 2 khoá × R hàng mỗi lane.

---

## 3. Decode paged + split-K (`attn_decode.cu`)

### Hình dung
32 chuỗi, mỗi chuỗi một câu hỏi, mỗi câu hỏi phải đọc lại “sổ tay” 4 096 trang của chính nó. Không có gì để tái dùng giữa các chuỗi: đây là bài toán **đọc** (memory-bound). Hai việc: (1) đọc sổ tay nhanh nhất có thể, (2) có đủ người đọc — một chuỗi dài chỉ có 2 head KV = 2 người → chia sổ tay thành S đoạn cho S người (split-K / flash-decoding) rồi gộp.

### Cơ chế
- GQA (`:45`): một block cho **một head KV** và cả G = 7 head Q dùng chung nó → K/V nạp một lần, tính 7 tích. Q·scale của 7 head nằm ở shared (`qs[G][D]`).
- Điểm: lane l giữ token t0 + l, nạp trọn hàng K (8 × 16 byte), 7 tích vô hướng.
- **Nạp V sớm** (`:91`): trước khi tính điểm, mỗi lane phát 32 lệnh nạp V (một hàng cho mỗi token của tile; chỉ số hàng lấy bằng shuffle từ lane đã tra block table) — 32 lệnh độc lập bay cùng lúc, độ trễ DRAM bị che bởi phần tính điểm.
- **p đọc 4 token/lệnh** (`:140`): `float4` từ `ps[warp][g][i0..i0+3]`.
- Gộp 4 warp qua shared; S > 1 → ghi (m, l, acc) vào workspace, `combine_kernel` gộp.
- Chọn S (`choose_splits`, `:219`): lưới ≈ 224 block (14 SM × 4 block/SM × 4 đợt), mỗi đoạn ≥ 256 token; ctx ≤ 256 → S = 1. Chọn từ `max_ctx` của host (không đọc GPU → không đồng bộ, lưới cố định cho CUDA Graph).

### Kiểm chứng: đường đi từ 41,6% tới 56,0% (B = 32, ctx = 4 096)
| Bước | µs | % trần | Bằng chứng (ncu) |
|---|---|---|---|
| Bản đầu | 857 | 41,6 | DRAM 42%, SM 42%: không bão hoà cái nào → độ trễ/lưới |
| Nạp V sớm | 814 | 43,8 | |
| Lưới 4 đợt (64 → 192 block) | 731 | 48,8 | 64 block cho 56 chỗ = đợt 2 gần trống |
| p đọc float4 | **637** | **56,0** | stall `short_scoreboard` (chờ shared) đứng đầu trước đó |
| **Âm:** ép 5 block/SM | 734 | 48,6 | spill 48 byte |

So với bản engine Q1 (gom + mask + SDPA): **85× nhanh hơn** ở B = 32 ctx 4 096, 9,4× ở B = 1 ctx 256.

**Nghiệm thu N4 “≥ 60% băng thông đỉnh”: CHƯA ĐẠT (56,0%).** Phân tích: G = 7 làm cường độ số học của decode attention ≈ 7 FLOP/byte (gần nửa điểm gãy fp32 16,7) — trên GPU không Tensor Core, phần tính điểm không còn “miễn phí”: mỗi token mỗi lane 448 FFMA + 112 LDS.128 đọc q. Hướng tiếp theo trong `docs/notes/attention.md` mục 3.

---

## 4. Bẫy đã gặp thật
1. **Lưới vừa quá một đợt** (64 block / 56 chỗ): mọi chỉ số ncu ~42% — dấu hiệu của vấn đề lưới/độ trễ, không phải băng thông.
2. **Ép occupancy bằng `__launch_bounds__`** → spill, chậm hơn.
3. **e^{(−∞)−(−∞)} = NaN** khi một warp/đoạn không có khoá hợp lệ (ngữ cảnh ngắn hơn số đoạn) — test `splits=8` với ctx = 1.
4. Shape không nằm trong test ban đầu: G = 6 (1.5B) cần thêm nhánh trong `DISPATCH_G`.

## 5. Bài tập cho bạn
1. **Viết lại decode attention không split** (một block/head KV, online softmax) không nhìn code — `uv run pytest tests/test_attention.py -k "decode and splits1"`.
2. Viết bản “2 token mỗi lane” cho phần tính điểm; đo bằng `bench.bench_attn` — có vượt 60%?
3. Chứng minh công thức gộp hai phần online softmax bằng tay (mục 1).
4. Đổi `choose_splits` về target 56 và đo lại B = 32; vẽ số đợt block theo B.
5. `sudo ncu --set full` cho prefill n = 2 048: ống nào bận nhất? Ứng với dòng nào trong `attn_prefill.cu`?

## 6. Câu hỏi phỏng vấn
1. **FlashAttention tiết kiệm gì?** — Không ghi/đọc ma trận n×n ra DRAM; online softmax theo khối; bộ nhớ O(n).
2. **Online softmax hoạt động thế nào, gộp hai phần ra sao?** — m, l chạy; hệ số e^{m−m'}.
3. **Decode attention khác prefill thế nào về roofline?** — Decode: 1 query, memory-bound, không tái dùng giữa chuỗi; prefill: n query dùng chung K/V tile, compute-bound.
4. **Flash-decoding (split-K) khi nào cần, khi nào hại?** — Khi B·KVH nhỏ không lấp GPU; ngữ cảnh ngắn thì thêm kernel gộp và workspace.
5. **GQA ảnh hưởng kernel thế nào?** — Dùng chung K/V cho G head: giảm byte, tăng cường độ số học.
6. **Paged attention đọc K/V ra sao, vì sao không gom trước?** — Tra block table trong kernel; gom trước = thêm một lượt đọc/ghi toàn bộ KV mỗi layer.
7. **Làm sao tránh tràn fp16 trong Q·K?** — Tính fp32, scale trước, trừ max trước exp.
