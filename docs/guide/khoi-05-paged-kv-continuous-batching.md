# Khối 5 (tuần 9–10): Paged KV, continuous batching, preemption, sửa lỗi #3

> Mục tiêu khối: phục vụ **nhiều người cùng lúc** mà không phí bộ nhớ KV và không để ai bị kẹt; cắm kernel RMSNorm của khối 4 vào engine và đo trong tải thật. Kết quả quan trọng nhất của khối là một **kết quả âm có giải thích**: trên GTX 1650, continuous batching qua cuBLAS fp16 chỉ được 1,02× tuần tự.

## 0. Đã xây / sửa gì

| File | Thay đổi |
|---|---|
| `engine/kv_cache.py` | `BlockAllocator.free` kiểm **từng block** (trả hai lần, ngoài pool, trùng trong danh sách) thay vì chỉ đếm |
| `engine/engine.py` | Lỗi #3: kẹp `max_model_len` theo dung lượng KV; chuỗi đứng một mình không đủ block → `length`; request không bao giờ vừa → từ chối/kết thúc; chống thrashing (bước có preempt không nhận chuỗi mới); thống kê lãng phí KV |
| `engine/model.py` | `use_custom_kernels()` → RMSNorm CUDA tự viết trong forward |
| `bench/throughput.py` | Viết lại: 5 lần lặp, trung vị [min,max], nhiệt/xung, cờ `--no-custom-kernels` |
| `tests/test_scheduler.py` | 16 test: allocator, paged = liền mạch với block 1/3/16/64, biên block của AttnMeta, hàng đệm, lãng phí KV, lỗi #3, thrashing |

---

## 1. Paged KV: block table và slot mapping

### Hình dung
Bãi đỗ xe chia thành ô 16 chỗ (block). Mỗi đoàn xe (chuỗi) không cần các ô liền nhau: có một tờ giấy (block table) ghi “16 xe đầu ở ô 7, 16 xe sau ở ô 2…”. Cách cũ (KV liền mạch) phải giữ trước một dãy dài cho tối đa xe có thể tới — phần lớn để trống.

### Cơ chế
- Pool mỗi layer: `K, V` shape `[num_blocks × 16, 2, 64]` (`engine/kv_cache.py`). Một **slot** = một vị trí token.
- Vị trí p của chuỗi nằm ở slot `table[p // B] · B + p % B` (`engine/model.py:32`, `AttnMeta.build`).
- `slot_mapping` [T]: chỗ **ghi** K/V của các token mới (cả batch phẳng). `kv_slots` [B, maxctx]: chỗ **đọc** cho attention. `mask` [B, 1, maxq, maxctx]: causal có offset — token mới thứ j của chuỗi có ngữ cảnh c và n token mới ở vị trí `c − n + j`, được nhìn key 0..c−n+j.
- Hàng đệm (chuỗi có ít token mới hơn `maxq`) được cho nhìn key 0 → softmax không toàn −inf → không NaN; đầu ra của hàng đệm bị bỏ bằng `q_valid`.
- Lãng phí: chỉ phần trống của **block cuối** mỗi chuỗi, trung bình (B − 1)/2 slot.

### Vì sao không làm đơn giản hơn
KV liền mạch theo `max_model_len` = 4096 token × 12 KiB = 48 MiB **mỗi chuỗi**, dù chuỗi chỉ dài 200 token. Với ~2,4 GB còn lại cho KV, liền mạch phục vụ ~50 chuỗi; paged phục vụ theo số token thật (~200 000 token).

### Kiểm chứng
- `test_paged_equals_contiguous[1|3|16|64]`: engine paged = `generate_kvcache` liền mạch, với block size 1, 3 (không chia hết gì), 16, 64 — bắt off-by-one ở biên block.
- `test_attnmeta_block_boundaries_and_padding`: chuỗi ngữ cảnh 18 với table [2, 9]: vị trí 15 → slot 47, vị trí 16 → slot 144.
- Lãng phí KV đo trong engine: ~130 token/chuỗi → **≤10%** (`test_kv_waste_under_10pct`); chuỗi ~70 token cho 10,8% (đo thật lần đầu, ghi ở mục 6). Benchmark GPU 16 chuỗi × (~40 prompt + 128) token: **6,8%** (`kv_waste` trong `results/throughput.json`, 11 028 block, 0 preempt).

---

## 2. Continuous batching (Orca) và preemption

### Hình dung
Thang máy “tĩnh” chờ đủ người mới chạy và chỉ mở cửa khi mọi người đã ra hết. Thang máy “liên tục” dừng ở mỗi tầng (mỗi bước decode): ai tới nơi thì ra, ai đang chờ thì vào ngay.

### Cơ chế (`engine/engine.py:184`, `_schedule`)
1. Bỏ request bị huỷ.
2. **Decode trước:** mỗi chuỗi đang chạy cần chỗ cho 1 token; thiếu block → **preempt chuỗi đến sau cùng** (LIFO, dòng 207): trả hết block, đưa về đầu hàng đợi, lần sau prefill lại prompt + phần đã sinh (recompute).
3. **Chống thrashing** (dòng 215): bước nào đã phải preempt thì không nhận chuỗi mới — nếu không, nạn nhân được nhận lại ngay trong cùng bước, chiếm lại block, rồi bước sau lại bị đẩy: mỗi bước prefill lại một lần.
4. **Prefill sau:** nhận request từ hàng đợi khi còn block, còn chỗ batch, còn ngân sách `max_batched_tokens`.
5. Một forward cho batch phẳng trộn prefill và decode.

### Vì sao không làm đơn giản hơn
- Preempt chuỗi đến **trước** (FIFO) thì chuỗi cũ — đã tốn nhiều tính toán nhất — bị đẩy ra; LIFO giữ công đã làm và chống đói.
- Swap KV sang RAM thay vì recompute: với 0.5B, prefill lại 200 token tốn ~20 ms, còn chép 2,4 MB qua PCIe hai chiều cỡ tương đương nhưng phức tạp hơn nhiều. Recompute đủ cho Q1.

### Kiểm chứng
`test_batched_equals_solo`, `test_staggered_arrivals`, `test_preemption_keeps_output` (12 block cho 4 chuỗi ~80 token → buộc preempt, output giữ nguyên), `test_preemption_no_thrashing` (số preempt ≤ 3 × số chuỗi, tổng bước < 400).

---

## 3. Lỗi bảo mật #3: scheduler kẹt vòng lặp vô hạn

### Hình dung
Một đoàn xe dài hơn cả bãi đỗ. Bản nháp đuổi nó ra, đưa về đầu hàng, rồi lần sau lại thử nhận — không bao giờ vừa — và cả bãi đứng chờ nó mãi. Với một server, đó là DoS: một request độc làm treo mọi người.

### Cơ chế
Đã tái hiện trên bản nháp (commit `d5544f5`): pool 2 block (32 slot), prompt 20 token, `max_tokens=100`: sau 300 bước `has_work = True`, output dừng ở **13 token**, chuỗi kẹt ở `WAITING` mãi mãi.
Sửa ba lớp:
1. **Kẹp** `max_model_len = min(cấu hình, num_blocks × block_size, max_position)` (`engine/engine.py:104`). Bất biến: mọi chuỗi kết thúc `length` trước khi cần nhiều slot hơn pool, nên chuỗi đứng một mình luôn vừa.
2. **Từ chối ngay** prompt ≥ max_model_len (đã kẹp) trong `add_request` — không bao giờ vừa thì không nhận.
3. **Phòng thủ** nếu bất biến bị phá: chuỗi đang chạy một mình mà không grow được → kết thúc `length` (dòng 201); chuỗi đầu hàng đợi không vừa dù pool trống hoàn toàn → kết thúc `length` (dòng 226).

### Vì sao không làm đơn giản hơn
Chỉ kiểm lúc `add_request` (bản nháp có kiểm prompt + 1) là chưa đủ: chuỗi **lớn dần** khi sinh. Chỉ có lớp 3 thì đúng nhưng mơ hồ (người dùng không biết giới hạn); lớp 1 làm giới hạn rõ ràng và lớp 3 là lưới an toàn.

### Kiểm chứng
`test_lone_sequence_hits_capacity_finishes_length` (kết thúc `length` ở đúng 32 token, trả hết block), `test_never_fitting_request_rejected`, `test_max_model_len_clamped_to_kv_capacity`, `test_defensive_lone_seq_without_clamp` (cố ý đặt `max_model_len = 10 000`: vẫn kết thúc, không kẹt). Mọi test dùng `run_bounded` — quá số bước là fail thay vì treo CI.

---

## 4. Cắm RMSNorm (khối 4) vào engine

### Cơ chế
`Qwen2._norm` (`engine/model.py:92`) gọi `ops.rmsnorm` khi `custom_rmsnorm` bật (mặc định với GPU, `EngineConfig.use_custom_kernels`). 49 lần RMSNorm mỗi forward (2 × 24 layer + 1).

### Kiểm chứng
`uv run python -m bench.throughput --modes sequential --n 8 --max-tokens 128 [--no-custom-kernels]`, 5 lần:

| | tok/s (tuần tự) | TPOT |
|---|---|---|
| RMSNorm PyTorch | 53,4 [53,0; 53,6] | 17,7 ms |
| RMSNorm CUDA tự viết | **65,6** [59,9; 67,3] | **14,2 ms** (−20%) |

Vì sao lớn vậy dù RMSNorm chỉ ~3,6 KB dữ liệu mỗi lần: bản PyTorch là ~7 kernel nhỏ × 49 = ~340 lần launch mỗi bước; kernel gộp còn 49. Ở decode batch 1, engine bị chặn bởi **số lần launch** (host), không phải băng thông — khớp với MBU 28% ở BASELINE. Token vẫn khớp (test GPU ở khối 6/cổng: cùng output greedy).

---

## 5. Continuous batching so với tuần tự: kết quả âm

`uv run python -m bench.throughput --n 16 --max-tokens 128 --repeats 5` (`results/throughput.json`), cùng 16 prompt, 128 token mỗi chuỗi, `ignore_eos`:

| | tok/s | TPOT |
|---|---|---|
| Tuần tự | 69,1 [68,1; 69,4] | 13,4 ms |
| Continuous batching (16 chuỗi) | 70,3 [70,3; 70,3] | **218 ms** |
| **Tăng tốc** | **1,02×** (mục tiêu ≥3×: **chưa đạt**) | |

Tải open-loop như BASELINE (`--mode continuous --rate 1 --n 16 --seed 0`, `results/loadgen-continuous-r1-n16-s0.json`):

| | Tuần tự (BASELINE) | Continuous |
|---|---|---|
| Throughput | 45,2 tok/s | 32,0 tok/s |
| TTFT p50 / p99 | 3,52 / 5,89 s | **0,41 / 0,76 s** |
| TPOT p50 / p99 | 19 / 20 ms | 222 / 231 ms |
| E2E p50 / p99 | 5,1 / 8,3 s | 17,9 / 28,6 s |

**Giải thích trên roofline.** Lý thuyết: decode batch 16 vẫn đọc 994 MB trọng số một lần → bước ≈ 5,8 ms, tức ~16× throughput. Thực tế bước batch 16 mất 218 ms vì mọi `F.linear` với M ≥ 2 rơi vào kernel `volta_fp16_s884gemm` (HMMA) mà TU117 không có Tensor Core thật: ~1,8–2,3 ms mỗi ma trận bất kể M (BASELINE mục 1). 7 ma trận × 24 layer × ~1,3 ms ≈ 218 ms. Batching chỉ “hoà vốn” vì 16 chuỗi chia nhau một bước chậm 16×.

**Không giả vờ đạt.** Lời giải đúng là kernel GEMV/“GEMV dày” tự viết cho M ≤ 8 (khối 6), cắm vào ở tuần cổng 13 và đo lại. TTFT tốt hơn hẳn (request mới không phải chờ cả hàng) — đó là lợi ích thật của continuous batching ngay cả ở đây.

## 6. Bẫy đã gặp thật

1. **Lãng phí KV vượt 10%** ở lần đo đầu (10,8%) với chuỗi ~70 token: (B−1)/2 / 70 ≈ 11%. N3 “≤10%” phụ thuộc độ dài chuỗi; ghi rõ điều kiện thay vì đổi định nghĩa.
2. **Thrashing ẩn**: bản nháp cho nạn nhân preempt được nhận lại ngay cùng bước. Test cũ vẫn qua (output đúng) nhưng tốn prefill lại mỗi bước — chỉ thấy khi đếm `preemptions`.
3. **Allocator chỉ đếm số block tự do**: trả hai lần block A sau khi đã cấp B vẫn không bị bắt nếu tổng chưa vượt; giờ kiểm từng block.
4. **So hai bên khác số token** (bẫy trong weeks/Q1.md): `bench/throughput.py` dùng `ignore_eos` và cùng `max_tokens`.
5. Import file bản nháp bằng `importlib.spec_from_file_location` để tái hiện lỗi #3 bị `dataclass` báo lỗi (module chưa trong `sys.modules`); phải chép vào package rồi import bình thường.

## 7. Bài tập cho bạn

1. Viết lại `BlockAllocator` và `AttnMeta.build` không nhìn; chạy `uv run pytest tests/test_scheduler.py -q`.
2. Bỏ dòng `if preempted: return self.running` và chạy `test_preemption_no_thrashing` — số preempt tăng bao nhiêu?
3. Tái hiện lỗi #3: comment dòng kẹp `max_model_len` và lớp phòng thủ, chạy `test_lone_sequence_hits_capacity_finishes_length` → phải fail vì `run_bounded`.
4. Thử block_size 8 và 32 với `bench.throughput`: lãng phí KV và tok/s thay đổi thế nào?
5. Tính tay: với VRAM còn 2,4 GB cho KV, bao nhiêu chuỗi 2 000 token chạy đồng thời được (0.5B và 1.5B)?

## 8. Câu hỏi phỏng vấn

1. **PagedAttention giải quyết vấn đề gì?** — Phân mảnh và cấp phát dư KV; cấp theo block nhỏ, lãng phí chỉ ở block cuối, cho phép chia sẻ block (prefix cache).
2. **Continuous batching khác static batching?** — Lập lịch theo từng bước; chuỗi xong thì ra, chuỗi mới vào ngay; TTFT và throughput tốt hơn, không padding.
3. **Preempt bằng recompute hay swap? Chọn nạn nhân thế nào?** — Recompute rẻ với model nhỏ/prompt ngắn; swap khi prefill đắt. LIFO để chuỗi cũ không đói.
4. **Làm sao scheduler không bao giờ kẹt?** — Bất biến: chuỗi đứng một mình luôn vừa (kẹp max_model_len theo dung lượng), từ chối request không bao giờ vừa, lưới an toàn khi một mình vẫn không vừa.
5. **Thrashing trong preemption là gì?** — Đẩy ra rồi nhận lại liên tục, mỗi bước tốn prefill; chặn bằng không nhận mới trong bước có preempt (hoặc hysteresis).
6. **Vì sao continuous batching trên máy này chỉ được 1,02×?** — GEMM fp16 cuBLAS M ≥ 2 chạy HMMA trên GPU không có Tensor Core → mỗi linear ~2 ms bất kể M; lý thuyết roofline cho ~16×. Sửa bằng GEMV dày tự viết.
7. **Lãng phí KV của paged phụ thuộc gì?** — (B−1)/2 slot mỗi chuỗi so với độ dài chuỗi; block nhỏ ít phí nhưng bảng dài và kernel attention khó tối ưu hơn.
