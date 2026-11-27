# Khối 14 (tuần 29–30): Model lượng tử hoá — perplexity, AWQ, Qwen 3B trong 4 GB

> Mục tiêu khối: cắm kernel khối 13 vào engine, **đo chất lượng** một cách so sánh được (perplexity cùng đoạn, cùng độ dài ngữ cảnh), thử ý tưởng AWQ, và chạy Qwen2.5-3B trên GPU 4 GB. Nghiệm thu: INT8 perplexity tăng ≤ 2%; 3B INT4 chạy được hoặc ghi rõ vì sao không. **Cả hai đạt.**

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `engine/model.py` `Qwen2.load_quantized` | Nạp safetensors về RAM, gộp qkv / gate_up, gộp scale AWQ, lượng tử **từng ma trận** trên GPU, bỏ fp16 |
| `engine/model.py` `_qlinear`, `_embed`, `weight_nbytes` | M ≤ 32 → GEMV lượng tử; M > 32 → giải nén + GEMM v5; embedding = gom hàng nén + giải nén |
| `quant/pack.py` `QWeight.from_float(chunk_rows=4096)` | Lượng tử theo khúc hàng (embedding 3B) |
| `quant/awq.py` | AWQ tối giản: thu activation, lưới α, lưu scale |
| `bench/quant_eval.py` | Perplexity wikitext-2, KL + top-1 so với tham chiếu, tốc độ decode, VRAM → `results/quant-*.json` |
| `bench/quant_ref_cpu.py` | Perplexity bf16 trên CPU cho model không vừa GPU |
| `tests/test_quant_model.py` | Sinh đôi giải nén, graph = eager, VRAM, scale AWQ = 1 ⇒ RTN |
| `docs/notes/vram-budget.md`, `docs/adr/0007-luong-tu-hoa.md` | Ngân sách tính trước; quyết định |

---

## 1. Perplexity: đo chất lượng sao cho so sánh được

### Hình dung
Perplexity là “model phân vân giữa trung bình bao nhiêu lựa chọn” khi đoán token kế tiếp trên một văn bản thật. Lượng tử làm model “mờ mắt” một chút → phân vân hơn → perplexity tăng.

### Cơ chế (`bench/quant_eval.py`)
- Dữ liệu: wikitext-2-raw-v1 split **test**, nối các dòng bằng `"\n\n"`, token hoá **một lần**, cắt khúc CTX = 1 024 token **không chồng nhau**, 40 khúc đầu (40 920 token được dự đoán).
- Mỗi khúc: một forward prefill (`forward(..., return_hidden=True)` trả hidden sau final norm của mọi token), lm_head + log_softmax **từng 256 hàng** (`chunk_logprobs`) — ghép cả khúc là 1 023 × 151 936 fp32 = 594 MiB, OOM với 3B (bẫy thật, mục 6).
- ppl = exp( −(1/N) Σ log p(token thật) ).
- Thêm hai chỉ số so với bản tham chiếu: **KL(ref ‖ q)** trung bình theo token và **tỷ lệ top-1 trùng**. 0.5B: KL đầy đủ so với fp16. 3B (từ lượt đo sau): KL trên phân hoạch {top-32 của ref, phần còn lại} — **cận dưới** của KL thật (gộp sự kiện không làm tăng KL), lưu được 32 giá trị thay vì 151 936 (bản đầu lưu đủ phân phối: 12 GB đĩa cho 40 khúc).

### Vì sao không làm đơn giản hơn
- Ngữ cảnh khác nhau giữa các bản → không so được (ngữ cảnh dài hơn luôn cho ppl thấp hơn) — bẫy weeks/Q3.md. Ở đây mọi biến thể dùng **đúng cùng các khúc** (cố định trong code).
- Chỉ so token sinh ra với fp16: một token lệch kéo theo cả đoạn lệch — quá nhạy, không định lượng. ppl + KL đo trên mọi vị trí với ngữ cảnh thật.

### Kiểm chứng
`uv run python -m bench.quant_eval --model Qwen/Qwen2.5-0.5B-Instruct --variants fp16,int8,int4` → fp16 **15,790**, INT8 **15,757 (−0,2%)**, INT4 **20,819 (+31,9%)**. INT8 thấp hơn fp16 một chút là nhiễu (KL 0,003, top-1 trùng 96,9%) — không phải INT8 “tốt hơn”.

---

## 2. Đưa trọng số lượng tử vào forward

### Cơ chế (`engine/model.py`)
- `_linear(x, w, b)`: nếu `w` là `QWeight` → `_qlinear`. M ≤ 32 (decode, batch nhỏ): `ops.qgemv_int4/int8` theo nhóm 8 hàng (như GEMV fp16 khối 6). M > 32 (prefill): `ops.dequant_int4` cả ma trận ra fp16 (bộ cấp phát của PyTorch dùng lại vùng nhớ) rồi GEMM v5.
- Embedding gắn với lm_head (cả 0.5B lẫn 3B): **một** `QWeight` cho cả hai. Tra embedding = `q[ids]`, `sz[ids]` (T hàng nén) → giải nén T hàng (`_embed`). Không giữ bản fp16 622 MB của 3B.
- Chỉ đường fused (khối 11) hỗ trợ lượng tử: q/k/v và gate/up được gộp **trước** khi lượng tử, nên không có tensor q_proj riêng; forward tham chiếu báo lỗi rõ ràng.
- CUDA Graph chạy nguyên vẹn (`test_quantized_graph_equals_eager`): mọi kernel lượng tử nhận con trỏ cố định, không đồng bộ.

### Vì sao không làm đơn giản hơn
- Giải nén trọng số một lần khi nạp, chạy fp16: mất toàn bộ lợi ích (byte đọc mỗi bước như fp16) và 3B không vừa.
- Kernel GEMM INT4 riêng cho prefill: prefill compute-bound, giải nén 0,68 ms/ma trận lớn so với GEMM hàng chục ms — không đáng trên máy không Tensor Core.

### Kiểm chứng
`uv run pytest tests/test_quant_model.py` — so logits của model lượng tử với model fp16 mang **trọng số đã giải nén** (`_dequant_twin`) ở n = 5, 24 (GEMV lượng tử) và 100 (giải nén + GEMM): lệch < 0,25 trên logits cỡ ±20, argmax trùng.

---

## 3. AWQ tối giản

### Hình dung
Vài “kênh đầu vào” mang activation lớn gấp nhiều lần phần còn lại. Lỗi làm tròn ở cột trọng số tương ứng bị nhân lên bởi chính activation đó. Phóng to các cột quan trọng trước khi lượng tử (để bước lượng tử tương đối của chúng nhỏ lại), rồi thu nhỏ activation tương ứng — kết quả toán học không đổi.

### Cơ chế (`quant/awq.py`)
- y = x·Wᵀ = (x/s)·(W·diag(s))ᵀ. s = mean|x|^α, chuẩn hoá để trung bình nhân = 1.
- `capture`: chạy model fp16 trên 16 mẫu × 512 token wikitext-2 **train** (khác test), bắt đầu vào của qkv / gate_up / down mỗi layer (thay tạm `model._linear`), lấy mẫu 4 096 hàng, đưa về CPU (giữ hết là 2,6 GB → OOM thật).
- `search`: α ∈ {0, 0,1, …, 1}; chọn α làm ‖XWᵀ − (X/s)·Q(W·diag(s))ᵀ‖² nhỏ nhất. α = 0 là RTN.
- Gộp 1/s không tốn gì lúc chạy (`load_quantized`): qkv và gate_up → chia trọng số RMSNorm phía trước; down → chia hàng up_proj (silu(g)·u tuyến tính theo u).
- o_proj bỏ qua: đầu vào là softmax·V; gộp vào hàng v_proj được nhưng s phải chung cho 7 head query dùng chung một head KV (GQA).

### Kiểm chứng
`uv run python -m quant.awq` → α tối ưu phần lớn 0,3–0,5; sai số đầu ra giảm trung bình **2,75×** (down layer 23: 0,0385 → 0,0099). Perplexity INT4: RTN 20,82 → AWQ **19,81**; thêm lm_head INT8: **18,11 (+14,7%)**. Test `test_identity_awq_scales_equal_rtn`: s = 1 cho trọng số lượng tử giống hệt RTN.

### Vì sao không làm đơn giản hơn (và vì sao AWQ chưa đủ)
RTN INT4 + 31,9% ở 0.5B là lớn: model nhỏ ít dư thừa. Phần lớn lỗi đến từ **lm_head** (27% byte, quyết định trực tiếp phân phối): giữ head fp16 một mình đã kéo về +20,8%. AWQ gốc còn clip trọng số và tìm s theo từng khối — chưa làm.

---

## 4. Qwen2.5-3B trong 4 GB

### Ngân sách tính trước (`docs/notes/vram-budget.md`)
Linear 2 774,5 M tham số × 0,53125 byte = 1 474 MB; embedding = lm_head 311,2 M × 0,53125 = 165 MB → **1 563 MiB**. KV 36 KB/token (4 096 token = 144 MiB). Context ~300 MB. Tổng ~2,2 GB → vừa. INT8: 2 947 MiB trọng số + context + vùng tạm khi lượng tử > 3 716 MiB thấy được → **không vừa**.

### Cơ chế nạp (`load_quantized`)
Đọc safetensors (bf16) về RAM; từng layer: ghép qkv / gate_up trên CPU, đẩy **một** ma trận lên GPU dưới dạng fp16, lượng tử theo khúc 4 096 hàng, bỏ bản fp16. `torch.cuda.empty_cache()` cuối cùng để trả vùng tạm về driver — nếu không, `KVCache.auto_num_blocks` (dựa trên `mem_get_info`) chỉ thấy 285 MiB trống (bẫy thật).

### Kiểm chứng (`results/quant.json`)
- `weight_nbytes` = **1 563,8 MiB** (tính trước 1 563); đỉnh cấp phát 2 444 MiB (gồm KV pool tự chọn).
- Decode B = 1: **11,89 ms/token (84 tok/s), MBU 74%**; B = 8: 43,6 ms (184 tok/s).
- Chất lượng: không có tham chiếu fp16 trên GPU → `bench.quant_ref_cpu --chunks 4` chạy forward tham chiếu bf16 trên CPU (239 s): ppl **9,599**; INT4 cùng 4 khúc **11,564 (+20,5%)**, INT4 + head INT8 **10,920 (+13,8%)**.
- So với 0.5B fp16 (15,79): **3B INT4 tốt hơn hẳn** và chỉ chậm 1,9× — lượng tử hoá đổi một model nhỏ lấy một model lớn hơn 6× trong cùng VRAM.

---

## 5. Đặt lên roofline

| Biến thể | Byte/bước B=1 | Trần (188,5 GB/s) | Đo | MBU |
|---|---|---|---|---|
| 0.5B fp16 | 988 MB | 5,24 ms | 6,38 ms | 82% |
| 0.5B INT8 | 495 MB | 2,63 ms | 3,78 ms | 70% |
| 0.5B INT4 | 263 MB | 1,39 ms | 2,56 ms | 55% |
| 3B INT4 | 1 640 MB | 8,70 ms | 11,89 ms | 74% |

Byte càng ít, phần **cố định** (attention, norm, RoPE, sampling, ~237 kernel launch, chi phí host) càng chiếm tỷ lệ lớn: 0.5B INT4 chỉ còn 55%. Đó là đầu vào cho khối 15 (bỏ đồng bộ) và khối 17 (overhead host).

## 6. Bẫy đã gặp thật

1. **Vùng tạm của phép lượng tử bị giữ** bởi caching allocator → KV cache “không đủ VRAM (còn 285 MiB)”. Sửa: `empty_cache()` cuối `load_quantized`.
2. **Embedding 3B**: lượng tử cả 151 936 × 2 048 một lần cần > 1 GiB fp32 tạm → OOM. Sửa: `chunk_rows=4096`.
3. **Ghép log_softmax cả khúc** (594 MiB) → OOM với 3B; và lưu đủ phân phối tham chiếu → 12 GB đĩa. Sửa: sinh từng 256 hàng; lưu top-32.
4. **Calibration AWQ giữ hết activation** (2,6 GB) → OOM; sửa: lấy mẫu ngay trong hook, đưa về CPU.
5. **Tham chiếu giải nén bằng torch trong test** dùng int64 trung gian ~1 GiB cho lm_head → OOM; dùng kernel giải nén (đã test khớp từng bit).
6. INT8 0.5B có ppl thấp hơn fp16 0,2%: nhiễu, không phải cải thiện — KL 0,003 cho biết hai phân phối gần như trùng.
7. Ollama (`llama-server`) giữ 176 MiB VRAM khi bắt đầu đo → `ollama stop`.

## 7. Bài tập cho bạn

1. **Viết lại `load_quantized` không nhìn** cho riêng INT8 (không AWQ): kiểm `uv run pytest tests/test_quant_model.py -k "twin or smaller"`.
2. Tính tay ngân sách VRAM cho Qwen2.5-7B INT4 (H 3584, I 18944, L 28, n_kv 4, vocab 152 064, không gắn embedding). Vừa 4 GB không?
3. Thêm o_proj vào AWQ với ràng buộc GQA (s chung theo head KV, gộp 1/s vào hàng v_proj). Đo ppl.
4. AWQ cho 3B: chạy calibration **từng layer** (nạp layer i fp16, đẩy activation qua, lưu đầu vào layer i+1). Bao nhiêu VRAM?
5. Thử group 64 cho 0.5B INT4 (`load_quantized(..., group=64)`): ppl và tốc độ thay đổi thế nào?

## 8. Câu hỏi phỏng vấn

1. **Làm sao chạy model 3B trên GPU 4 GB?** — Ngân sách: INT4 g128 = 0,53 byte/tham số → 1,6 GB; lượng tử khi nạp từng ma trận; KV fp16 36 KB/token.
2. **Perplexity đo thế nào cho công bằng giữa các bản lượng tử?** — Cùng văn bản, cùng khúc, cùng độ dài ngữ cảnh, không chồng; thêm KL/top-1.
3. **AWQ khác GPTQ thế nào?** — AWQ: scale theo độ lớn activation, gộp vào phép trước, không cập nhật trọng số; GPTQ: bù lỗi bằng Hessian xấp xỉ, cập nhật cột còn lại.
4. **Vì sao lm_head nhạy với lượng tử?** — Quyết định trực tiếp logits của 151 936 token; ở 0.5B chiếm 27% byte.
5. **Lượng tử hoá làm decode nhanh hơn bao nhiêu và vì sao không đúng tỷ lệ byte?** — 0.5B INT4: byte ÷3,8 nhưng thời gian ÷2,5 vì phần cố định (attention, launch, host) không giảm.
6. **Prefill với trọng số INT4 làm thế nào?** — Giải nén ra fp16 rồi GEMM: prefill compute-bound; Tensor Core có thể làm trực tiếp (Marlin) — máy này không có.
7. **Model 3B INT4 hay 0.5B fp16?** — 3B INT4 ppl 11,4 vs 15,8, 1,7 GB vs 0,9 GB, chậm 1,9×: thường chọn 3B INT4.
