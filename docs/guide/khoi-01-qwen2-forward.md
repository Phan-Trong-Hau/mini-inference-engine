# Khối 1 (tuần 1–2): Hiểu Qwen2 và viết forward pass thuần PyTorch

> Mục tiêu khối: tự tay hiểu một model ngôn ngữ thật (Qwen2.5-0.5B-Instruct) từ file trọng số tới logits, và chứng minh bản tự viết cho **đúng từng con số** như thư viện chuẩn HF transformers.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `engine/model.py` | Qwen2 viết tay: embedding, 24 decoder block, RMSNorm, RoPE, GQA, SwiGLU, lm_head. Thêm tham số `trace` để lấy hidden state từng layer |
| `tools/count_params.py` | Đếm tham số **bằng công thức** từ config, đối chiếu với số đếm từ file safetensors; tính FLOP và byte mỗi token |
| `tools/compare_layers.py` | Công cụ khoanh lỗi: so hidden state của mình với HF sau từng layer |
| `tests/test_correctness.py` | 9 test: số tham số, chat template, logits 4 prompt, từng layer, công cụ khoanh lỗi bắt được lỗi cố ý, greedy 24 token |
| `docs/notes/qwen2.md` | Bảng tensor, đếm tay, FLOP/byte, giải thích 4 thành phần |

Bản nháp có sẵn `model.py` đã đúng; khối này kiểm lại từng dòng, thêm công cụ khoanh lỗi và nâng test (bản nháp chỉ test 1 prompt và test greedy có lỗ hổng: nếu engine trả 0 token thì `ref[:0] == []` vẫn qua — đã sửa thành so toàn bộ).

---

## 1. Model ngôn ngữ làm gì trong một bước

### Hình dung
Hãy tưởng tượng một dây chuyền 24 trạm. Mỗi chữ (token) đi vào dưới dạng một “phiếu” gồm 896 con số. Ở mỗi trạm, phiếu được (a) **tham khảo các phiếu đứng trước nó** (attention) và (b) **tự suy nghĩ riêng** (MLP), rồi được ghi chú thêm vào chính nó. Ra khỏi trạm cuối, phiếu của token cuối được đem so với 151 936 “mẫu chữ” để chấm điểm: chữ nào điểm cao nhất là chữ tiếp theo.

### Cơ chế
1. **Embedding** (`engine/model.py:120`): `x = E[ids]`, E có shape `[151936, 896]`. Tra bảng, không có phép tính.
2. **24 block** (`engine/model.py:124-142`), mỗi block:
   - `h = RMSNorm(x)`; `q = h·Wqᵀ + bq`, `k = h·Wkᵀ + bk`, `v = h·Wvᵀ + bv`
   - xoay q, k bằng RoPE theo vị trí; ghi k, v vào KV cache
   - `a = softmax(q·kᵀ/√64 + mask)·v` (mask causal: token chỉ nhìn token trước nó và chính nó)
   - `x = x + a·Woᵀ` (**residual**: cộng dồn, không thay thế)
   - `x = x + down(silu(gate(RMSNorm(x))) ⊙ up(RMSNorm(x)))`
3. **Đầu ra** (`engine/model.py:143-144`): RMSNorm cuối rồi `logits = x·Eᵀ` (vì `tie_word_embeddings`).

Sơ đồ một block: xem `docs/notes/qwen2.md` mục 6.

### Vì sao không làm đơn giản hơn
- Residual (`x = x + ...`) chứ không `x = f(x)`: không có residual thì gradient qua 24 tầng triệt tiêu khi huấn luyện; với inference, nó có nghĩa là mỗi layer chỉ “ghi chú thêm”, nên hidden state từng layer so được với HF một cách có ý nghĩa.
- Chỉ lấy logits **token cuối** (`x[meta.last_index]`, `engine/model.py:143`) chứ không tính cho mọi token: lm_head là ma trận lớn nhất (136 M tham số, 28% model). Tính cho 38 token prompt là 38 lần chi phí mà chỉ dùng 1.

### Kiểm chứng
```
uv run pytest tests/test_correctness.py -q      # 9 passed
```

---

## 2. Bốn thành phần: RMSNorm, RoPE, GQA, SwiGLU

### Hình dung
- **RMSNorm** như chỉnh âm lượng: mỗi phiếu bị kéo về cùng “độ to” trung bình, rồi mỗi chiều được khuếch đại theo trọng số học được.
- **RoPE** như kim đồng hồ: mỗi cặp số trong vector được xoay một góc tỉ lệ với vị trí. Hai kim xoay cùng tốc độ thì góc lệch giữa chúng chỉ phụ thuộc **khoảng cách** giữa hai vị trí, không phụ thuộc vị trí tuyệt đối.
- **GQA** như 14 người hỏi (head Q) nhưng chỉ có 2 cuốn sổ ghi chép (head KV), cứ 7 người đọc chung một cuốn. Ít sổ thì ít giấy (bộ nhớ KV).
- **SwiGLU** như một van: nhánh `gate` quyết định mở bao nhiêu, nhánh `up` mang nội dung.

### Cơ chế
- **RMSNorm** (`engine/model.py:62`): `y = w ⊙ (x / sqrt(mean(x²) + 1e-6))`. Tính trong fp32 rồi ép về dtype gốc **trước** khi nhân w — đúng thứ tự HF. Nếu đổi thứ tự, ở fp16 sẽ lệch vài ULP.
- **RoPE** (`engine/model.py:68`, `engine/model.py:102`): `inv_freq_i = θ^(−2i/d)`, i = 0..31, θ = 10⁶. Góc ở vị trí p: `p·inv_freq_i`. `cos`, `sin` được nối đôi `[f, f]` để khớp kiểu `rotate_half`: chiều i và i+32 tạo thành một cặp (không phải chiều 2i, 2i+1 như bài RoFormer gốc — HF/Qwen dùng kiểu “nửa trước, nửa sau”). Công thức: `q' = q·cos + rotate_half(q)·sin`, `rotate_half([a, b]) = [−b, a]`.
- **GQA**: k_proj ra 128 = 2 × 64 nên có 2 head KV. SDPA với `enable_gqa=True` (`engine/model.py:152`) cho head Q h dùng head KV `h // 7`.
- **SwiGLU** (`engine/model.py:138-140`): `silu(z) = z·σ(z)`.

### Vì sao không làm đơn giản hơn
- RMSNorm thay LayerNorm: bỏ bước trừ trung bình và bias, rẻ hơn và thực nghiệm không kém. Phải tính fp32 vì `mean(x²)` với x cỡ vài chục ở fp16 dễ mất chính xác (ở khối 4 viết kernel sẽ gặp lại: tổng bình phương 896 số fp16 có thể vượt 65 504).
- RoPE thay vị trí tuyệt đối cộng vào embedding: mã hoá được khoảng cách tương đối trực tiếp trong tích q·k; không cần bảng vị trí học được.
- GQA thay MHA: KV cache 12 KiB/token thay vì 84 KiB. Với 4 GB VRAM, đó là khác biệt giữa vài chục nghìn và vài nghìn token đồng thời.

### Kiểm chứng
`test_every_layer_matches_hf`: sai số tuyệt đối lớn nhất mọi layer < 1e-3. Thực đo bằng `uv run python -m tools.compare_layers`: **0,000** ở embedding và cả 24 layer (fp32 CPU, cùng phép toán và cùng kernel CPU nên ra bit-giống), logits lệch **1,17e-5**.

---

## 3. Đếm tham số, FLOP và byte

### Hình dung
Trước khi tối ưu gì, phải biết “hàng” nặng bao nhiêu. Mỗi bước sinh 1 token, GPU phải **khuân toàn bộ trọng số từ bộ nhớ ra** một lần. Nếu xe tải (băng thông) chở được X GB/s thì không thể nhanh hơn `988 MB / X` mỗi token, dù máy tính nhanh tới đâu.

### Cơ chế
Công thức trong `tools/count_params.py:16` (`by_hand`). Bảng chi tiết: `docs/notes/qwen2.md` mục 3–4.

| Đại lượng | Giá trị |
|---|---|
| Tham số tính tay | 494 032 768 |
| Tham số trong file | 494 032 768 (lệch 0,000%) |
| FLOP matmul / token | 0,988 GFLOP |
| FLOP attention / token, ngữ cảnh 512 | 0,044 GFLOP |
| Byte trọng số đọc mỗi bước decode (fp16) | 988 MB |
| KV mỗi token (fp16) | 12 288 B |
| Cường độ số học decode batch 1 | ≈ 1 FLOP/byte |

### Vì sao không làm đơn giản hơn
Có thể chỉ lấy “0,5B tham số” từ tên model. Nhưng tên làm tròn (thực tế 0,494 B) và không nói phần nào là matmul, phần nào là norm/bias; khi tính MBU (khối 11) cần đúng số byte thực đọc.

### Kiểm chứng
```
uv run python -m tools.count_params            # rel_err_% = 0.0
uv run python -m tools.count_params --model Qwen/Qwen2.5-1.5B-Instruct   # rel_err_% = 0.0
```

---

## 4. Khoanh lỗi từng layer

### Hình dung
Khi logits sai, biết “sai” chưa đủ; phải biết sai từ trạm nào. Như dò rò nước: đo áp suất từng đoạn ống, đoạn đầu tiên tụt áp là chỗ rò.

### Cơ chế
`Qwen2.forward(..., trace=list)` (`engine/model.py:108`) chép `x` sau embedding và sau mỗi block. HF trả `output_hidden_states` gồm 25 phần tử: embedding + đầu ra 24 layer, **riêng phần tử cuối đã qua final norm**. `tools/compare_layers.py:34` xử lý đúng chỗ lệch quy ước này (áp `rms_norm` của mình lên trace cuối trước khi so).

### Vì sao không làm đơn giản hơn
Dùng `register_forward_hook` trên HF là đủ cho phía HF, nhưng phía mình không phải `nn.Module` nên tham số `trace` là cách rẻ nhất, không đổi đường nóng khi `trace=None`.

### Kiểm chứng
`test_compare_tool_localizes_bug`: nhân `layers.5.mlp.up_proj` với 1,01 → công cụ báo layer 0–4 lệch 0, **layer 5 lệch 0,26**, các layer sau giữ lệch. Test khẳng định “layer 5” là chỗ đầu tiên vượt 1e-3.

---

## 5. Kết quả đo

| Phép đo | Lệnh | Kết quả |
|---|---|---|
| Logits token cuối, 4 prompt (38/36/43/37 token) | `uv run pytest tests/test_correctness.py -k logits` | max lệch 1,17e-5 / 1,05e-5 / 1,85e-5 / 1,10e-5; argmax trùng cả 4 (ngưỡng 1e-3) |
| Từng layer | `uv run python -m tools.compare_layers` | 0 ở mọi layer |
| Greedy 24 token, 2 prompt | `-k greedy` | trùng 100% |

(Fp32 trên CPU. Khối 1 chưa có số đo GPU; roofline ở khối 2.)

## 6. Bẫy đã gặp thật

1. **`repetition_penalty=1.1` trong `generation_config.json`.** `hf.generate(do_sample=False)` vẫn áp phạt lặp → kết quả khác greedy thuần. Đo lại trong khối này: với prompt “Thủ đô của Việt Nam là gì?”, bản có phạt và không phạt **lệch nhau từ token thứ 10** (đúng như ghi trong weeks/Q1.md). Test phải truyền `repetition_penalty=1.0, top_k=None, top_p=None, temperature=None`.
2. **`tie_word_embeddings`**: file không có `lm_head.weight`. Gán bằng embedding (cùng bộ nhớ, không chép).
3. **Test greedy bản nháp có lỗ hổng** `assert out == ref[:len(out)]` — trả rỗng cũng qua. Đã sửa.
4. **`torch_dtype` bị đổi tên thành `dtype`** trong transformers 5.x (đang dùng 5.24.1): cảnh báo deprecation. Đã đổi.
5. HF `output_hidden_states[-1]` đã qua final norm, các phần tử khác thì chưa — so trực tiếp sẽ thấy “layer 23 lệch” giả.

## 7. Bài tập cho bạn (tự làm, không nhìn code)

1. Viết lại `rms_norm` và `rope` vào file nháp `scratch/my_model.py`, thay vào `engine/model.py` rồi chạy `uv run pytest tests/test_correctness.py -q` — phải 9 passed.
2. Viết lại `by_hand` từ trí nhớ cho model 1.5B (28 layer, hidden 1536, 12 head, 2 KV head, head_dim 128, intermediate 8960). Đối chiếu: `uv run python -m tools.count_params --model Qwen/Qwen2.5-1.5B-Instruct`.
3. Cố ý gây 3 lỗi và dùng `tools.compare_layers` tìm lại: (a) đổi `rotate_half` thành kiểu xen kẽ (2i, 2i+1); (b) quên bias của k_proj; (c) RMSNorm nhân w trước khi ép dtype. Ghi lại lỗi nào tạo sai số lớn nhất, ở layer nào. (Gợi ý: (c) ở fp32 không thấy gì — vì sao?)
4. Tính tay byte đọc mỗi bước decode cho 1.5B ở fp16 và đoán thời gian tối thiểu mỗi token nếu băng thông 128 GB/s.
5. Vẽ tay một decoder block có ghi shape từng tensor cho T = 5 token.

## 8. Câu hỏi phỏng vấn (kèm gợi ý)

1. **Vì sao k_proj của Qwen2.5-0.5B có 128 hàng?** — GQA: 2 head KV × head_dim 64. 14 head Q chia thành 2 nhóm 7.
2. **GQA tiết kiệm gì, mất gì?** — KV cache và băng thông đọc KV giảm 7×; chất lượng giảm nhẹ so với MHA, gần MQA về tốc độ, gần MHA về chất lượng.
3. **RoPE mã hoá vị trí tương đối thế nào?** — Xoay q và k theo góc tỉ lệ vị trí; tích q_m·k_n chỉ phụ thuộc (m−n) vì R(m)ᵀR(n) = R(n−m).
4. **Vì sao RMSNorm tính fp32?** — Tổng bình phương có thể tràn hoặc mất chính xác ở fp16 (max 65 504, 10 bit mantissa).
5. **Decode batch 1 tốn bao nhiêu FLOP và byte mỗi token? Bị chặn bởi gì?** — ~1 GFLOP, ~1 GB; cường độ 1 FLOP/byte nên bị chặn bởi băng thông bộ nhớ.
6. **Làm sao chứng minh forward tự viết đúng?** — So logits với HF fp32 trên nhiều prompt, so từng layer để khoanh lỗi, so greedy token; tắt mọi xử lý logits của generation_config.
7. **`tie_word_embeddings` là gì, ảnh hưởng hiệu năng?** — lm_head = Eᵀ; tiết kiệm 136 M tham số lưu trữ nhưng mỗi bước decode vẫn phải đọc toàn bộ 136 M (lm_head là matmul lớn nhất).
8. **Vì sao chỉ tính logits token cuối khi prefill?** — Chỉ cần phân phối cho token tiếp theo; tính cho mọi token tốn T lần lm_head.
