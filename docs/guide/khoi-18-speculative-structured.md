# Khối 18 (tuần 37–38): Speculative decoding và structured output

> Mục tiêu khối: (1) model nháp 0.5B đoán k token, model đích 1.5B kiểm một lượt — nhanh hơn mà **giữ đúng phân phối** của đích; (2) đầu ra JSON **luôn hợp lệ** theo schema bằng mask logit. Nghiệm thu: ≥ 1,3× cho 1.5B; JSON hợp lệ 100%. Kết quả: **1,21× đầu-cuối, 1,29× riêng phần decode (k = 2) — NOT DONE ≥ 1,3×** (lý do ở mục 3); JSON **30/30** hợp lệ trên GPU + đi ngẫu nhiên 1 000 lần trên automaton đều hợp lệ.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `engine/speculative.py` | `PagedLM` (model + pool KV riêng + graph decode bucket 1..8), `accept_reject` (lấy mẫu từ chối), `SpeculativeDecoder.generate` / `generate_target_only` |
| `engine/graphs.py` | `batch_buckets` tuỳ chọn; `ids_dev` (token từ GPU, chép D2D); **vòng 4 bộ đệm pinned + event** |
| `csrc/kernels/qgemv.cu` `q8_gemv_rows` | INT8 R = 4 hàng/warp (kiểm k+1 token = GEMV M = k+1) |
| `engine/grammar.py` | JSON Schema (tập con) → automaton ký tự; `TokenMasker` (mask trên GPU, LRU 256); `validate` |
| `engine/engine.py`, `engine/sampling.py` | `SamplingParams.json_schema`; mask trong `_sample_all`; kiểm `max_tokens ≥ độ dài tối đa của schema` |
| `tests/test_speculative.py`, `tests/test_grammar.py` | chi-square phân phối token, greedy trùng từng token; DFA, mask = vét cạn, giới hạn schema, 30/30 JSON thật |
| `bench/bench_spec.py`, `bench/bench_grammar.py` | → `results/spec.json`, `results/grammar.json` |

---

## 1. Ngân sách VRAM trước tiên
`docs/notes/vram-budget.md`: 1.5B fp16 + 0.5B fp16 = 4 076 MB — **không vừa**. Chọn đích **1.5B INT8** (khối 14: INT8 lệch ppl −0,2% ở 0.5B) + nháp **0.5B INT4 AWQ, head INT8**. Đo: 1 473,9 + 311,5 MiB trọng số, đỉnh cấp phát 2 188 MiB.

## 2. Lấy mẫu từ chối giữ đúng phân phối

### Hình dung
Thực tập sinh (nháp) viết nháp vài từ; chuyên gia (đích) đọc cả đoạn một lượt. Từ nào chuyên gia “ít nhất cũng muốn bằng ngần ấy” thì giữ; từ đầu tiên chuyên gia muốn ít hơn thì giữ với xác suất tương ứng, nếu bỏ thì chuyên gia tự chọn từ phần “mình muốn mà thực tập sinh đã đánh giá thấp”.

### Cơ chế (`accept_reject`)
Với d_i ~ q_i: nhận nếu u < p_i(d_i)/q_i(d_i). Từ chối đầu tiên ở i → rút từ chuẩn hoá(max(0, p_i − q_i)); nhận hết → rút từ p_{k+1}. Chứng minh ngắn: P(ra x) = q(x)·min(1, p(x)/q(x)) + (1 − Σ_y min(q(y), p(y)))·max(0, p(x) − q(x))/Σ max(0, p − q) = min(q, p) + max(0, p − q) = p(x). Greedy: nhận khi d_i = argmax p_i.

### Kiểm chứng
`uv run pytest tests/test_speculative.py` — 40 000 lần mỗi trường hợp, chi-square token đầu tiên = p₀: q ngẫu nhiên, q đều (nháp vô dụng), p có xác suất 0 (không bao giờ ra), q = p (không bao giờ từ chối).

## 3. Kiểm k+1 token bằng chính graph decode

### Cơ chế
k+1 token của một chuỗi = k+1 “hàng” của graph decode, hàng j ở vị trí L+j, ngữ cảnh L+j+1, **chung block table**. Mỗi layer `rope_kv_write` ghi K/V mọi hàng **trước** `attn_decode` → hàng j thấy đúng token trước nó. Mỗi hàng đi qua đúng kernel như đích tự sinh: GEMV cộng cùng thứ tự với M = 1 (cả INT8 rows), attention cùng kernel → greedy trùng **từng token** (`test_greedy_exact_equals_target`, và 8/8 prompt × k = 1..6 trong bench). Giới hạn trung thực: số đoạn split-K của attention phụ thuộc bucket (hàng, ngữ cảnh) — dưới 256 token luôn S = 1 nên chính xác tuyệt đối; dài hơn, hai đường có thể khác ở mức làm tròn.

Token bị từ chối không cần xoá: K/V của chúng nằm sau độ dài hợp lệ, bị ghi đè lượt sau. Nháp giữ `len` riêng: sau khi nhận j token, K/V hợp lệ của nháp = cũ + min(j, k−1).

### Bốn bước tối ưu (đo thật, 8 prompt × 128 token, greedy)

| Bước | k tốt nhất | tok/s (đích một mình ~95) | Vấn đề tìm thấy |
|---|---|---|---|
| Bản đầu | k = 1 | 94,3 (0,99×); k = 4: 52 | kiểm 5 hàng bị đệm lên bucket 8; INT8 GEMV M = 8 issue-bound |
| + `q8_gemv_rows` (R = 4) | k = 2 | 111,9 (1,18×) | 1.5B gate_up M = 8: 680 → 326 µs; đích 1 → 4 hàng: 9,85 → 10,95 ms |
| + bucket 1..8 + token nháp đi thẳng GPU → graph | k = 3 | **78,8 — tỷ lệ nhận 0,51 → 0,24** | **race bộ đệm pinned** (mục 5) |
| + vòng 4 bộ đệm pinned + event | k = 2 | 113–115 (**1,21×**) | — |

Riêng phần decode (bỏ prefill đích + nháp): k = 2 **134,3 vs 104,4 tok/s = 1,29×**; temperature 0,8: 1,21×.

### Vì sao chưa tới 1,3×
- Tỷ lệ nhận thấp: 0,70 (k = 1), 0,61 (k = 2) — 0.5B INT4 (ppl +14,7%) lệch khá xa 1.5B.
- Nháp **đắt**: 2,67 ms/bước so với đích 9,85 ms → c = 0,27 (lý thuyết muốn ≪ 0,1). Bước nháp bị chặn bởi phần cố định (MBU 55%, khối 14).
- Lý thuyết với α = 0,7, c = 0,27, chi phí kiểm 3 hàng ≈ 1,07×: k = 2 → 2,19 token / (2·0,27 + 1,07) = 1,36×. Đo 1,29× phần decode; phần còn lại là Python + một đồng bộ mỗi vòng.
- Mấy lượt cuối của bench chạy khi GPU đã nóng (temperature 0,8 đích một mình 75 tok/s, thấp hơn lượt đầu): số k ≥ 4 ở lượt cuối thấp hơn lượt trước — chỉ so trong cùng lượt.

## 4. Structured output: schema → automaton → mask

### Hình dung
Một đường ray: ở mỗi ga chỉ có vài hướng đi được. Ta cấm model bước vào mọi token mà chuỗi ký tự của nó trật ray ở bất kỳ ký tự nào.

### Cơ chế (`engine/grammar.py`)
- Tập con schema: object (thuộc tính theo thứ tự, tất cả bắt buộc), string (maxLength ≤ 256, ASCII in được, không escape) / enum, integer (≤ 9 chữ số), number (≤ 9 + 6 chữ số), boolean, null, array (maxItems ≤ 16). JSON gọn, không khoảng trắng.
- Dựng **ngược**: mỗi phần tử biết trước trạng thái tiếp theo. Chuỗi dùng trạng thái nén (r = số ký tự còn lại, after) thay vì 95 cạnh mỗi vị trí. Số không có ký tự kết thúc: trạng thái “đã có ≥ 1 chữ số” **chép** bảng chuyển + cờ chấp nhận của trạng thái kế.
- Automaton không chu trình → `max_chars` hữu hạn; engine từ chối `max_tokens < max_chars + 1` (mỗi token ≥ 1 ký tự): đây là điều bảo đảm **100%** — không bao giờ bị cắt giữa chừng.
- `TokenMasker`: giải mã 151 936 token một lần (0,28 s), chỉ giữ token ASCII in được trọn vẹn (byte-level BPE có token nửa ký tự UTF-8). Trạng thái cấu trúc: chỉ thử token bắt đầu bằng ký tự có cạnh (chỉ mục theo ký tự đầu). Trạng thái trong chuỗi: vector hoá numpy (token toàn ký tự thường và dài ≤ r) + thử riêng các token chứa `"`. EOS chỉ ở trạng thái chấp nhận. Mask bool trên GPU, `masked_fill(−inf)` trước khi lấy mẫu (greedy và GPU sampler).
- An toàn: schema ≤ 8 KiB, sâu ≤ 4, ≤ 32 thuộc tính, ≤ 20 000 trạng thái; enum mơ hồ bị từ chối; mask cache LRU 256 (mỗi mask 152 KB VRAM); grammar cache theo **nội dung** schema, tối đa 64.

### Kiểm chứng
`uv run pytest tests/test_grammar.py`: chuỗi hợp lệ được nhận, 9 biến thể sai bị từ chối; 1 000 lần đi ngẫu nhiên trên automaton đều ra JSON đúng schema; mask = vét cạn ở mọi trạng thái (tokenizer giả có token rỗng, khoảng trắng, ký tự Unicode); 9 schema xấu → ValueError; GPU: 5 schema × (1 greedy + 5 temperature 1,0) = **30/30** JSON parse được và đúng schema, `finish_reason = stop`.
Chi phí (`uv run python -m bench.bench_grammar`): không ràng buộc 6,99 ms/token; schema mới (mask tính lười) 7,62 ms (+9%); lần sau (cache) 6,98 ms.

## 5. Bẫy đã gặp thật
1. **Race bộ đệm pinned**: khối 15/17 đã ghi “an toàn vì mỗi bước đồng bộ”. Speculative bỏ đồng bộ giữa các bước nháp → CPU ghi lại bộ đệm pinned trong khi lệnh chép H2D trước còn xếp hàng → graph đọc vị trí/slot của bước SAU. Triệu chứng không phải crash mà **tỷ lệ nhận tụt 0,51 → 0,24** (greedy vẫn đúng vì đích kiểm lại!). Sửa: vòng 4 bộ đệm, mỗi bộ một event.
2. **Ghi graph trong vùng đo** (lần nữa, như khối 17): mỗi k mới sinh bucket (hàng, ngữ cảnh) mới → bench chạy mỗi cấu hình hai lần, lấy lần hai.
3. **Cache mask theo `id(grammar)`**: id của đối tượng đã bị thu gom có thể được cấp lại cho grammar khác → mask sai → JSON sai. Đổi khoá sang nội dung schema.
4. **Graph ghi trong `inference_mode`** chỉ phát lại được trong `inference_mode` (tensor tĩnh là inference tensor).
5. Test tự viết sai: enum `["a","ab"]` KHÔNG mơ hồ (có dấu `"` đóng) — automaton đúng, test sai.

## 6. Bài tập cho bạn
1. **Viết lại `accept_reject` không nhìn** và chứng minh trên giấy P(x) = p(x): `uv run pytest tests/test_speculative.py -k distribution`.
2. Đo tỷ lệ nhận khi nháp là 0.5B **fp16** (đích vẫn 1.5B INT8): α tăng bao nhiêu, c tăng bao nhiêu, tổng có lợi hơn không?
3. Speculative cho batch > 1 trong `LLMEngine` (mỗi chuỗi k + 1 hàng): vì sao lợi ích giảm khi batch lớn?
4. Thêm khoảng trắng tuỳ chọn sau `:` và `,` vào automaton; đo số token và độ “tự nhiên” của đầu ra.
5. Thêm `response_format` vào server (`server/protocol.py`), trả 400 khi schema vượt giới hạn.

## 7. Câu hỏi phỏng vấn
1. **Vì sao speculative decoding không đổi phân phối?** — Lấy mẫu từ chối; chứng minh min(p, q) + phần dư.
2. **Khi nào speculative có lợi?** — Decode memory-bound (kiểm k+1 ≈ giá 1), α cao, nháp rẻ (c nhỏ); kém khi batch lớn.
3. **Rollback KV khi từ chối?** — Không xoá; con trỏ độ dài hợp lệ, ghi đè.
4. **Ràng buộc JSON trên GPU làm thế nào?** — Automaton, mask theo trạng thái (cache), masked_fill trước sampling.
5. **Token nhiều ký tự gây khó gì?** — Một token có thể đi qua nhiều trạng thái, chứa dấu đóng chuỗi; mask phải đi trọn chuỗi ký tự.
6. **Làm sao bảo đảm 100% hợp lệ, không chỉ “thường hợp lệ”?** — Mọi trạng thái đều hoàn thành được (dựng ngược), automaton hữu hạn, max_tokens ≥ độ dài tối đa.
7. **Rủi ro bảo mật của structured output?** — Schema lớn/sâu → nổ trạng thái/VRAM: giới hạn kích thước, độ sâu, số trạng thái, LRU.
