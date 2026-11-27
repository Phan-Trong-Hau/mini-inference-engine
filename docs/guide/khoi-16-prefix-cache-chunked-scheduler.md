# Khối 16 (tuần 33–34): Prefix cache (radix tree), chunked prefill, chính sách lập lịch

> Mục tiêu khối: ba thuật toán phục vụ không cần kernel mới. (1) **Prefix cache**: request có chung tiền tố (system prompt) dùng lại KV đã tính. (2) **Chunked prefill**: prompt dài không được làm khựng các luồng đang decode. (3) **Chính sách**: khi quá tải, ai được phục vụ trước. Nghiệm thu: TTFT −50% khi trùng prefix ≥ 80% (**đạt: −86% p50, −73% p99**); p99 TPOT ổn định (**ITL p99 0,87 → 0,14 s**). Bẫy: giải phóng block đang được chuỗi khác dùng — chặn bằng đếm tham chiếu + test bất biến mỗi bước.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `engine/kv_cache.py` `BlockAllocator.ref`, `incref` | Đếm tham chiếu: block về pool khi ref = 0; trả thừa vẫn là lỗi |
| `engine/prefix_cache.py` | `RadixPrefixCache`: nút = một block đầy; `match`, `insert`, `evict` (LRU lá ref = 1), `check` |
| `engine/engine.py` `_schedule`, `step` | `n_sched` mỗi chuỗi mỗi bước; khớp prefix khi nhận; chèn vào cây sau prefill / khi xong / khi preempt; chunked prefill; `policy` fcfs / priority / fair; `add_request(priority=, client=)` |
| `tests/test_prefix_cache.py` | refcount, radix LRU, không đuổi block đang dùng, đầu ra không đổi (prefix tuần tự / đồng thời, chunked 7/16/50), **stress** pool 12 block + preempt + huỷ, chính sách |
| `bench/bench_sched.py` | ba thí nghiệm open-loop → `results/sched-{prefix,chunked,policy}.json` |

---

## 1. Prefix cache bằng radix tree theo block

### Hình dung
Thư viện chung: ai đã chép tay phần mở đầu (system prompt) thì để bản chép lên kệ; người sau có cùng phần mở đầu lấy bản đó, chỉ chép tiếp phần riêng của mình. Kệ là một **cây**: mỗi nhánh là một chuỗi token, rẽ nhánh ở chỗ hai prompt bắt đầu khác nhau.

### Cơ chế (`engine/prefix_cache.py`)
- Vì attention nhân quả, K/V của token i chỉ phụ thuộc token 0..i → hai prompt chung tiền tố có **K/V giống hệt** trên tiền tố đó.
- Nút cây = **một block đầy** (16 token); khoá cạnh = bộ 16 token; đường từ gốc = tiền tố. Nút giữ **một tham chiếu** tới block (`alloc.incref`).
- `match(tokens)`: đi xuống tối đa ⌊(len − 1)/16⌋ block, tăng ref cho người gọi. Engine (`_admit`) đặt `block_table = các block khớp`, `num_computed = 16·số block` → forward chỉ tính phần còn lại; kernel prefill paged (khối 10) đã nhận `ctx_len > n_new` sẵn.
- `insert`: sau mỗi bước prefill (để request **đến sau** trong lúc request này còn chạy dùng được), khi chuỗi kết thúc (cả phần đã sinh — cho lượt hội thoại sau), và khi bị preempt (lần nhận lại khớp được thay vì tính lại từ đầu).
- `evict`: chỉ **lá** có ref = 1 (chỉ cây giữ), theo LRU (`last` cập nhật mỗi lần match/insert); bỏ lá có thể biến cha thành lá → đẩy cha vào heap. `_alloc` gọi evict khi pool thiếu.

### Ba bất biến an toàn
1. Chỉ block **đầy** vào cây → chuỗi dùng lại chỉ ghi KV ở vị trí ≥ `num_computed`, tức trong block **mới cấp riêng** → không hai chuỗi nào cùng ghi một block.
2. Khớp tối đa ⌊(len − 1)/16⌋ block → luôn còn ≥ 1 token để tính logits. Vì vậy **không cần copy-on-write** cho block cuối: block cuối của prompt luôn được tính lại vào block riêng. Cái giá: prompt dài đúng bội 16 tính lại tối đa 16 token (so với COW: chép 1 block = 12 KB/layer). Chọn đơn giản vì an toàn dễ chứng minh.
3. Không bao giờ đuổi block ref ≥ 2 (`test_evict_never_frees_block_in_use`).

### Vì sao không làm đơn giản hơn
- Băm từng block theo (băm tiền tố, nội dung) như vLLM: tương đương về khả năng chia sẻ; cây cho LRU theo **lá** tự nhiên (không đuổi block giữa khi block con còn dùng) và in ra được cấu trúc để kiểm.
- Chỉ cache đúng system prompt cố định: không giúp hội thoại nhiều lượt.

### Kiểm chứng
`uv run pytest tests/test_prefix_cache.py`. Stress (`test_stress_invariants_tiny_pool`): pool 12 block, 8 request chung tiền tố, chunked 40 token/bước, huỷ ngẫu nhiên, có preempt — **mỗi bước** kiểm: không chuỗi nào giữ block đã giải phóng; `ref[b]` = số chuỗi giữ + (1 nếu trong cây); kết thúc: dọn cây → pool đầy; đầu ra chuỗi không huỷ = chạy riêng lẻ.

`uv run python -m bench.bench_sched --exp prefix` (32 request, 2 req/s, system prompt ~900 token chung + câu hỏi riêng 30–80 token):

| | TTFT p50 | TTFT p99 | ITL p99 | token prefill đã tính |
|---|---|---|---|---|
| tắt | 0,304 s | 0,793 s | 0,291 s | 28 887 |
| bật | **0,044 s (−86%)** | **0,217 s (−73%)** | 0,042 s | **2 599 (−91%)** |

ITL cũng giảm: các bước prefill ngắn hơn nên ít làm khựng chuỗi đang decode.

---

## 2. Chunked prefill

### Hình dung
Một người xếp hàng với giỏ 3 000 món làm cả hàng 8 người chỉ mua một món phải chờ. Chunked prefill: mỗi lượt quầy chỉ quét tối đa 256 món của người giỏ lớn, xen kẽ với người mua lẻ.

### Cơ chế (`engine/engine.py`)
- Mỗi chuỗi có `n_sched` token mỗi bước. `chunked_prefill=True`: ngân sách `max_batched_tokens` tính **mọi** token của bước (decode 1, prefill dở `min(còn lại, ngân sách)`).
- Bước mà chuỗi chưa tính xong prompt: **không lấy mẫu** (logits token giữa prompt vô nghĩa), chỉ tăng `num_computed`; block được cấp dần theo `num_computed + n_sched`.
- Bước có khúc prefill không chạy CUDA Graph (batch trộn) — decode trong bước đó qua kernel prefill với n = 1.
- Không chunked: giữ đúng ngữ nghĩa Q2 (ngân sách chỉ cho prefill mới). Bẫy thật: bản đầu trừ cả token decode vào ngân sách ở chế độ thường → prompt 3 000 token (> 2 048) không bao giờ được nhận khi còn chuỗi đang chạy; số “tắt” đo lần đầu trông tốt giả tạo.

### Kiểm chứng
`uv run pytest tests/test_prefix_cache.py -k chunked` — đầu ra giống hệt với ngân sách 7, 16, 50 token.

`uv run python -m bench.bench_sched --exp chunked` (8 luồng chat 256 token output + prompt 3 000 token chen vào ~1,5 s một lần):

| | chat ITL p99 | chat TPOT p99 | prompt dài TTFT p50 |
|---|---|---|---|
| tắt | 0,871 s | 0,043 s | 0,90 s |
| chunk 256 | **0,143 s (−84%)** | 0,051 s | 2,76 s |
| chunk 512 | 0,231 s | 0,044 s | 1,45 s |

Đánh đổi thật: chunk nhỏ → khựng ít nhưng prompt dài chờ lâu hơn (nhiều bước hơn, mỗi bước còn mang decode) và TPOT trung bình chat tăng nhẹ (bước có khúc prefill chậm hơn bước decode thuần qua graph). Không có giá trị “tốt nhất” — chọn theo SLO.

---

## 3. Chính sách: FCFS, ưu tiên, công bằng theo client

### Cơ chế
`_order_key`: fcfs → (arrival); priority → (priority, arrival); fair → (số token đã phục vụ của client, arrival) — `client_service` cộng `n_sched` mỗi bước. Dùng cho thứ tự nhận từ hàng đợi **và** chọn nạn nhân preempt (lớn nhất theo khoá).

### Kiểm chứng (`--exp policy`: client heavy 10 req/s + light 1 req/s, quá tải; SLO TTFT ≤ 1 s, TPOT ≤ 0,1 s)

| | goodput tổng (tok/s) | light: TTFT p50 | light: đạt SLO | heavy: đạt SLO |
|---|---|---|---|---|
| fcfs | 130,2 | 5,71 s | 25% | 26,7% |
| priority (light trước) | **150,9** | **0,217 s** | **100%** | 25% |
| fair | 150,2 | 0,237 s | **100%** | 25% |

Khi quá tải, FCFS để client nhỏ chết đói theo client lớn. Fair không cần ai khai báo ưu tiên mà cho kết quả gần như priority. Goodput tổng tăng vì request của light (prompt và output ngắn hơn trung bình không đổi) được xong trong SLO thay vì trễ cùng mọi người. Khi không quá tải (3 + 0,6 req/s, lượt đo đầu): ba chính sách như nhau, 100% đạt SLO.

## 4. Đặt lên roofline
Prefix cache và chunked prefill không đổi kernel nào: prefix cache **bỏ FLOP** (91% token prefill không cần tính — prefill là compute-bound, ~3 TFLOP/s fp16 thật trên máy này), chunked chỉ **sắp lại** cùng FLOP theo thời gian. Chính sách không đổi tổng công việc, chỉ đổi ai chịu chờ.

## 5. Bẫy đã gặp thật
1. Ngân sách token trừ cả decode ở chế độ thường → prompt dài kẹt (mục 2).
2. Stress test lần đầu không có preempt nào (prefix chung tiết kiệm block) — test “qua” nhưng không kiểm điều cần kiểm. Thu pool xuống 12 block và output 30 token mới thật sự preempt.
3. Bench tạo engine thứ hai: KV + graph của engine cũ nằm trong chu trình tham chiếu → `del` chưa đủ, phải `gc.collect(); torch.cuda.empty_cache()`.
4. Thí nghiệm chính sách lần đầu không quá tải → ba chính sách như nhau. Kết quả âm nhưng đúng: chính sách chỉ có nghĩa khi phải chọn.

## 6. Bài tập cho bạn
1. **Viết lại `match` / `insert` / `evict` không nhìn** (40 phút): `uv run pytest tests/test_prefix_cache.py -k "radix or evict or stress"`.
2. Thêm copy-on-write để khớp cả block cuối khi prompt dài đúng bội 16; viết test chứng minh không chuỗi nào ghi vào block ref ≥ 2.
3. Đo prefix cache với hội thoại nhiều lượt (lượt k gửi lại cả lịch sử): bao nhiêu % token prefill tiết kiệm được ở lượt 5?
4. Chunked prefill chỉ khi có chuỗi đang decode (không có ai thì prefill cả prompt): đo TTFT prompt dài.
5. Thêm chính sách “SLO-aware”: ưu tiên request sắp trễ TTFT.

## 7. Câu hỏi phỏng vấn
1. **Prefix caching hoạt động thế nào, vì sao đúng?** — KV nhân quả chỉ phụ thuộc tiền tố; chia sẻ block đầy, refcount.
2. **Radix tree vs hash block?** — Tương đương chia sẻ; cây cho LRU theo lá và cấu trúc tường minh.
3. **Khi nào cần copy-on-write?** — Khi chuỗi phải ghi vào block dùng chung (block cuối chưa đầy hoặc khớp trọn prompt).
4. **Chunked prefill đổi lấy gì?** — ITL p99 0,87 → 0,14 s; TTFT prompt dài 0,9 → 2,8 s.
5. **Vì sao FCFS tệ khi quá tải?** — Client nhỏ chịu hàng đợi của client lớn: light đạt SLO 25% → 100% với fair.
6. **Use-after-free trong KV cache xảy ra thế nào và bạn chặn ra sao?** — Giải phóng block còn chuỗi khác đọc; refcount + chỉ đuổi lá ref = 1 + test bất biến mỗi bước.
