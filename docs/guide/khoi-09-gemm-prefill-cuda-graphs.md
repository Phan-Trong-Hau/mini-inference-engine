# Khối 9 (tuần 18–19): GEMM vào prefill, Nsight Systems, CUDA Graphs

> Mục tiêu khối: đưa GEMM khối 8 vào **đường prefill** để bỏ cuBLAS fp16 chậm (nguyên nhân ITL p99 1 s ở khối 7), nhìn dòng thời gian một bước bằng Nsight Systems để tìm đồng bộ ẩn, và ghi bước decode thành **CUDA Graph** để bỏ chi phí Python + launch.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `engine/model.py` | `_linear`: M ≤ 32 → GEMV, M > 32 → GEMM v5 (`model.py:102`, `:125`); nhánh attention `decode_only` không đồng bộ (`:213`); `out_index` thay boolean indexing (`:225`); `inv_freq` cache trên GPU (`:159`); NVTX từng layer |
| `engine/graphs.py` | `DecodeGraphs`: bucket (B, C), tensor tĩnh, ghi lười, `replay()` |
| `engine/kv_cache.py` | Block rác `dummy_block` / `dummy_slot` ở cuối pool (`kv_cache.py:60`) |
| `engine/engine.py` | `step()`: decode thuần → graph (`engine.py:282`); `_sample_all`: một argmax + một `.tolist()` cho cả batch (`:249`); NVTX schedule/forward/sample |
| `bench/gemm_crossover.py` | Đo điểm chuyển GEMV ↔ GEMM theo M |
| `bench/step_time.py` | Thời gian bước decode theo B, prefill theo M, MBU |
| `tools/nsys_step.py` | Vùng đo cho Nsight Systems (`cudaProfilerStart/Stop`) |
| `tests/test_graphs.py` | Graph = eager từng token (B = 1, 3, 5, 8), vượt ranh giới bucket C, vào/ra lệch nhau, block rác ngoài allocator |
| ADR-0005 | Quyết định và số đo |

---

## 1. Điểm chuyển GEMV ↔ GEMM

### Hình dung
GEMV dày (khối 6) như một người đọc danh bạ cho 8 người cùng lúc: thêm người thứ 9 phải đọc lại cả cuốn. GEMM như cả phòng cùng đọc một cuốn photo chung: chi phí cố định cao hơn (tổ chức phòng, tile, đồng bộ) nhưng thêm người gần như miễn phí. Có một số người N mà từ đó “thuê phòng” rẻ hơn.

### Cơ chế
`uv run python -m bench.gemm_crossover` đo một layer đủ 7 ma trận (q, k, v, o, gate, up, down):

| M | GEMV nhóm 8 (µs) | GEMM v3 | GEMM v5 | cuBLAS fp16 |
|---|---|---|---|---|
| 1 | **179** | 1 733 | 1 257 | 231 |
| 8 | **317** | 1 749 | 1 269 | 5 903 |
| 24 | **984** | 1 776 | 1 293 | 5 903 |
| 32 | 1 305 | 1 792 | **1 302** | 5 917 |
| 48 | 1 949 | 1 819 | **1 352** | 5 918 |
| 128 | 5 203 | 2 393 | **1 837** | 11 819 |
| 256 | 10 405 | 4 489 | **3 435** | 23 701 |

GEMV tăng tuyến tính theo ⌈M/8⌉ (mỗi nhóm đọc lại W); GEMM gần như phẳng tới M = 64 (một hàng tile, bị chặn bởi độ trễ vòng K, không bởi phép tính) rồi tăng theo bậc thang tile 64/128. Giao nhau ở M ≈ 32 với v5 (≈ 48 với v3). Ngưỡng engine: **GEMV_MAX_M = 32**.

### Vì sao không làm đơn giản hơn
Giữ ngưỡng 64 của Q1: M = 48 sẽ tốn 1 949 thay vì 1 352 µs mỗi layer. Chỉ dùng GEMM: decode batch 1 sẽ tốn 1 257 thay vì 179 µs mỗi layer (7×).

---

## 2. GEMM vào prefill và chọn v5

### Cơ chế
`_linear` (`model.py:125`): `m > 32` và extension có → `ops.gemm(x, w, b, 5)`. Chọn v5 bằng **số đo độ khớp token**, không chỉ sai số kernel: ép MỌI linear qua GEMM (`--gemv-max-m 0`) rồi so 16 prompt × 32 token với HF fp32:
```
uv run python -m tools.gpu_agreement --custom-kernels --gemv-max-m 0 --gemm-version 5 --out results/gpu_agreement_gemm_v5.json
```
v5: **16/16** khớp trọn; v3: 15/16 (một prompt lệch từ token 7). Sai số kernel v5 lớn hơn (mean 3,9e-4 vs 1,4e-4) nhưng nhỏ hơn khoảng cách logit giữa top-1 và top-2 ở 16 prompt này. Đây là bằng chứng hẹp (16 prompt, 0.5B) — ADR-0005 giữ đường lùi `gemm_version = 3`.

### Kiểm chứng (`uv run python -m bench.step_time [--no-graphs --no-gemm]`, một chuỗi, ms)

| Prefill M | cuBLAS fp16 | GEMM v5 | Tăng tốc |
|---|---|---|---|
| 128 | 293 | **52** | 5,6× |
| 512 | 1 189 | **168** | 7,1× |
| 1 024 | 2 335 | **398** | 5,9× |
| 2 048 | 4 991 | **1 124** | 4,4× |

Trên roofline: phần linear của prefill M = 512 ≈ 24 × (2·0,9 + 0,2 + 2·1,5 + 1,5) GFLOP… cụ thể 2 · 512 · 357 M tham số không kể lm_head ≈ 0,37 TFLOP → ở 3 000 GFLOP/s là ~120 ms; đo 168 ms toàn bước gồm attention + RMSNorm. Ở M = 2 048 attention SDPA (n² · D) chiếm phần lớn phần còn lại — khối 10–11.

---

## 3. Nsight Systems: tìm đồng bộ ẩn

### Hình dung
Đồng bộ ẩn giống người quản lý cứ vài phút lại bắt cả xưởng dừng tay để báo cáo: mỗi lần chỉ vài chục µs, nhưng nó làm CPU ngừng xếp việc mới, GPU chạy hết việc trong hàng rồi ngồi chờ.

### Cơ chế
```
TMPDIR=<thư mục ghi được> nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi \
    -o results/raw/step-eager uv run python -m tools.nsys_step --no-graphs
nsys stats --report nvtx_sum,cuda_api_sum results/raw/step-eager.nsys-rep
```
NVTX đánh dấu `schedule`, `forward B=…`, `sample`, `layerN`. Thấy được:
- **`cub::DeviceSelect::Flagged` 24 lần mỗi bước** (một lần mỗi layer): `o.transpose(1, 2)[meta.q_valid]` — boolean indexing cần biết trước số phần tử True → `nonzero` → **cudaStreamSynchronize**. Sửa: `AttnMeta.out_index` dựng trên CPU một lần mỗi bước, gather bằng chỉ số (`model.py:225`).
- `int(argmax)` mỗi chuỗi trong `sample()` → B lần đồng bộ mỗi bước. Sửa: `_sample_all` (`engine.py:249`) một argmax cho cả batch + một `.tolist()`.
- `inv_freq.to(device)` mỗi bước (H2D nhỏ) → cache.
- Ở chế độ graph: `forward` (CPU) còn **0,67 ms**, `sample` 18 ms — tức CPU chờ GPU: bước đã bị chặn bởi GPU, không còn bởi host.

### Bẫy
`nsys` ghi tạm vào `/tmp/nvidia/...`; trên máy này thư mục đó không ghi được → “Permission denied”. Đặt `TMPDIR`.

---

## 4. CUDA Graphs

### Hình dung
Thay vì đọc từng dòng công thức cho bếp mỗi lần nấu (400 lần “launch”, mỗi lần vài µs CPU), quay video một lần và mỗi bữa chỉ bấm “phát lại”. Video ghi lại cả **địa chỉ** nguyên liệu — nên phải luôn để nguyên liệu mới đúng chỗ cũ.

### Cơ chế (`engine/graphs.py`)
- **Bucket**: B ∈ {1, 2, 4, 8, 16, 32}, C (độ dài ngữ cảnh tối đa, chỉ vì attention SDPA cần tensor K/V gom kích thước cố định) ∈ {64, …, 4 096}. Batch 5 chuỗi → graph B = 8, 3 hàng đệm.
- **Ghi** (`_Graph`, `graphs.py:37`): chạy forward 2 lần trên stream phụ để PyTorch cấp workspace và nạp module lười (`wait_stream`, `graphs.py:64`), rồi `with torch.cuda.graph(g, pool=pool)` (`graphs.py:70`). Mọi graph dùng chung một pool bộ nhớ (chỉ một graph chạy tại một thời điểm; logits đọc xong trước lần phát kế).
- **Đầu vào tĩnh**: `ids`, `pos`, `slot`, `kv_slots`, `mask` cấp một lần; mỗi bước dựng giá trị trên CPU và `copy_` vào (`run`, `graphs.py:90`). Bẫy weeks/Q2.md: graph giữ con trỏ — tạo tensor mới thay vì `copy_` thì graph vẫn đọc tensor cũ.
- **Hàng đệm** ghi K/V vào `dummy_slot` — block cuối pool không bao giờ thuộc allocator (`kv_cache.py:60`). Không có nó, hàng đệm ghi vào slot 0 = KV của một chuỗi thật.
- **Không được** có trong vùng ghi: đồng bộ (`.item()`, boolean indexing), H2D từ CPU, shape phụ thuộc dữ liệu. Nhánh `decode_only` (`model.py:213`) làm attention bằng `view`/`reshape` thuần.

### Kiểm chứng
- Đúng: `uv run pytest tests/test_graphs.py` — graph trùng eager **từng token** với B = 1, 3, 5, 8, khi chuỗi vượt bucket C 256 → 512, khi chuỗi vào/ra lệch nhau (mỗi chuỗi = chạy một mình).
- Nhanh (`bench.step_time`, ctx 200, ms/bước):

| B | Eager | Graph | Δ |
|---|---|---|---|
| 1 | 12,67 | **10,36** | **−18%** |
| 8 | 32,91 | 31,38 | −5% |
| 16 | 62,89 | 61,07 | −3% |
| 32 | 123,2 | 120,4 | −2% |

**Nghiệm thu “−30% bước decode batch 1”: CHƯA ĐẠT (−18%).** Lý do đo được: sau graph, bước 10,36 ms ≈ tổng thời gian kernel 10,0 ms (torch.profiler) — chi phí host đã gần hết. Phần còn lại là GPU: GEMV 5,7 ms (≈ trần 5,27 ms) và **attention SDPA 2,7 ms** (kernel mem-efficient đệm 1 query lên tile 64 hàng). Ở B = 32 attention là 74 ms / 114 ms. Đó là việc của khối 10–11; đo lại −30% sau khi thay attention.

- Bẫy thật: thêm graph làm CB **chậm đi** (297,6 → 258 tok/s) khi chỉ có bucket C ≥ 256: chuỗi ngắn (~30–160 token) bị đệm lên 256 → SDPA làm thừa việc. Thêm bucket 64, 128 → **339,9 tok/s**.

---

## 5. Kết quả engine (đo lại toàn bộ, 2026-11-27)

| Đo | Cổng Q1 | Khối 9 | Lệnh |
|---|---|---|---|
| Tuần tự (TPOT) | 86,1 tok/s (11,4 ms) | **105,8 tok/s (9,24 ms)** | `uv run python -m bench.throughput --n 16 --max-tokens 128` |
| CB 16 chuỗi | 297,6 tok/s (3,46×) | **339,9 tok/s** (3,21×: tuần tự tăng nhanh hơn) | như trên |
| Open-loop 4 req/s, 32 req | 153,7 tok/s; TTFT p99 1,94 s; ITL p99 1,03 s | **172,5 tok/s; TTFT p99 0,20 s; ITL p99 0,12 s; TPOT p99 88,8 ms** | `uv run python -m bench.loadgen --mode continuous --rate 4 --n 32 --seed 0 --tag=-b9` |

Nghiệm thu tuần 18 “TTFT giảm hoặc giải thích”: **TTFT p99 giảm 9,6×**. N2 (TPOT p99 ≤ 100 ms ở tải danh nghĩa) đạt lần đầu.

## 6. Bẫy đã gặp thật
1. Graph + bucket C thô → chậm hơn eager ở chuỗi ngắn (mục 4).
2. Boolean indexing đồng bộ ẩn 24 lần/bước (mục 3).
3. `nsys` không ghi được `/tmp/nvidia` (mục 3).
4. `prompt "word " * 235` ra 265 token chứ không < 256 (system prompt mặc định thêm ~30 token) — test vượt bucket phải đo độ dài thật.

## 7. Bài tập cho bạn
1. **Tự viết `DecodeGraphs` cho một bucket B = 1, C = 256** không nhìn code; `uv run pytest tests/test_graphs.py -k "matches_eager and 1"`.
2. Cố tình bỏ `copy_` (gán `g.ids = ids.cuda()`) rồi chạy test — giải thích kết quả sai bằng câu “graph giữ con trỏ”.
3. Cố tình cho hàng đệm ghi vào slot 0 — test nào bắt được? Vì sao?
4. Đo lại `bench.gemm_crossover` với v3 thay v5 và tính ngưỡng mới.
5. Mở `results/raw/step-graph.nsys-rep` bằng `nsys-ui`: khoảng trống giữa hai `cudaGraphLaunch` là gì?

## 8. Câu hỏi phỏng vấn
1. **CUDA Graph giải quyết vấn đề gì, ràng buộc gì?** — Chi phí launch/CPU; shape, con trỏ cố định, không sync trong vùng ghi.
2. **Batch không khớp bucket thì làm gì?** — Đệm lên bucket gần nhất; hàng đệm ghi vào chỗ vô hại; đánh đổi việc thừa vs số graph/bộ nhớ.
3. **Tìm đồng bộ ẩn trong PyTorch thế nào?** — Nsight Systems (cudaStreamSynchronize, cub::DeviceSelect), `torch.cuda.set_sync_debug_mode`; thủ phạm: `.item()`, `.tolist()`, boolean indexing, `nonzero`, H2D pageable.
4. **Chọn GEMV hay GEMM theo gì?** — Đo điểm chuyển theo M; GEMV ∝ ⌈M/8⌉ lần đọc W, GEMM chi phí cố định cao.
5. **Vì sao −30% không đạt dù host overhead đã gần hết?** — Bước đã GPU-bound; phần GPU còn lại là attention kém hiệu quả.
6. **Tích luỹ HFMA2 an toàn tới đâu?** — Đoạn ngắn rồi cộng fp32; xác nhận bằng độ khớp token, không chỉ sai số kernel; giữ đường lùi.
