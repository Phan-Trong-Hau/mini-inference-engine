# ADR-0009: Đọc mã vLLM, SGLang, llama.cpp — khác biệt thiết kế và điều học được (khối 20, tuần 43)

- Trạng thái: chấp nhận (2026-11-27)
- Phiên bản đọc: vLLM **0.34.0** (wheel PyPI, `vllm/v1/core/sched/scheduler.py`, `v1/core/block_pool.py`, `kv_cache_utils.py`); SGLang commit **944feb4** (`python/sglang/srt/mem_cache/radix_cache.py`); llama.cpp commit **4c73444** (`ggml/src/ggml-cuda/mmvq.cu`, `vecdotq.cuh`, `fattn-vec.cuh`, `fattn.cu`, `common.cuh`). Tất cả nằm ngoài repo (`~/scratch-q4/`).

## 1. Scheduler của vLLM (v1)

**Họ làm:** không có "pha prefill / pha decode". Mỗi request chỉ có `num_computed_tokens` và `num_tokens_with_spec`; mỗi bước, scheduler phát ngân sách `max_num_scheduled_tokens` cho các request **đang chạy trước** (vòng `while req_index < len(self.running) and token_budget > 0`), rồi mới nhận request chờ. Một prompt dài chỉ được tối đa `long_prefill_token_threshold` token/bước (chunked prefill thành hệ quả tự nhiên, không phải chế độ riêng). Thiếu block → preempt `self.running[-1]` (đến sau cùng) hoặc theo `(priority, arrival_time)` với chính sách priority. Speculative decoding chỉ là "thêm token cần tính" trong cùng công thức.

**Mình làm:** `engine/engine.py` cũng ưu tiên decode rồi mới prefill, preempt LIFO bằng recompute (ADR-0003), chunked prefill theo ngân sách (khối 16). Khác: mình vẫn phân biệt prefill/decode trong code (đường graph decode riêng), speculative là một decoder riêng (`engine/speculative.py`) không nằm trong scheduler.

**Học được:** cách biểu diễn "một con số `num_computed_tokens`" gộp được chunked prefill, prefix cache (bắt đầu từ số token đã khớp) và speculative vào **một** vòng lặp. Nếu viết lại, đây là thay đổi đầu tiên mình làm.

## 2. Prefix cache: vLLM (hash) vs SGLang (radix tree)

**vLLM:** băm từng **block đầy** theo chuỗi `hash(hash_khối_trước, token_của_khối, extra_keys)` → bảng `BlockHashToBlockMap`. Tra cứu = đi từ đầu, dừng ở block đầu tiên không có hash. Eviction: hàng đợi block rảnh theo LRU; block có hash vẫn ở trong hàng đợi rảnh, được "hồi sinh" nếu khớp trước khi bị dùng lại.

**SGLang:** cây radix thật (`TreeNode` có `key` = đoạn token, `value` = chỉ số KV), `_split_node` tách cạnh khi khớp một phần, `inc_lock_ref`/`dec_lock_ref` đi ngược lên gốc để khoá cả đường đi, `evict` dùng heap trên các **lá** có `lock_ref == 0`, xoá lá rồi đẩy cha vào heap nếu cha thành lá. `page_size` cho phép khớp theo trang.

**Mình làm:** `engine/prefix_cache.py` gần SGLang (cây theo block, LRU lá, refcount), nhưng khớp theo **block 16 token** như vLLM (không tách cạnh giữa block, không COW).

**Học được:** hai cách cho cùng kết quả khi khớp theo block; cây chỉ đáng khi `page_size = 1` (khớp từng token) hoặc cần chính sách theo cấu trúc (ví dụ ưu tiên giữ nút có nhiều con). Bảng băm đơn giản hơn và O(1) mỗi block — chọn của mình (cây) không sai nhưng tốn code hơn mức cần cho block 16.

## 3. Kernel CUDA của llama.cpp

**GEMV lượng tử (`mmvq.cu`):** lượng tử hoá **cả activation** sang q8_1 rồi tích vô hướng số nguyên bằng `__dp4a` (`vecdotq.cuh`); nhiều cột đích (`ncols_dst` ≤ 8) dùng chung một lần đọc trọng số (giống R = 4 hàng của mình ở khối 13/18); số warp và số hàng/block chọn theo bảng (`calc_nwarps`, `calc_rows_per_block`) theo loại lượng tử và kiến trúc; có biến thể **gộp gate** (`tmp_gate`) — một lần đọc x cho cả gate và up.

**Mình làm:** INT4 nhân với x **fp16** (HFMA2), không lượng tử activation. Đo ở khối 13: dp4a INT8 M = 8 nhanh hơn fp16, nhưng mình giữ fp16 x để không thêm sai số. llama.cpp đánh đổi ngược lại (thêm sai số q8_1 cho x, đổi lấy phép nhân số nguyên).

**Attention decode (`fattn-vec.cuh`):** một block cho một (head, cột Q), chia luồng thành nhóm `nthreads_KQ` cho tích Q·K và `nthreads_V` cho V, tích luỹ `half2`. Khác mình: mình split-K theo độ dài ngữ cảnh (khối 10) để có đủ block khi batch nhỏ.

**Chọn kernel theo kiến trúc (`fattn.cu`, `common.cuh`):** `turing_mma_available(cc)` trả **true cho mọi cc ≥ 7.5**, nên trên GTX 1650 llama.cpp chọn kernel FlashAttention bằng `mma` f16 và MMQ bằng `mma` — **đúng cái bẫy cuBLAS** mà khối 19 đo được (HMMA trên TU117 chậm ~10×). Đo ở PERF khối 20 (`llama-bench -fa 0/1`).

## Quyết định

1. Giữ thiết kế engine hiện tại cho v1.0; ghi "một biến `num_computed_tokens`" kiểu vLLM là việc đầu tiên nếu viết lại scheduler.
2. Không đổi prefix cache sang băm (lợi ích chỉ là bớt code; hành vi giống nhau ở block 16).
3. Ghi nhận: lượng tử activation (q8_1 + dp4a) là hướng còn để ngỏ cho INT8 ở M ≥ 4 (khối 13 bài tập 3).
