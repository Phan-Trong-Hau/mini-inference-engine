# System design: “Phục vụ model 70B cho 1 000 người dùng”

> Tự trả lời 45 phút trên giấy trước khi đọc phần đáp án. Đáp án dưới đây là **một** lời giải hợp lý, mọi con số đều là ước lượng thứ tự độ lớn từ spec công bố và từ các số đo của dự án (ghi rõ nguồn) — không đo trên phần cứng đó.

## Đề
Một công ty muốn phục vụ một model dense 70B tham số (kiểu Llama-3-70B: 80 layer, hidden 8 192, GQA 64 head Q / 8 head KV, head_dim 128) dạng chat cho 1 000 người dùng **đồng thời**. Prompt trung bình 1 500 token (có system prompt chung 1 000 token), đầu ra trung bình 300 token. SLO: TTFT p99 ≤ 2 s, TPOT p99 ≤ 60 ms. Thiết kế hệ thống: phần cứng, cách chia model, lập lịch, bộ nhớ, quan sát, chi phí, rủi ro.

## Câu hỏi nên hỏi lại trước
- "1 000 đồng thời" là đang sinh cùng lúc hay đang mở phiên? (Thường chỉ ~10–30% phiên đang sinh tại một thời điểm.)
- Chấp nhận lượng tử hoá không (FP8/INT4)? Ràng buộc chất lượng đo bằng gì?
- Độ dài ngữ cảnh tối đa? Có tool/JSON không? Một vùng hay nhiều vùng?

## Đáp án tham khảo

### 1. Ước lượng tải
- Giả sử tất cả 1 000 đang sinh (trường hợp xấu): cần 1 000 / 0,06 s ≈ **16 700 token/s decode**.
- Prefill: nếu mỗi người gửi một lượt mỗi ~30 s → ~33 req/s × 1 500 token = **50 000 token/s prefill** (trừ 1 000 token chung nhờ prefix cache → ~17 000 token/s).

### 2. Bộ nhớ
- Trọng số: 70B × 2 byte (FP16) = **140 GB**; FP8 = 70 GB; INT4 ≈ 38 GB.
- KV mỗi token = 2 (K,V) × 80 layer × 8 head × 128 × 2 byte = **327 KB/token** (FP16).
- 1 000 chuỗi × 1 800 token trung bình = 1,8 M token × 327 KB ≈ **590 GB KV** — lớn hơn trọng số 4 lần. KV mới là bài toán chính. Prefix cache cho system prompt chung tiết kiệm 1 000 × 1 000 × 327 KB ≈ 327 GB → còn ~260 GB.

### 3. Phần cứng và cách chia
- Một node 8 × H100 80 GB = 640 GB HBM, NVLink ~450 GB/s/chiều mỗi GPU.
- **Tensor parallel 8 trong node** (Megatron: q/k/v/gate/up chia cột, o/down chia hàng, 2 all-reduce/layer). TP vượt node (qua InfiniBand) quá chậm cho decode → không làm.
- FP8 trọng số (70 GB / 8 = 8,75 GB/GPU) → còn ~60 GB/GPU × 8 = ~480 GB cho KV (sau khi trừ activation, CUDA graph, phân mảnh ~10%).
- Một node chứa ~400 GB KV ≈ 1,2 M token ≈ ~700 chuỗi đồng thời (có prefix cache) → cần **2 node** (data parallel giữa node) cho 1 000, cộng 1 node dự phòng = **3 node × 8 H100**.

### 4. Kiểm tra TPOT bằng roofline (cùng phương pháp khối 2/6 của dự án)
- Mỗi bước decode mỗi GPU đọc: trọng số 8,75 GB + KV của batch. Batch 500 chuỗi × 1 800 token × 327 KB / 8 GPU ≈ 37 GB/GPU. Tổng ~46 GB / 3,35 TB/s ≈ **14 ms** ở 100% băng thông; với MBU ~70% ≈ 20 ms.
- All-reduce: 2 × 80 = 160 lần/bước, mỗi lần 500 × 8 192 × 2 byte = 8 MB; ring 8 GPU: 2·7/8·8 MB / 450 GB/s ≈ 31 µs + độ trễ 7·2·~5 µs ≈ 100 µs → ~160 × 0,13 ms ≈ **21 ms**. Ngang phần tính! → cần chồng giao tiếp với tính (hoặc giảm TP xuống 4 + 2 bản sao/node). Đây là câu trả lời "khi nào TP đáng" của khối 21 (`dist/cost_model.py`).
- Tổng ~40 ms < 60 ms: đạt TPOT, biên không lớn → batch tối đa mỗi node phải bị giới hạn bởi SLO chứ không chỉ bởi bộ nhớ.

### 5. Lập lịch và phục vụ
- Continuous batching + paged KV (block 16) + prefix cache cho system prompt (radix / hash).
- **Chunked prefill** (ngân sách ~2 048 token/bước) để prompt dài không làm khựng decode (khối 16: ITL p99 0,87 → 0,14 s trên laptop).
- Cân nhắc **tách prefill / decode** (disaggregated, như DistServe/Mooncake): node prefill compute-bound, node decode memory-bound; chuyển KV qua RDMA. Đáng khi tỷ lệ prompt/đầu ra lớn (ở đây 5:1).
- Admission control: hàng đợi có giới hạn → 429 + Retry-After; gateway (AIP-01) fallback sang model nhỏ trước byte đầu tiên.
- Speculative decoding (nháp 1B hoặc EAGLE) khi tải thấp; tắt khi batch lớn (tính không còn rảnh).

### 6. Quan sát và vận hành
- Số đo theo SPEC: TTFT, TPOT, ITL p99, goodput (request đạt SLO / s), KV usage, số preempt, hàng đợi, MBU.
- Cảnh báo theo SLO burn rate, không theo CPU.
- Soak dài (rò KV block, phân mảnh), game day: giết một GPU giữa chừng (TP chết cả node → health check rút node khỏi LB).

### 7. Chi phí (ước)
- 3 node × 8 H100 × ~2–3 USD/GPU-giờ ≈ 50–70 USD/giờ. Token/giờ ≈ 16 700 × 3 600 ≈ 60 M → ~1 USD / 1 M token đầu ra ở tải đỉnh.

### 8. Rủi ro và đánh đổi
- FP8/INT4: mất chất lượng — phải đo (perplexity + bộ đánh giá nhiệm vụ, như khối 14).
- TP 8 làm một lỗi GPU hạ cả bản sao → cần ≥ N+1.
- Ngữ cảnh dài (32k) phá ước lượng KV: giới hạn hoặc định giá riêng; KV FP8.

## Thang chấm (tự chấm)
- [ ] Ước lượng KV và thấy KV > trọng số
- [ ] Dùng roofline (byte/băng thông) để ước TPOT, không đoán
- [ ] Tính chi phí all-reduce, biết TP vượt node là sai
- [ ] Nhắc prefix cache, chunked prefill, admission control
- [ ] Có số cho node, GPU, chi phí; nói rõ giả định
- [ ] Nêu rủi ro và cách kiểm chứng
