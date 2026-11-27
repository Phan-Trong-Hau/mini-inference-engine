# Khối 21 (tuần 44–45): Nhiều GPU — all-reduce, tensor parallel (MÔ PHỎNG)

> Mục tiêu khối: ring/tree all-reduce và mô hình chi phí α–β; tensor parallel kiểu Megatron mô phỏng bằng 2 tiến trình, **số khớp bản 1 GPU**. Bẫy khối nêu đích danh: *gọi là "đã làm tensor parallel" khi chỉ mô phỏng*. Nên nói rõ: **đây là mô phỏng trên CPU; TP với NCCL trên 2 GPU thật là NOT DONE** (ngân sách cloud 0). Kết quả: ring + tree đúng với N = 2..5 và n lẻ; Qwen2.5-0.5B TP = 2 (ring và tree) khớp TP = 1 và engine ≤ 2e-4 trên mọi logit, cùng argmax, đúng 194 lần đồng bộ mỗi rank. Ghi chú sâu: [notes/multi-gpu.md](../notes/multi-gpu.md).

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `dist/comm.py` | `Comm`: hộp thư mỗi rank trong một vùng `multiprocessing.shared_memory`, `Barrier` mỗi bước; `all_reduce(algo="ring"|"tree")`, `all_gather` |
| `dist/tp.py` | `shard_weights` (q/k/v/gate/up chia cột, o/down chia hàng, lm_head chia vocab), `forward_shard`, `run_tp(world, algo)` |
| `dist/cost_model.py` | α–β cho ring/tree, điểm hoà, ước TP decode (link tham khảo NVLink/PCIe) |
| `dist/bench_allreduce.py` | đo + khớp α–β → `results/allreduce.json` |
| `tests/test_dist.py` | 27 test: phủ khúc, all-reduce N = 2..5 × n = 1/7/1 000 × ring/tree + số bước, mô hình chi phí, TP2 = TP1 = engine |

## 1. Ring all-reduce

### Hình dung
N người ngồi vòng tròn, mỗi người một tờ giấy chia N ô số. Mỗi lượt, ai cũng chuyển **một ô** cho người bên phải, người nhận cộng vào ô cùng vị trí. Sau N−1 lượt, mỗi người có **một ô** đã cộng đủ của cả vòng; thêm N−1 lượt chuyền ô đã đủ là ai cũng có đủ.

### Cơ chế
Rank r ở bước s của reduce-scatter cộng khúc `(r − s − 1) mod N` của rank r−1. Rank r−1 cùng lúc ghi khúc `(r − s − 2)` — khác khúc nên không race, một barrier mỗi bước là đủ. Mỗi rank gửi 2(N−1)/N · n phần tử tổng cộng — gần không đổi khi N tăng (tối ưu băng thông). Tree: 2⌈log₂N⌉ bước, mỗi bước cả n (tối ưu độ trễ).

### Vì sao không làm đơn giản hơn
"Mọi rank gửi hết cho rank 0, rank 0 cộng rồi phát lại": rank 0 nhận (N−1)·n và gửi (N−1)·n — link của nó là cổ chai, tăng tuyến tính theo N.

### Kiểm chứng
`uv run pytest tests/test_dist.py -k all_reduce` — n = 1 (ít hơn số rank: có khúc rỗng), n = 7 (không chia hết), N = 3, 5 (không phải lũy thừa 2: cây lệch); số barrier đúng công thức.

## 2. Đo: α–β đúng xu hướng, sai số tuyệt đối

N = 4: tin ≤ 64 KB tree nhanh hơn (253 vs 327 µs ở 4 KB), 512 KB–4 MB ring nhanh hơn (3 957 vs 4 490 µs ở 4 MB) — đúng điểm hoà α–β dự đoán. Nhưng ở 16 MB hai cách bằng nhau và khớp α–β sai tới 38–231%: mọi "link" là **cùng một bus RAM**, nên lợi thế "mỗi link chở ít byte" của ring biến mất. Bài học: mô hình chi phí chỉ đúng khi giả định topology của nó đúng (link độc lập từng cặp như NVLink).

## 3. Tensor parallel kiểu Megatron

### Hình dung
Hai bước nhân liền nhau: bước đầu chia **theo cột** cho hai người — mỗi người có đủ một nửa số cột kết quả, làm tiếp phép theo phần tử (SiLU·up) không cần hỏi ai; bước sau chia **theo hàng** — mỗi người ra một tổng riêng phần, **cộng một lần** (all-reduce) là xong.

### Cơ chế (`dist/tp.py`)
Rank r giữ head Q [7r, 7r+7), head KV r (GQA giữ nhóm), chiều MLP [2 432r, 2 432(r+1)), nửa vocab lm_head. Mỗi layer: attention cục bộ → o_proj (chia hàng) → **all-reduce** → MLP → down (chia hàng) → **all-reduce**. Cuối: logits cục bộ → **all-gather**. Embedding và RMSNorm nhân bản.

### Vì sao không làm đơn giản hơn
Chia **cả hai** ma trận theo cột: phải all-gather giữa gate/up và down (thêm một collective mỗi MLP, và mỗi rank phải giữ cả activation trung gian). Chia head không theo nhóm GQA: một rank cần KV head của rank kia → giao tiếp trong attention.

### Kiểm chứng
`uv run pytest tests/test_dist.py -k tp2` (~1 phút, 3 lần nạp model fp32 trên CPU): TP = 1 khớp `Qwen2.forward` của engine; TP = 2 (ring, tree) khớp TP = 1 ≤ 2e-4 ở **mọi vị trí × 151 936 logit**; hai rank ra logits giống hệt từng bit; 194 barrier = 24 × 2 × 4 + 2.

## 4. Khi nào TP đáng
`dist/cost_model.py`: Qwen2.5-0.5B decode B = 1 trên 2 GPU laptop: tính 5,2 → 2,6 ms, nhưng 48 all-reduce × 2 bước × α 10 µs (PCIe) ≈ 1 ms → chỉ 1,4×. **α thống trị decode** (tin 1,8 KB). TP đáng khi model không vừa một GPU hoặc batch lớn; model nhỏ thì data parallel. 70B: drills/system-design.md mục 4 (all-reduce 160 lần/bước ≈ ngang thời gian tính → phải overlap).

## 5. Bẫy đã gặp thật
1. Gọi `pgrep -f <mẫu>` để chờ một tiến trình: mẫu khớp **chính shell đang chờ** → vòng chờ không bao giờ dừng. Chờ theo PID.
2. Rank thoát trước khi rank khác đọc hộp thư của nó → dữ liệu rác: cần barrier **sau** khi chép kết quả ra (đồng bộ thứ 2 trong "+2").
3. `torch.set_num_threads` mặc định = số lõi ở mỗi tiến trình → 2 tiến trình tranh nhau gấp đôi lõi; chia đều.

## 6. Bài tập cho bạn
1. Viết lại `_ring` không nhìn, chạy `uv run pytest tests/test_dist.py -k "ring"`.
2. Thêm **recursive doubling** (mỗi bước trao đổi với rank r ⊕ 2^k, log₂N bước, mỗi bước cả n); so ba thuật toán bằng `uv run python -m dist.bench_allreduce --worlds 2,4`.
3. TP = 2 cho **prefill + decode có KV cache** (hiện chỉ forward cả chuỗi); kiểm greedy 32 token trùng engine.
4. Pipelining trong ring: chia mỗi khúc thành 4 slice; đo ở 16 MB — có lợi gì trên shared memory không? Vì sao?
5. (Cloud, NOT DONE) 2 GPU thật: thay `Comm` bằng `torch.distributed` backend NCCL, đo all-reduce 4 KB–64 MB, khớp α–β.

## 7. Câu hỏi phỏng vấn
1. Công thức chi phí ring và tree all-reduce; khi nào chọn cái nào? *Gợi ý: 2(N−1)α + 2(N−1)/N·nβ vs 2log₂N(α + nβ).*
2. Vì sao Megatron chia cột rồi chia hàng? *Gợi ý: phép theo phần tử ở giữa không cần giao tiếp; 1 all-reduce mỗi khối.*
3. TP với GQA: chia head KV thế nào khi số head KV < số GPU? *Gợi ý: nhân bản KV head.*
4. Vì sao TP ít lợi cho decode model nhỏ? *Gợi ý: α thống trị; 2L all-reduce mỗi bước.*
5. NCCL làm gì để đạt gần băng thông link? *Gợi ý: nhiều channel, pipelining slice, double binary tree, protocol LL/LL128/Simple.*
6. Pipeline parallel và bong bóng; expert parallel và all-to-all. *Gợi ý: micro-batch; cân tải expert.*
7. Bạn đã làm tensor parallel chưa? *Gợi ý: trả lời đúng — mô phỏng khớp số trên CPU, chưa chạy NCCL trên GPU thật.*
