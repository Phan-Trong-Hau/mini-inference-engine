# Nhiều GPU: collective, tensor parallel, chi phí — MÔ PHỎNG trên một laptop (khối 21)

> **Đây không phải multi-GPU thật.** Laptop có một GPU; ngân sách cloud = 0. Mọi thứ dưới đây chạy bằng **nhiều tiến trình CPU trao đổi qua shared memory**. Kiểm được: thuật toán đúng, số khớp bản một tiến trình, số bước đồng bộ đúng công thức. Không kiểm được: NCCL, NVLink/PCIe thật, chồng giao tiếp với tính trên GPU (tuần 45 buổi 3: **NOT DONE**).

Mã: `dist/comm.py` (ring + tree all-reduce, all-gather), `dist/tp.py` (Qwen2 TP kiểu Megatron), `dist/cost_model.py` (α–β), `dist/bench_allreduce.py`. Test: `uv run pytest tests/test_dist.py`.

## 1. Ring và tree all-reduce

**All-reduce**: N bên mỗi bên có vector n phần tử; kết thúc, mọi bên có tổng.

**Ring** = reduce-scatter + all-gather. Vector chia N khúc. Reduce-scatter bước s (s = 0..N−2): rank r cộng khúc `(r − s − 1) mod N` của rank r−1 vào khúc tương ứng của mình. Cùng bước, rank r−1 đang ghi khúc `(r − s − 2)` — khác khúc → không race, chỉ cần một barrier mỗi bước. Sau N−1 bước rank r có tổng đủ ở khúc `(r + 1) mod N`. All-gather N−1 bước chép khúc đã đủ vòng quanh. Mỗi rank gửi 2(N−1) khúc × n/N = **2(N−1)/N · n** — gần như không phụ thuộc N: **tối ưu băng thông**.

**Tree** (cây nhị phân): reduce về rank 0 trong ⌈log₂N⌉ mức, phát ngược lại ⌈log₂N⌉ mức; mỗi mức chuyển cả n → 2⌈log₂N⌉ bước, mỗi bước n phần tử: **tối ưu độ trễ** khi n nhỏ.

**Kiểm**: N = 2..5, n = 1 / 7 / 1 000 (n < N và không chia hết), mọi rank ra đúng tổng; số lần barrier = 2(N−1) + 2 (ring) và 2⌈log₂N⌉ + 2 (tree) — "+2" là đồng bộ nạp vào và chép ra.

## 2. Mô hình α–β (Hockney)

Gửi m byte tốn α + m·β. Với N bên:

    ring:  T = 2(N−1)·α + 2(N−1)/N · n·β
    tree:  T = 2⌈log₂N⌉·(α + n·β)

N = 2: hai công thức trùng phần α (2α) nhưng ring chuyển n·β còn tree 2n·β. N lớn: ring tốn α tuyến tính theo N. Điểm hoà `dist.cost_model.crossover_bytes`.

### Đo trên "đường truyền" shared memory của laptop
`uv run python -m dist.bench_allreduce --reps 30` → results/allreduce.json (trung vị 30 lần, rank chậm nhất; máy có app nền, CPU 6 lõi):

| n (float32) | N=2 ring | N=2 tree | N=4 ring | N=4 tree |
|---|---|---|---|---|
| 1 | 67 µs | 68 µs | 349 µs | 425 µs |
| 1 024 | 58 | 68 | 327 | **253** |
| 16 384 | 138 | 133 | 810 | **609** |
| 131 072 (512 KB) | 270 | 247 | **567** | 782 |
| 1 048 576 (4 MB) | 2 337 | 1 922 | **3 957** | 4 490 |
| 4 194 304 (16 MB) | 6 276 | 6 898 | 15 931 | 15 944 |

Đọc bảng:
- **Hình dạng đúng như α–β ở N = 4**: tin nhỏ (≤ 64 KB) tree thắng (6 bước vs 8), tin vừa (512 KB–4 MB) ring thắng (ít byte mỗi rank hơn).
- **α ≈ 15–90 µs mỗi bước** — đây là chi phí `multiprocessing.Barrier` (semaphore giữa tiến trình, đánh thức qua kernel hệ điều hành), cỡ α của PCIe/NCCL thật (5–10 µs) nhân vài lần.
- **Ở 16 MB ring hết lợi thế**: mọi "link" ở đây là **cùng một bus RAM**. Lợi thế của ring là mỗi link chỉ chở 2(N−1)/N·n — chỉ có giá trị khi các link **độc lập** (NVLink giữa từng cặp GPU). Trên shared memory, tổng byte qua bus mới là thứ đắt, và cộng numpy một lõi (~2–5 GB/s) là cổ chai.
- **Khớp α–β kém** (sai số tương đối lớn nhất 38–231%): nhiễu lịch HĐH ở tin nhỏ, và mô hình giả định link độc lập không đúng ở đây. Ghi nhận như kết quả âm: α–β mô tả đúng **xu hướng** (điểm hoà tree/ring) nhưng không dự đoán được thời gian tuyệt đối trên đường truyền này.

## 3. NCCL làm gì hơn (đọc thiết kế)
- Nhiều **kênh** (channel) song song, mỗi kênh một ring trên một phần dữ liệu, để dùng hết nhiều link NVLink.
- **Pipelining** trong ring: mỗi khúc chia nhỏ thành slice, gửi slice tiếp trong khi cộng slice trước → che độ trễ, thời gian ≈ băng thông thuần.
- Thuật toán tự chọn theo cỡ: ring (lớn), tree **kép** (double binary tree — mỗi nút là lá ở một cây, trong ở cây kia, nên cả hai chiều link đều bận), CollNet/NVLS (giảm trong switch NVSwitch, Hopper).
- Ba "protocol": LL (8 byte dữ liệu + cờ, độ trễ thấp), LL128, Simple (băng thông cao) — chọn theo cỡ tin.
- Topology detection: đọc PCIe/NVLink/NIC, dựng đồ thị, chọn đường ngắn.

## 4. Tensor parallel kiểu Megatron (`dist/tp.py`)

**Ý chính**: hai phép nhân liền nhau Y = f(X·A)·B. Chia **A theo cột** → mỗi GPU có X·A_i đầy đủ một phần cột, áp f từng phần tử (SiLU·up) **không cần giao tiếp**; chia **B theo hàng** → mỗi GPU ra tổng riêng phần, **một all-reduce** cộng lại. Attention giống vậy: q/k/v chia theo head (attention của mỗi head cục bộ), o_proj chia hàng. ⇒ **2 all-reduce mỗi layer**, mỗi cái T × hidden phần tử.

Qwen2.5-0.5B, TP = 2: mỗi rank giữ 7 head Q + 1 head KV (GQA giữ nguyên nhóm vì 14/2 và 2/2 chia hết), 2 432 / 4 864 chiều MLP, nửa vocab của lm_head (logits → all-gather). Embedding, RMSNorm nhân bản. Không chia đều (ví dụ TP = 4 với 2 head KV) → báo lỗi; bản thật sẽ nhân bản KV head.

**Kiểm** (`tests/test_dist.py::test_tp2_matches_tp1_and_engine`, 14 token, fp32):
- TP = 1 (đường mã TP với world = 1) khớp `engine.model.Qwen2.forward` (đã khớp HF) ≤ 2e-4.
- TP = 2 ring và TP = 2 tree khớp TP = 1 ≤ 2e-4 trên **mọi vị trí × mọi từ vựng**, cùng argmax mọi vị trí. Lệch chỉ do thứ tự cộng fp32 khác.
- Hai rank ra logits **giống hệt từng bit** (sau all-reduce mọi rank có cùng x).
- Số barrier mỗi rank = 24 × 2 × (2 + 2) + 2 = **194** — đúng 2 all-reduce/layer + 1 all-gather.

## 5. Khi nào tensor parallel đáng (`dist/cost_model.py`)
Decode memory-bound: thời gian tính mỗi bước ≈ trọng số / N / băng thông. TP chia đôi trọng số mỗi GPU nhưng thêm 2·L all-reduce mỗi bước.

Ví dụ Qwen2.5-0.5B (988 MB, 24 layer, hidden 896), B = 1, fp16:
- Tính: 988 MB / 2 / 188,5 GB/s = 2,6 ms (từ 5,2 ms).
- All-reduce: 48 lần × ring(1 792 byte, N = 2). Với PCIe 3 x8 của laptop (α ≈ 10 µs): 48 × 2 × 10 µs ≈ **1 ms** → lợi 5,2 → 3,6 ms, chỉ 1,4× cho 2 GPU. Với NVLink (α ≈ 5 µs) ≈ 0,5 ms → 1,7×.
- Kết luận: **α thống trị ở decode** (tin nhỏ). TP đáng khi model không vừa một GPU hoặc khi batch lớn làm tin to; với model nhỏ, **data parallel** (mỗi GPU một bản sao) gần như luôn tốt hơn. 70B trên 8 H100: drills/system-design.md mục 4.

## 6. Pipeline parallel, expert parallel (lý thuyết)
- **Pipeline** (chia theo layer): giao tiếp ít (chỉ activation ở ranh giới), nhưng có "bong bóng": GPU k chờ GPU k−1. Với decode, micro-batch nhiều chuỗi để lấp bong bóng; độ trễ một token = tổng các tầng (không giảm TPOT, chỉ tăng sức chứa).
- **Expert parallel** (MoE): mỗi GPU giữ vài expert; mỗi token đi tới top-k expert → **all-to-all** hai lần mỗi layer MoE. Cân tải expert quyết định hiệu năng (token dồn vào một expert → một GPU thành cổ chai).
- **Sequence/context parallel**: chia chuỗi dài (ring attention) — khi KV một chuỗi không vừa một GPU.

## 7. NOT DONE (cần phần cứng)
- Chạy TP với NCCL trên 2 GPU thật; đo all-reduce trên NVLink/PCIe thật và khớp α–β.
- Chồng all-reduce với GEMM kế tiếp (overlap) — chỉ có ý nghĩa trên GPU.
