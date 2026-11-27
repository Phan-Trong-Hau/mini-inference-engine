# Khối 15 (tuần 31–32): Sampling trên GPU, điểm đồng bộ, bộ nhớ pinned

> Mục tiêu khối: bỏ các điểm đồng bộ CPU–GPU không cần thiết trong vòng decode. Thủ phạm lớn nhất còn lại sau Q2 là **sampling bằng Python**: mỗi chuỗi lấy mẫu ngẫu nhiên chạy ~10 kernel nhỏ (chia, topk, softmax, sort 151 936 phần tử, cumsum, scatter, multinomial) và một `int(...)` = một lần CPU chờ GPU. Nghiệm thu: hết sync không cần thiết; phân phối đúng (chi-square). Bẫy: seed khác kết quả CPU; race giữa stream.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `csrc/kernels/sampling.cu` | `sample_rows`: argmax, temperature, top-k (radix select), top-p (radix select theo khối lượng), Philox4x32-10, rút bằng quét tiền tố số nguyên — một block/hàng, cả batch một kernel |
| `engine/engine.py` `GPUSampler` | Tham số từng hàng qua bộ đệm pinned → H2D bất đồng bộ; token D2H vào pinned + một event; `EngineConfig.use_gpu_sampling` |
| `tests/test_sampling_gpu.py` | Philox khớp bản Python; greedy = argmax (cả hoà); chi-square 9 cấu hình (V = 40 và V = 151 936); tái lập theo seed, không phụ thuộc vị trí trong batch; engine: cùng seed → cùng chuỗi dù batch khác |
| `bench/bench_sampling.py` | kernel vs Python từng hàng; bước decode bật/tắt; pinned vs pageable → `results/sampling.json` |
| `tools/nsys_step.py --sample [--no-gpu-sampling]` | timeline để đếm sync |

---

## 1. Tìm điểm đồng bộ trong timeline

### Hình dung
CPU là người ra lệnh, GPU là xưởng. Mỗi lần CPU hỏi “xong chưa, cho tôi kết quả” (`.item()`, `int(tensor)`, `.tolist()`, chép từ GPU về bộ nhớ thường), CPU đứng chờ cho tới khi xưởng làm xong **mọi việc** đã giao — không ra được lệnh mới trong lúc đó.

### Cơ chế
`nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi -o results/raw/samp-cpu python -m tools.nsys_step --batch 8 --sample --no-gpu-sampling`, rồi `nsys stats --report cuda_api_sum`. Đếm theo tên API: `cudaStreamSynchronize`, `cudaEventSynchronize`, `cudaMemcpyAsync`, `cudaLaunchKernel`.

### Kiểm chứng (B = 8, temperature 0,8, top_p 0,9, 9 bước gồm 1 prefill)

| | sync | launch kernel | memcpy |
|---|---|---|---|
| Sampling Python (Q2) | **86** `cudaStreamSynchronize` | 2 398 | 270 |
| Sampling GPU | **10** `cudaEventSynchronize` + 14 `cudaStreamSynchronize` | 464 | 114 |

Mỗi bước decode giờ có **đúng một** điểm đồng bộ (event sau khi chép B token về). 14 lần còn lại nằm trong 2 bước prefill eager: `AttnMeta.build_paged` dựng 5 tensor + `ids`, `pos` từ list Python bằng `torch.tensor(..., device=...)` = 7 lần chép kèm chờ mỗi bước prefill (khối 17 chuyển phần này sang C++).

### Vì sao không bỏ nốt sync cuối
Token của bước n là đầu vào của bước n+1 **và** CPU cần nó để kiểm EOS / chuỗi dừng / stream về client. Bỏ được chỉ khi lập lịch bất đồng bộ (bước n+1 lấy token thẳng từ tensor GPU, CPU xử lý kết quả bước n trong lúc GPU chạy bước n+1, chấp nhận lãng phí một bước cho chuỗi vừa kết thúc). Chưa làm ở khối này — ghi lại ở mục 6.

---

## 2. Argmax và radix select

### Hình dung
Tìm người cao thứ 50 trong 151 936 người mà không xếp hàng cả đám: chia theo **chữ số** chiều cao từ hàng cao nhất xuống. Lượt 1 đếm số người theo 8 bit đầu, biết ngay người thứ 50 rơi vào nhóm nào; lượt 2 chỉ xét nhóm đó, theo 8 bit kế; 4 lượt là xong — không sắp xếp.

### Cơ chế (`sampling.cu`)
- Khoá giữ thứ tự: `fkey(x)` — float dương: bật bit dấu; float âm: đảo mọi bit → so sánh uint32 cùng thứ tự với float.
- `radix_select<false>`: 4 lượt × 8 bit; mỗi lượt histogram 256 ngăn **trong shared**, luồng 0 quét từ ngăn cao xuống tìm ngăn chứa phần tử thứ k, trừ dần k. Kết quả: khoá chính xác của phần tử lớn thứ k; giữ mọi khoá ≥ nó (hoà giữ hết, như `logits < kth → −inf` của bản Python).
- argmax: cặp (giá trị, chỉ số) rút gọn bằng shuffle; hoà → chỉ số nhỏ nhất (`test_greedy_matches_argmax_and_ties`).

---

## 3. Top-p không sắp xếp, và vì sao khối lượng là SỐ NGUYÊN

### Cơ chế
- Khối lượng mỗi token **điểm cố định**: `q = ⌊exp((x − max)/T) · 2³¹⌋` (`qmass`), tổng Z cộng vào u64.
- top-p = radix select theo **khối lượng** thay vì theo số đếm: tìm khoá τ mà khối lượng các token lớn hơn hẳn τ < ⌈p·Z⌉ ≤ khối lượng các token ≥ τ → giữ token nếu tổng xác suất các token **đứng trước** < p (đúng ngữ nghĩa bản Python).
- Rút: Philox → u64 r; đích = ⌊r·Z′ / 2⁶⁴⌋ (`__umul64hi`); mỗi warp sở hữu một đoạn liền (bội 128), tổng đoạn → cộng dồn 32 số theo thứ tự cố định → warp chứa đích đi từng ô 32 phần tử, quét tiền tố trong warp, `__ballot_sync` tìm lane đầu tiên vượt đích.

### Vì sao không làm đơn giản hơn
- **Float + atomicAdd** cho histogram khối lượng: thứ tự cộng nguyên tử thay đổi mỗi lần chạy → tổng lệch vài ULP → ở biên top-p có thể giữ/bỏ khác token → **cùng seed khác kết quả**. Cộng số nguyên có tính kết hợp: kết quả từng bit như nhau dù thứ tự nào.
- Cái giá: token có xác suất < 2⁻³¹ × xác suất lớn nhất bị bỏ hẳn; tổng khối lượng bị bỏ ≤ V·2⁻³¹ ≈ 7·10⁻⁵ trong trường hợp xấu nhất (mọi token đều ngay dưới ngưỡng).
- Sắp xếp cả hàng (bản Python): 151 936 phần tử / hàng mỗi bước — chính là phần đắt nhất.

---

## 4. Philox theo seed từng request

### Cơ chế
Philox4x32-10 (Salmon et al. 2011): 10 vòng nhân 32×32→64 bit với hai hằng số, XOR với khoá, khoá cộng hằng số Weyl mỗi vòng. **Không trạng thái**: đầu ra là hàm thuần của (khoá = seed, bộ đếm = offset). Engine dùng offset = **số token chuỗi đã sinh** → token thứ i của request chỉ phụ thuộc (seed, i, logits) — không phụ thuộc chuỗi nằm ở hàng nào, batch có bao nhiêu chuỗi (`test_seed_reproducible_and_batch_independent`, `test_engine_gpu_sampling_seeded_reproducible`). Request không có seed: engine rút seed 62 bit từ một generator CPU riêng.

### Bẫy “seed khác kết quả CPU”
Cùng seed, GPU sampler cho chuỗi **khác** bản Python (`torch.multinomial` dùng bộ sinh khác). Đây là chủ đích: điều được hứa là “cùng seed → cùng kết quả trên cùng đường chạy”. Engine CPU (test) vẫn dùng bản Python.

---

## 5. Tối ưu kernel: bốn bước, có số (B = 1, V = 151 936, µs gồm `.tolist()`)

| Bước | temp 0,8 | top-k 50 | top-p 0,9 | Chẩn đoán |
|---|---|---|---|---|
| Bản đầu (histogram u64 chung, mỗi luồng một đoạn liền ở bước rút) | 205 | 2 832 | 2 784 | — |
| + gộp theo đoạn chạy trong luồng, warp sở hữu đoạn khi rút | 218 | 2 249 | 2 308 | lượt đầu: mọi khoá cùng byte cao → 1 024 luồng atomic vào MỘT ngăn |
| + 8 bản sao histogram (warp w dùng bản w % 8) | 220 | 797 | 743 | ncu: 59% stall chờ MIO (atomic shared), L1 bận 85% trên một SM |
| + nạp float4 | 205 | 731 | 782 | **âm/không đổi**: không phải độ trễ nạp |
| + khối lượng u32 (2³¹) thay vì đổi float → u64 | **113** | 637 | 665 | `F2I.U64` nhiều lệnh, 151 936 lần mỗi lượt trên một SM |
| + đếm bằng atomic u32; khối lượng = hai atomic u32 có nhớ | 131* | **243** | **310** | atomicAdd u64 trên shared của sm_75 là vòng CAS |

\* dao động giữa các lượt (109–131 µs). So với Python từng hàng (`results/sampling.json`): B = 1 nhanh 1,4–1,9×; B = 8 nhanh 4,6–9,9×; B = 32 nhanh 6,9–12,7× (top-p 0,9: 13,7 ms → **1,08 ms**).

Đặt lên roofline: một hàng là 608 KB logits; ở B = 1 chỉ có MỘT block → một SM trong 14 → trần thực tế là băng thông một SM (~25–40 GB/s), không phải 188,5 GB/s. Kernel B = 1 temperature (3 lượt = 1,8 MB) ở 113 µs ≈ 16 GB/s — vẫn chặn bởi lệnh/độ trễ của một SM. Muốn nhanh hơn ở B nhỏ: chia một hàng cho nhiều block (bài tập 3).

---

## 6. Trong engine; pinned memory; stream

### Kiểm chứng (`uv run python -m bench.bench_sampling`, decode ctx 200, CUDA Graph, temperature 0,8 / top_p 0,9)

| | B = 1 | B = 16 |
|---|---|---|
| Sampling Python | 6,68 ms | 27,29 ms |
| Sampling GPU | **6,51 ms (−2,5%)** | **22,14 ms (−19%)** |

### Pinned vs pageable
H2D 5 mảng tham số + D2H B token: pageable 33,5 µs, pinned 30,4 µs (B = 1). Khác biệt 3 µs/bước vì mảng rất nhỏ (driver chép pageable qua vùng đệm trung gian — chi phí cố định nhỏ). Pinned giữ lại trong `GPUSampler` vì là điều kiện để D2H thật sự bất đồng bộ (cần cho lập lịch bất đồng bộ). **Âm:** chuyển đầu vào CUDA Graph (ids, pos, slot, block table) sang bộ đệm pinned không đổi số sync (14 → 14) và không đo được khác biệt → đã gỡ.

### Stream / chồng chép kết quả với bước kế — NOT DONE ở khối này
Đã có đủ mảnh (token trên GPU, D2H pinned, event), nhưng chồng thật cần **lập lịch bất đồng bộ**: phát bước n+1 dùng token GPU của bước n trước khi CPU đọc nó. Đánh đổi: chuỗi kết thúc ở bước n vẫn chạy thừa một bước. Lợi ích tối đa bằng thời gian CPU mỗi bước (đo ở khối 17 trước khi làm — bẫy “tối ưu CPU khi GPU mới là cổ chai”). Race cần tránh khi làm: bộ đệm pinned của bước n bị ghi đè khi bước n+1 chuẩn bị — cần hai bộ đệm luân phiên + event riêng.

## 7. Bẫy đã gặp thật

1. **Atomic dồn vào một ngăn**: lượt radix đầu tiên gần như mọi logit có cùng byte cao.
2. **`__syncthreads()` trong nhánh `if (threadIdx.x < 256)`**: viết nhầm khi gộp bản sao histogram → 4 test sai ngay (barrier phân kỳ là hành vi không xác định). Đưa ra ngoài nhánh.
3. **Chỉ số bản sao u32 vs u64**: bản r bắt đầu ở phần tử u64 thứ 256r = u32 thứ 512r.
4. **Test rút 20 000 mẫu × V = 151 936** cần 12 GB logits → OOM; rút theo lô ≤ 256 MiB, offset nối tiếp.
5. **nsys dưới sudo**: `HF_HOME` của root không đọc được token → `sudo env HF_HOME=$HOME/.cache/huggingface HF_HUB_OFFLINE=1 ...`; sau đó `sudo chown -R $USER build results`.
7. **Seed mặc định đoán được (rà soát bảo mật)**: bản đầu rút seed cho request không có seed từ `torch.Generator().manual_seed(0x5EED)` → sau mỗi lần khởi động lại server, request thứ i luôn nhận cùng seed → đầu ra lấy mẫu của mọi người dùng phát lại được. Sửa: `secrets.randbits(62)`; seed tường minh vẫn tái lập (`test_unseeded_requests_get_unpredictable_seeds`).
6. Hai lượt đo chạy chồng trên một GPU (một lệnh nền chưa kết thúc) → số B = 1 nhảy 10×. Luôn kiểm `nvidia-smi --query-compute-apps` trước khi đo.

## 8. Bài tập cho bạn

1. **Viết lại radix select top-k không nhìn** (30 phút): `uv run pytest tests/test_sampling_gpu.py -k "distribution"`.
2. Chứng minh: gộp sự kiện không làm tăng KL; và vì sao giới hạn mất khối lượng là V·2⁻³¹.
3. Chia một hàng cho 8 block (histogram toàn cục, hai kernel hoặc cooperative groups) — B = 1 top-p xuống dưới 100 µs được không?
4. Làm lập lịch bất đồng bộ cho decode thuần (mục 6) với hai bộ đệm pinned luân phiên; đo `bench.step_time` B = 1 và B = 32.
5. Viết test KAT Philox với vector chuẩn của Random123 (counter = 0, key = 0).

## 9. Câu hỏi phỏng vấn

1. **Sampling có thể làm chậm decode thế nào?** — Mỗi chuỗi một sort 152 K + một sync; B = 16: 27,3 → 22,1 ms khi chuyển lên GPU.
2. **Top-k không sort?** — Radix select 4 lượt × 8 bit trên khoá giữ thứ tự của float.
3. **Top-p không sort?** — Radix select theo khối lượng tích luỹ.
4. **Vì sao dùng số nguyên điểm cố định?** — Tái lập từng bit: cộng nguyên có tính kết hợp, atomic float thì không.
5. **Philox vs curand_init/XORWOW?** — Không trạng thái, nhảy tới offset bất kỳ O(1) → token i phụ thuộc (seed, i).
6. **Pinned memory giúp gì, khi nào không giúp?** — DMA trực tiếp, cho phép bất đồng bộ thật; mảng vài byte thì chi phí cố định chiếm hết.
7. **Còn sync nào không bỏ được?** — Token của bước n: cần cho dừng/stream; bỏ bằng lập lịch bất đồng bộ trễ một bước.
