# Khối 17 (tuần 35–36): Allocator và chi phí host

> Mục tiêu khối: hiểu vì sao `cudaMalloc` đắt và allocator cache làm gì; đo CPU tốn bao nhiêu mỗi bước decode và chuyển phần nóng sang C++. Nghiệm thu: thời gian CPU mỗi bước giảm, GPU bận hơn — **đạt nhưng nhỏ**, và bài học chính của khối là **bẫy: tối ưu CPU khi GPU mới là cổ chai**: đo đúng thì GPU đã bận 96–98%.

## 0. Đã xây gì

| File | Vai trò |
|---|---|
| `csrc/host/size_pool.cu` | Allocator pool theo lớp cỡ (luỹ thừa 2 từ 512 B) + microbenchmark so với `cudaMalloc/cudaFree`, `cudaMallocAsync` → `build/bench/alloc` (`make -C csrc alloc`) |
| `csrc/host/decode_inputs.cpp` | `fill_decode_inputs`: dựng ids/pos/slot/block table/ctx của graph decode, ghi thẳng vào bộ đệm pinned (extension C++ CPU thuần, `ops.host()`) |
| `engine/graphs.py` | bộ đệm pinned mỗi graph; nhánh `host_cpp` (`EngineConfig.host_cpp`, mặc định bật) |
| `bench/host_overhead.py` | wall vs thời gian GPU của graph, từng pha CPU → `results/host_overhead-*.json` |
| `tests/test_host.py` | C++ = Python (cả hàng đệm, cắt block table), báo lỗi khi block table thiếu; engine C++/Python cùng token |

---

## 1. Vì sao cudaMalloc đắt, allocator cache làm gì

### Hình dung
Xin phòng ở khách sạn qua lễ tân (driver): mỗi lần phải xếp hàng, ghi sổ, và khi trả phòng lễ tân **đợi mọi khách trong toà ra hết** mới nhận lại chìa (cudaFree đồng bộ cả thiết bị). Allocator cache: thuê sẵn vài phòng, tự giữ chìa, cho người sau dùng lại.

### Cơ chế
- `cudaMalloc`: vào driver, cập nhật bảng trang GPU (ánh xạ vùng nhớ ảo), có thể ngầm đồng bộ. `cudaFree`: **đồng bộ thiết bị** — phải chắc không kernel nào còn đọc vùng đó.
- PyTorch (`c10/cuda/CUDACachingAllocator.cpp`, đọc để học): giữ block đã free theo stream; pool nhỏ (≤ 1 MiB, làm tròn 512 B) và lớn; **tách** block lớn thành phần nhỏ và **ghép** lại khi free; `empty_cache()` trả về driver. Đó là lý do khối 14 phải gọi `empty_cache()` — bộ nhớ “đã free” vẫn bị giữ, `mem_get_info` không thấy.
- `size_pool.cu` `SizePool`: lớp cỡ luỹ thừa 2; free = đẩy vào danh sách tự do (không cudaFree). Đúng khi mọi kernel cùng một stream: thứ tự stream bảo đảm kernel dùng lại vùng nhớ chỉ chạy sau kernel cũ.
- `cudaMallocAsync/cudaFreeAsync`: pool có sẵn của driver (CUDA ≥ 11.2), có thứ tự theo stream.

### Kiểm chứng (`make -C csrc alloc && build/bench/alloc` → `results/alloc.json`; 4 000 yêu cầu log-uniform 4 KiB – 32 MiB, 8 vùng sống cùng lúc, mỗi lần kèm một kernel nhỏ)

| | µs mỗi alloc + free |
|---|---|
| cudaMalloc / cudaFree | **70,5** |
| cudaMallocAsync / cudaFreeAsync | 7,3 |
| SizePool (nguội / ấm) | 1,9 / **1,5** (≈ chi phí launch kernel đi kèm) |

Giá của pool: 55 lần cudaMalloc thật, 7 945 lần dùng lại; **giữ 305 MiB** trong khi đỉnh đang dùng 128,3 MiB (58% — phần làm tròn luỹ thừa 2 cộng block nằm chờ ở lớp khác). Trên GPU 4 GB, đây là lý do allocator thật phải tách/ghép block và có `empty_cache`.

### Vì sao không cắm SizePool vào engine
Engine không gọi `cudaMalloc` trong vòng nóng: workspace của kernel cấp qua `torch::empty` → caching allocator của PyTorch (đã dùng lại), và bước decode chạy trong CUDA Graph với pool riêng. Thay bằng SizePool không bớt được gì — chỉ thêm một bộ quản lý bộ nhớ thứ hai tranh VRAM.

---

## 2. Đo chi phí host — và bẫy đo

### Cơ chế (`bench/host_overhead.py`)
Bước decode đồng bộ: CPU lập lịch → dựng đầu vào → phát graph → chờ token → xử lý. GPU rảnh trong phần CPU trước/sau. Đo: wall của `eng.step()`; GPU của **đúng graph đó** (phát lại 20 lần liên tiếp, cudaEvent); host lộ ra = wall − GPU; từng pha CPU bằng bọc hàm.

### Bẫy đã gặp: đo nhầm việc ghi graph thành chi phí host
Lần đầu: B = 32 “host lộ ra 2,06 ms”, `graphs.run` 2,34 ms. Đo riêng `run` ngoài engine: 0,27 ms. Chênh lệch: vùng đo đi từ ngữ cảnh 200 lên 270, **vượt bucket 256** → engine ghi một CUDA Graph mới (~100 ms) giữa chừng, chia cho 60 bước = 1,6 ms/bước. Sửa: ngữ cảnh 300 → 380 (trong bucket 512). Nếu đã “tối ưu” theo số sai, ta sẽ viết C++ cho một vấn đề không tồn tại.

### Số đúng (`--no-host-cpp`, fp16, ctx 300)

| B | wall | GPU (graph) | host lộ ra | GPU bận |
|---|---|---|---|---|
| 1 | 6,30 ms | 6,17 | 0,13 | 97,9% |
| 8 | 11,04 | 10,72 | 0,32 | 97,1% |
| 32 | 43,25 | 42,49 | 0,76 | 98,2% |

py-spy (`uvx py-spy record -f raw -r 500 -- .venv/bin/python -m bench.host_overhead --batches 32`): **71,6%** mẫu nằm trong `_sample_all` — tức đang **chờ GPU** trong `.tolist()`; `CUDAGraph.replay` 8,4%. GPU là cổ chai; trần lợi ích của mọi tối ưu host ≤ 2%.

---

## 3. Dựng đầu vào bằng C++

### Cơ chế (`csrc/host/decode_inputs.cpp`)
Bản Python: 3 list comprehension + `torch.tensor` (ids, pos, slot), `torch.full` block table rồi một `torch.tensor` + gán lát **mỗi chuỗi**, 5 lần copy từ bộ nhớ pageable. Bản C++: một lời gọi nhận list Python (pybind chuyển sang `std::vector`), ghi bằng con trỏ thô vào 5 tensor **pinned** của graph, Python phát 5 lần chép H2D bất đồng bộ. An toàn khi ghi đè bộ đệm pinned bước sau: mỗi bước đồng bộ lấy token trước khi bước kế bắt đầu.

### Kiểm chứng

| | `run` (CPU) | host lộ ra | wall | GPU bận |
|---|---|---|---|---|
| B = 1 Python (3 lượt) | 0,19–0,22 ms | 0,21–0,26 | 6,39–6,43 | |
| B = 1 C++ (3 lượt) | **0,13–0,16** | 0,15–0,19 | **6,33–6,36 (−1%)** | |
| B = 32 Python | 0,86 | 0,76 | 43,25 | 98,2% |
| B = 32 C++ | **0,34** | **0,15** | 43,14 | **99,6%** |
| INT4 B = 32 Python → C++ | 0,87 → 0,35 | 0,93 → 0,30 | 42,99 → 42,45 | 97,8 → 99,3% |

Nghiệm thu “CPU mỗi bước giảm, GPU bận hơn”: đạt. Tác động lên tốc độ: ≤ 1%, đúng như trần đã đo ở mục 2.

### Vì sao không làm đơn giản hơn / vì sao không làm nhiều hơn
- **Chồng chuẩn bị bước kế với GPU** (tuần 36 buổi 3): cần lập lịch bất đồng bộ (khối 15 mục 6). Trần lợi ích = host lộ ra ≤ 0,76 ms trên 43 ms (1,8%) → **không làm**: phức tạp hơn nhiều so với lợi ích, và chuỗi kết thúc phải chạy thừa một bước. Sẽ đáng khi GPU nhanh hơn nhiều (model nhỏ hơn / GPU lớn hơn) và host thành ≥ 10%.
- Dựng toàn bộ `AttnMeta` của bước prefill bằng C++: bước prefill dài hàng chục–trăm ms trên GPU, Python ~0,1 ms — không đáng.

## 4. Đặt lên roofline
Bước decode B = 1 6,17 ms GPU cho 988 MB → 83% trần DRAM (khối 11); host chỉ thêm 2%. Muốn nhanh hơn phải giảm **byte** (lượng tử, khối 14: INT4 2,79 ms GPU) hoặc tăng **tái dùng** (batch), không phải giảm Python.

## 5. Bẫy đã gặp thật
1. Ghi graph giữa vùng đo bị tính là chi phí host (mục 2).
2. Trung vị wall − trung bình từng pha cho “phần còn lại” âm: phải dùng cùng một thống kê.
3. Công cụ chọn nhầm graph (bucket B = 32 cho mọi B) → “GPU bận 620%”. Chọn theo `(bucket(B), bucket(ctx))`.
4. py-spy cần chạy chương trình làm con (`py-spy record -- python ...`) để không cần sudo/ptrace.

## 6. Bài tập cho bạn
1. **Viết lại `SizePool` không nhìn** (20 phút) rồi thêm tách block lớn (best-fit) — đo lại phân mảnh: `make -C csrc alloc && build/bench/alloc`.
2. Đọc `CUDACachingAllocator.cpp`: tìm chỗ làm tròn 512 B, ngưỡng 1 MiB, và chỗ block gắn với stream (`recordStream`).
3. Gộp 5 lần chép H2D thành 1 (một bộ đệm pinned liền, tensor tĩnh là view). Đo `run` B = 32.
4. Viết bản lập lịch bất đồng bộ cho model INT4 0.5B (GPU 2,79 ms, host ~0,2 ms = 7%): đo thật xem được bao nhiêu.

## 7. Câu hỏi phỏng vấn
1. **Vì sao cudaFree chậm?** — Đồng bộ thiết bị; 70 µs/lần so với 1,5 µs dùng lại từ pool.
2. **Caching allocator của PyTorch giữ bộ nhớ thế nào, hệ quả?** — Block đã free vẫn giữ; `memory_reserved` ≫ `allocated`; `empty_cache`.
3. **Làm sao biết decode bị chặn bởi CPU hay GPU?** — wall vs GPU time (event), py-spy: thời gian chờ trong sync = GPU-bound.
4. **Pinned memory cần cho gì?** — DMA trực tiếp, chép bất đồng bộ thật; bộ đệm phải sống đến khi chép xong.
5. **Khi nào đáng viết C++ cho host?** — Khi host lộ ra là phần đáng kể của bước (đo trước); ở đây 2% → lợi 1%.
6. **Lập lịch bất đồng bộ là gì, cái giá?** — Phát bước n+1 trước khi CPU đọc token bước n; chạy thừa một bước cho chuỗi vừa dừng, phức tạp quản lý bộ đệm.
