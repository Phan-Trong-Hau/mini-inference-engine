# Ghi chú: GPU từ bên trong (GTX 1650, Turing sm_75)

Nộp của khối 2, tuần 3. Số liệu: `build/bench/device_query` (sau `make -C csrc`).

## 1. Máy này có gì (đo bằng deviceQuery tự viết, `csrc/bench/device_query.cu`)

| Thông số | Giá trị | Ghi chú |
|---|---|---|
| Tên / CC | GeForce GTX 1650 / 7.5 | Turing TU117, bản **14 SM** |
| SM | 14 | mỗi SM 64 lõi FP32 → 896 lõi |
| Xung SM | 1515 MHz (danh định, CUDA attr) / **1785 MHz** (boost thật, nvidia-smi) | |
| Bộ nhớ | 3,63 GiB khả dụng (4 GB), bus 128 bit, xung 6001 MHz | **GDDR6** (GDDR5 sẽ báo ~4001 MHz) |
| Băng thông lý thuyết | 2 × 6001 MHz × 128 bit / 8 = **192 GB/s** | |
| L2 | 1 MiB | |
| Shared / SM | 64 KiB (chung với L1; mặc định 1 block ≤ 48 KiB, opt-in 64 KiB) | |
| Thanh ghi / SM | 65 536 × 32 bit | |
| Luồng tối đa / SM | 1024 (= 32 warp) | |
| Block tối đa / SM | 16 | |

## 2. Mô hình lập trình

- **Grid → block → thread.** Kernel launch `k<<<blocks, threads>>>` tạo một grid gồm `blocks` block, mỗi block `threads` luồng. Mỗi block được giao trọn cho **một** SM và ở đó tới khi xong; các block không có thứ tự đảm bảo và không đồng bộ được với nhau (trừ khi kết thúc kernel).
- **Warp = 32 luồng liên tiếp của một block**, đơn vị lập lịch thật. Mỗi SM Turing có 4 warp scheduler; mỗi chu kỳ mỗi scheduler chọn một warp **sẵn sàng** và phát **một lệnh** cho cả 32 luồng (SIMT). Vì vậy 32 luồng “chạy cùng lệnh”: chúng dùng chung bộ đếm lệnh khi không phân nhánh. Rẽ nhánh khác nhau trong một warp (divergence) → cả hai nhánh chạy nối tiếp, luồng không thuộc nhánh bị che (mask).
- **Che độ trễ bằng nhiều warp.** Nạp DRAM mất ~460 chu kỳ (đo ở tuần 4). Trong lúc warp A chờ, scheduler phát lệnh của warp B, C… Muốn bão hoà băng thông cần đủ nhiều lệnh nạp “đang bay” (Little's law: byte đang bay = băng thông × độ trễ = 188 GB/s × 460/1,785 GHz ≈ 48 KB trên toàn GPU, ≈ 3,5 KB mỗi SM).
- **Occupancy** = số warp đang cư trú / 32. Bị giới hạn bởi thanh ghi (65 536 / SM), shared (64 KiB / SM), số block (16 / SM).

## 3. Kiểm lỗi
- `CUDA_CHECK(call)` (`csrc/common.cuh`) cho mọi API. Kernel launch không trả lỗi: phải `cudaGetLastError()` ngay sau `<<<>>>`; lỗi khi chạy (truy cập sai) chỉ lộ ra ở lần đồng bộ tiếp theo.
- `compute-sanitizer` bắt truy cập ngoài biên. Thử thật: build vector_add với `-DBUG_NO_BOUNDS` (bỏ `if (i < n)`), n = 1 000 003 → sanitizer báo `Invalid __global__ read of size 4 bytes at vector_add+0x70`. Bản đúng: `ERROR SUMMARY: 0 errors`.

## 4. PTX và SASS của vector add

PTX (ảo, `nvcc -ptx`): `mad.lo.s32 %r1, %ctaid.x, %ntid.x, %tid.x` (chỉ số toàn cục) → `setp.ge.s32` + `@%p1 bra` (kiểm biên) → `mul.wide.s32 … 4` (×4 byte) → `ld.global.nc.f32` ×2 → `add.f32` → `st.global.f32`.

SASS (máy thật, `cuobjdump -sass build/bench/vector_add`):
```
S2R R6, SR_CTAID.X                 ; đọc blockIdx.x từ thanh ghi đặc biệt
S2R R3, SR_TID.X                   ; threadIdx.x
IMAD R6, R6, c[0x0][0x0], R3       ; i = blockIdx.x*blockDim.x + threadIdx.x (blockDim ở constant bank)
ISETP.GE.AND P0, PT, R6, c[0x0][0x178], PT ; P0 = (i >= n)
@P0 EXIT                           ; luồng thừa thoát
IMAD.WIDE R4, R6, R7(=4), c[0x0][0x168]    ; địa chỉ &b[i] (64 bit)
IMAD.WIDE R2, R6, R7, c[0x0][0x160]        ; &a[i]
LDG.E.CONSTANT.SYS R4, [R4]        ; nạp global, qua đường read-only (nhờ const __restrict__)
LDG.E.CONSTANT.SYS R3, [R2]
IMAD.WIDE R6, R6, R7, c[0x0][0x170]        ; &c[i]
FADD R9, R4, R3
STG.E.SYS [R6], R9                 ; ghi global
EXIT
```
Nhận xét: 2 lệnh nạp, 1 lệnh ghi, 1 phép cộng → cường độ số học 1 FLOP / 12 byte. Tham số kernel nằm ở constant bank `c[0x0][0x160..0x178]`. `.CONSTANT` xuất hiện vì `const float* __restrict__`: trình biên dịch biết dữ liệu không bị ghi trong kernel nên dùng đường cache chỉ-đọc.

## 5. Đo thời gian đúng cách
`time_ms` trong `csrc/common.cuh`: cudaEvent quanh `inner` lần gọi, 7 lần lặp, trung vị + [min, max], **khởi động ≥1 s**. Lý do 1 s: xem bẫy “xung chưa lên” trong guide khối 2.
