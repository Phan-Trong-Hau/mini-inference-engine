# ADR-0001: CUDA Toolkit 13.2 từ apt repo chính thức của NVIDIA

Ngày: 2026-11-27. Trạng thái: đã áp dụng.

## Bối cảnh
- PyTorch đang dùng: 2.15.0+cu132 (`torch.version.cuda = 13.2`). Extension biên dịch bằng nvcc phải cùng major (13) với runtime của torch, tốt nhất cùng minor.
- Driver đã cài: 595.104.02 (hỗ trợ CUDA 13.2). Không được nâng/thay driver.
- GPU: GTX 1650, Turing sm_75. CUDA 13 bỏ hỗ trợ Maxwell/Pascal/Volta nhưng **vẫn hỗ trợ sm_75**.

## Quyết định
1. Thêm repo `https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/` bằng gói `cuda-keyring_1.1-1_all.deb`.
2. Cài **`cuda-toolkit-13-2`** (13.2.2-1), khớp đúng 13.2 của torch. Repo có tới 13.5 nhưng chọn 13.2 để tránh lệch minor giữa nvcc và runtime của torch.
3. **Không** cài metapackage `cuda` hay `cuda-drivers` (chúng kéo driver mới). Đã chạy `apt-get install -s` trước: trong 74 gói chỉ có `cuda-driver-dev-13-2` (header + stub `libcuda.so` để link, không phải driver).
4. Toolkit nằm ở `/usr/local/cuda-13.2`; không sửa PATH hệ thống. Makefile và `torch.utils.cpp_extension` trỏ thẳng `CUDA_HOME=/usr/local/cuda-13.2`.

## Kiểm chứng (2026-11-27)
```
/usr/local/cuda-13.2/bin/nvcc --version   → release 13.2, V13.2.86
/usr/local/cuda-13.2/bin/ncu --version    → 2026.1.1.0
/usr/local/cuda-13.2/bin/nsys --version   → 2025.6.3.541
nvidia-smi                                 → driver 595.104.02 (không đổi)
```

## Hệ quả
- **Nsight Compute cần quyền root**: `RmProfilingAdminOnly: 1` trong `/proc/driver/nvidia/params`, chạy `ncu` thường báo `ERR_NVGPUCTRPERM`. Cách dùng trong dự án: `sudo /usr/local/cuda-13.2/bin/ncu ...`. (Cách khác: đặt `options nvidia NVreg_RestrictProfilingToAdminUsers=0` trong modprobe.d rồi khởi động lại — không làm, vì đụng cấu hình driver.)
- `cudaDeviceProp::clockRate` đã bị bỏ trong CUDA 13: dùng `cudaDeviceGetAttribute(cudaDevAttrClockRate)`. Giá trị này (1515 MHz) là xung danh định; xung boost thật đo bằng nvidia-smi là 1785 MHz.
