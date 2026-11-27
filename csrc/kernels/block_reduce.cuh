// Phép rút gọn trong warp/block dùng chung cho rmsnorm, softmax.
#pragma once
#include <cuda_fp16.h>
#include <math.h>

namespace kr {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;  // __shfl_xor: MỌI lane đều có tổng (khác __shfl_down chỉ lane 0)
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Kết quả trả cho MỌI luồng của block. `scratch` cần ≥ 32 float shared.
// Gọi hai lần liên tiếp với cùng scratch cần __syncthreads ở giữa (đã có ở cuối hàm).
template <bool IS_MAX>
__device__ __forceinline__ float block_reduce(float v, float* scratch) {
  unsigned lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  v = IS_MAX ? warp_max(v) : warp_sum(v);
  if (lane == 0) scratch[wid] = v;
  __syncthreads();
  float id = IS_MAX ? -INFINITY : 0.f;
  v = lane < nw ? scratch[lane] : id;
  v = IS_MAX ? warp_max(v) : warp_sum(v);
  __syncthreads();  // cho phép dùng lại scratch ngay sau
  return v;
}

// Chuyển kiểu đọc/ghi: float ↔ float, __half ↔ float.
__device__ __forceinline__ float to_f(float x) { return x; }
__device__ __forceinline__ float to_f(__half x) { return __half2float(x); }
template <typename T> __device__ __forceinline__ T from_f(float x);
template <> __device__ __forceinline__ float from_f<float>(float x) { return x; }
template <> __device__ __forceinline__ __half from_f<__half>(float x) { return __float2half_rn(x); }

// Gói VEC phần tử kiểu T đọc bằng một lệnh (VEC = 16 / sizeof(T) → 16 byte).
// alignas phải bằng ĐÚNG kích thước gói: viết cứng alignas(16) làm Pack<half, 1> chiếm 16 byte
// và bước nhảy `p[i]` sai 8 lần (lỗi thật đã gặp, xem guide khối 4).
template <typename T, int VEC>
struct alignas(sizeof(T) * VEC) Pack {
  T v[VEC];
};

}  // namespace kr
