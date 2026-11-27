// Đáp án bài 2: một block một hàng, 3 lượt (max, tổng exp, ghi), rút gọn block bằng shuffle.
#include "harness.cuh"

__device__ float block_reduce(float v, bool is_max) {
  __shared__ float ws[32];
  for (int o = 16; o > 0; o >>= 1) {
    float u = __shfl_xor_sync(0xffffffffu, v, o);
    v = is_max ? fmaxf(v, u) : v + u;
  }
  int lane = threadIdx.x % 32, w = threadIdx.x / 32, nw = blockDim.x / 32;
  __syncthreads();  // ws có thể còn đang được đọc từ lần gọi trước
  if (lane == 0) ws[w] = v;
  __syncthreads();
  v = lane < nw ? ws[lane] : (is_max ? -INFINITY : 0.f);
  for (int o = 16; o > 0; o >>= 1) {
    float u = __shfl_xor_sync(0xffffffffu, v, o);
    v = is_max ? fmaxf(v, u) : v + u;
  }
  return v;
}

__global__ void softmax_rows(const float* x, float* y, int rows, int cols) {
  const float* xr = x + (size_t)blockIdx.x * cols;
  float* yr = y + (size_t)blockIdx.x * cols;
  float m = -INFINITY;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, xr[c]);
  m = block_reduce(m, true);
  float s = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) s += __expf(xr[c] - m);
  s = block_reduce(s, false);
  float inv = 1.f / s;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = __expf(xr[c] - m) * inv;
}

void launch(const float* x, float* y, int rows, int cols) {
  softmax_rows<<<rows, cols >= 1024 ? 512 : 128>>>(x, y, rows, cols);
}

#include "main_02.inc"
