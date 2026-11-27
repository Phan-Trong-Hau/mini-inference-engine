// Đáp án bài 1: grid-stride float4 + warp shuffle + shared, một atomicAdd mỗi block.
#include "harness.cuh"

__global__ void reduce_sum(const float* x, int n, float* out) {
  float s = 0.f;
  int tid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  int n4 = n / 4;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int i = tid; i < n4; i += stride) {
    float4 v = x4[i];
    s += (v.x + v.y) + (v.z + v.w);
  }
  for (int i = n4 * 4 + tid; i < n; i += stride) s += x[i];  // đuôi
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  __shared__ float ws[32];
  int lane = threadIdx.x % 32, w = threadIdx.x / 32;
  if (lane == 0) ws[w] = s;
  __syncthreads();
  if (w == 0) {
    s = lane < blockDim.x / 32 ? ws[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) atomicAdd(out, s);
  }
}

void launch(const float* x, int n, float* out) {
  int sm;
  cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0);
  reduce_sum<<<sm * 8, 256>>>(x, n, out);
}

#include "main_01.inc"
