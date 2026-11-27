// Đáp án bài 3: một warp một hàng, nạp 8 half (16 byte) khi K % 8 == 0, ngược lại từng half.
#include "harness.cuh"

__global__ void gemv(const half* W, const half* x, float* y, int N, int K) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= N) return;
  const half* w = W + (size_t)row * K;
  float s = 0.f;
  if (K % 8 == 0) {
    for (int k = lane * 8; k < K; k += 256) {
      int4 wv = *reinterpret_cast<const int4*>(w + k), xv = *reinterpret_cast<const int4*>(x + k);
      const half2* wh = reinterpret_cast<const half2*>(&wv);
      const half2* xh = reinterpret_cast<const half2*>(&xv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 a = __half22float2(wh[j]), b = __half22float2(xh[j]);
        s += a.x * b.x + a.y * b.y;
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) s += __half2float(w[k]) * __half2float(x[k]);
  }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  if (lane == 0) y[row] = s;
}

void launch(const half* W, const half* x, float* y, int N, int K) {
  gemv<<<(N + 3) / 4, 128>>>(W, x, y, N, K);
}

#include "main_03.inc"
