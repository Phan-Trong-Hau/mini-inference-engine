// FLOPS đỉnh fp32 (FFMA) và fp16 (HFMA2 trên half2) bằng chuỗi FMA dày đặc.
// Mỗi luồng giữ 8 bộ tích luỹ độc lập để che độ trễ ~4 chu kỳ của FMA (ILP), tất cả trong
// thanh ghi, không chạm bộ nhớ. 1 FMA = 2 FLOP; 1 HFMA2 = 2 phép FMA fp16 = 4 FLOP.
//   ../build/bench/flops
#include <cuda_fp16.h>

#include "../common.cuh"

constexpr int ACC = 8;

__global__ void fma_fp32(float a, float b, int iters, float* out) {
  float x[ACC];
#pragma unroll
  for (int k = 0; k < ACC; ++k) x[k] = threadIdx.x * 1e-3f + k;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int k = 0; k < ACC; ++k) x[k] = fmaf(x[k], a, b);
  }
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < ACC; ++k) s += x[k];
  if (s == -1.f) out[0] = s;  // chống xoá
}

__global__ void fma_fp16x2(__half2 a, __half2 b, int iters, float* out) {
  __half2 x[ACC];
#pragma unroll
  for (int k = 0; k < ACC; ++k) x[k] = __floats2half2_rn(threadIdx.x * 1e-3f, k * 1e-2f);
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int k = 0; k < ACC; ++k) x[k] = __hfma2(x[k], a, b);
  }
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < ACC; ++k) s += __low2float(x[k]) + __high2float(x[k]);
  if (s == -1.f) out[0] = s;
}

int main() {
  int sm, clk;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));
  float* sink;
  CUDA_CHECK(cudaMalloc(&sink, 4));
  const int threads = 256, blocks = sm * 8, iters = 1 << 15;
  double n = double(blocks) * threads * iters * ACC;
  Stats f32 = time_ms([&] { fma_fp32<<<blocks, threads>>>(0.9999f, 1e-4f, iters, sink); }, 7, 3);
  __half2 a = __floats2half2_rn(0.999f, 0.999f), b = __floats2half2_rn(1e-3f, 1e-3f);
  Stats f16 = time_ms([&] { fma_fp16x2<<<blocks, threads>>>(a, b, iters, sink); }, 7, 3);
  // trần lý thuyết ở xung tối đa báo cáo: 64 lõi FP32/SM × 2 FLOP × xung
  double peak32 = 64.0 * 2 * sm * clk * 1e3 / 1e9;
  std::printf("{\"fp32_GFLOPS\": [%.0f, %.0f, %.0f], \"fp16x2_GFLOPS\": [%.0f, %.0f, %.0f], "
              "\"fp32_theory_at_sm_clock_max_GFLOPS\": %.0f, \"sm_clock_max_khz\": %d, "
              "\"note\": \"[median, min, max]\"}\n",
              2 * n / f32.median / 1e6, 2 * n / f32.max / 1e6, 2 * n / f32.min / 1e6,
              4 * n / f16.median / 1e6, 4 * n / f16.max / 1e6, 4 * n / f16.min / 1e6, peak32, clk);
  return 0;
}
