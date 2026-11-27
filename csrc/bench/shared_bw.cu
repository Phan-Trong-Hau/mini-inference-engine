// Băng thông shared memory và bank conflict.
// Shared memory có 32 bank, mỗi bank rộng 4 byte; từ 4 byte thứ k nằm ở bank k % 32.
// Một warp nạp 32 địa chỉ: nếu các địa chỉ rơi vào 32 bank khác nhau → 1 lượt;
// nếu s luồng cùng rơi vào một bank (khác địa chỉ) → s lượt nối tiếp (s-way conflict).
// Luồng t đọc phần tử (t * stride + i) % N: stride 1 → không xung đột; 2 → 2-way; 32 → 32-way.
//   ../build/bench/shared_bw
#include "../common.cuh"

constexpr int N = 8192;  // 32 KB float trong shared

__global__ void shared_read(int stride, int iters, float* out) {
  __shared__ float s[N];
  for (int i = threadIdx.x; i < N; i += blockDim.x) s[i] = float(i);
  __syncthreads();
  float acc = 0.f;
  unsigned base = threadIdx.x * stride;
#pragma unroll 8
  for (int i = 0; i < iters; ++i) acc += s[(base + i) & (N - 1)];  // chỉ số đổi theo i: không hoist được
  if (acc == -1.f) out[0] = acc;
}

int main() {
  int sm, clk;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
  CUDA_CHECK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));
  float* sink;
  CUDA_CHECK(cudaMalloc(&sink, 4));
  const int threads = 1024, blocks = sm * 2, iters = 1 << 14;
  std::printf("{\"rows\": [\n");
  int strides[] = {1, 2, 4, 8, 16, 32, 33};
  bool first = true;
  for (int st : strides) {
    Stats t = time_ms([&] { shared_read<<<blocks, threads>>>(st, iters, sink); }, 7, 3);
    double bytes = double(blocks) * threads * iters * 4;
    // byte mỗi chu kỳ mỗi SM: trần lý thuyết 32 bank × 4 B = 128 B/chu kỳ/SM
    double bpc = bytes / (t.median * 1e-3) / (sm * clk * 1e3);
    std::printf("%s  {\"stride\": %d, \"GBps_useful\": %.1f, \"ms\": [%.3f, %.3f, %.3f], "
                "\"bytes_per_clk_per_sm_at_max_clock\": %.1f}", first ? "" : ",\n", st,
                bytes / (t.median * 1e-3) / 1e9, t.median, t.min, t.max, bpc);
    first = false;
  }
  std::printf("\n], \"note\": \"stride 33 lẻ nên lại không xung đột (đệm +1 là mẹo kinh điển)\"}\n");
  return 0;
}
