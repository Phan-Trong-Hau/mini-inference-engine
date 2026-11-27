// Vector add: kernel đầu tiên. Minh hoạ grid/block/thread, kiểm lỗi, đo bằng cudaEvent.
//   ../build/bench/vector_add [n]
//   compute-sanitizer ../build/bench/vector_add 1000003     (kiểm truy cập ngoài biên)
#include "../common.cuh"

// Mỗi luồng xử lý một phần tử. Chỉ số toàn cục = blockIdx.x * blockDim.x + threadIdx.x.
// Lệnh `if (i < n)` bắt buộc: số luồng = số block × 256 luôn ≥ n và thường > n.
__global__ void vector_add(const float* __restrict__ a, const float* __restrict__ b,
                           float* __restrict__ c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
#ifdef BUG_NO_BOUNDS  // cố ý bỏ kiểm biên để thấy compute-sanitizer bắt lỗi
  c[i] = a[i] + b[i];
#else
  if (i < n) c[i] = a[i] + b[i];
#endif
}

int main(int argc, char** argv) {
  int n = argc > 1 ? std::atoi(argv[1]) : (1 << 26);
  size_t bytes = size_t(n) * sizeof(float);
  std::vector<float> ha(n), hb(n), hc(n);
  for (int i = 0; i < n; ++i) ha[i] = float(i % 1000), hb[i] = 0.5f * float(i % 7);
  float *a, *b, *c;
  CUDA_CHECK(cudaMalloc(&a, bytes));
  CUDA_CHECK(cudaMalloc(&b, bytes));
  CUDA_CHECK(cudaMalloc(&c, bytes));
  CUDA_CHECK(cudaMemcpy(a, ha.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(b, hb.data(), bytes, cudaMemcpyHostToDevice));
  int threads = 256, blocks = (n + threads - 1) / threads;  // làm tròn lên
  vector_add<<<blocks, threads>>>(a, b, c, n);
  CUDA_CHECK_LAUNCH();
  CUDA_CHECK(cudaMemcpy(hc.data(), c, bytes, cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; ++i)
    if (hc[i] != ha[i] + hb[i]) {
      std::fprintf(stderr, "sai ở %d\n", i);
      return 1;
    }
  Stats s = time_ms([&] { vector_add<<<blocks, threads>>>(a, b, c, n); });
  double gbs = 3.0 * bytes / (s.median * 1e-3) / 1e9;  // đọc a, b; ghi c
  std::printf("{\"n\": %d, \"ms_median\": %.4f, \"ms_min\": %.4f, \"ms_max\": %.4f, "
              "\"GBps\": %.1f, \"correct\": true}\n", n, s.median, s.min, s.max, gbs);
  CUDA_CHECK(cudaFree(a));
  CUDA_CHECK(cudaFree(b));
  CUDA_CHECK(cudaFree(c));
  return 0;
}
