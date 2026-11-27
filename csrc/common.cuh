// Tiện ích dùng chung cho microbenchmark và kernel: kiểm lỗi CUDA, đo thời gian bằng cudaEvent.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>

// Mọi lời gọi CUDA runtime trả cudaError_t; bỏ qua lỗi là cách nhanh nhất để đo sai mà không biết.
// Trong PyTorch extension: ném ngoại lệ (Python nhận RuntimeError) thay vì exit() cả tiến trình.
#ifdef TORCH_EXTENSION_NAME
#include <stdexcept>
#include <string>
#define CUDA_CHECK(call)                                                              \
  do {                                                                                \
    cudaError_t err_ = (call);                                                        \
    if (err_ != cudaSuccess)                                                          \
      throw std::runtime_error(std::string("CUDA lỗi: ") + cudaGetErrorString(err_) + \
                               " (" #call ")");                                       \
  } while (0)
#else
#define CUDA_CHECK(call)                                                              \
  do {                                                                                \
    cudaError_t err_ = (call);                                                        \
    if (err_ != cudaSuccess) {                                                        \
      std::fprintf(stderr, "CUDA lỗi %s:%d: %s (%s)\n", __FILE__, __LINE__,          \
                   cudaGetErrorString(err_), #call);                                  \
      std::exit(1);                                                                   \
    }                                                                                 \
  } while (0)
#endif

// Kernel launch không trả lỗi trực tiếp: phải hỏi cudaGetLastError ngay sau <<<>>>.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

struct Stats {
  double median, min, max;
};

inline Stats summarize(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  double med = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  return {med, v.front(), v.back()};
}

// Đo f() bằng cudaEvent: khởi động ít nhất `warmup` lần VÀ ít nhất 1 s (GPU cần cỡ 1 s
// để tăng xung từ trạng thái nghỉ P8 — đo ngay sẽ thấp giả ~25%, xem guide khối 2), rồi `reps`
// lần, mỗi lần gọi f() `inner` lần liên tiếp để thời gian đủ lớn so với độ phân giải ~0,5 µs.
// Trả thời gian mỗi lần gọi f() (ms).
template <typename F>
Stats time_ms(F f, int reps = 7, int inner = 10, int warmup = 3) {
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  auto t_start = std::chrono::steady_clock::now();
  for (int i = 0;; ++i) {
    f();
    CUDA_CHECK(cudaDeviceSynchronize());
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (i + 1 >= warmup && el > 1.0) break;
  }
  std::vector<double> t;
  for (int r = 0; r < reps; ++r) {
    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < inner; ++i) f();
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    t.push_back(ms / inner);
  }
  CUDA_CHECK_LAUNCH();
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  return summarize(t);
}
