// Khung chấm cho bài luyện bấm giờ (khối 24). Bạn chỉ sửa phần TODO trong file bài;
// file này sinh dữ liệu, gọi kernel của bạn, so với tham chiếu CPU, in thời gian + băng thông.
#pragma once
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                         \
  do {                                                                                \
    cudaError_t e_ = (x);                                                             \
    if (e_ != cudaSuccess) {                                                          \
      std::printf("CUDA lỗi %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(2);                                                                   \
    }                                                                                 \
  } while (0)

inline std::vector<float> rand_vec(size_t n, unsigned seed, float scale = 1.f) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) {
    seed = seed * 1664525u + 1013904223u;
    v[i] = (((seed >> 8) & 0xffff) / 65536.f - 0.5f) * 2.f * scale;
  }
  return v;
}

template <class F>
float time_ms(F f, int reps = 20) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  f();
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<float> t;
  for (int i = 0; i < reps; ++i) {
    CK(cudaEventRecord(a));
    f();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

// Trả 0 nếu mọi phần tử trong dung sai; in phần tử sai đầu tiên.
inline int check(const std::vector<float>& got, const std::vector<float>& ref, float atol,
                 float rtol, const char* name) {
  int bad = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    float e = std::fabs(got[i] - ref[i]);
    if (!(e <= atol + rtol * std::fabs(ref[i]))) {
      if (bad == 0) std::printf("%s SAI ở %zu: được %g, cần %g\n", name, i, got[i], ref[i]);
      ++bad;
    }
  }
  std::printf("%s: %s (%d/%zu sai)\n", name, bad ? "SAI" : "ĐÚNG", bad, ref.size());
  return bad ? 1 : 0;
}
