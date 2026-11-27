// Allocator đơn giản kiểu "pool theo cỡ" cho workspace kernel (khối 17, tuần 35).
//
// Vì sao cudaMalloc đắt: mỗi lần gọi đi vào driver (khoá toàn cục, cập nhật bảng trang của GPU,
// có thể đồng bộ thiết bị); cudaFree còn ĐỒNG BỘ cả thiết bị (chờ mọi kernel xong) để chắc vùng
// nhớ không còn ai dùng. Trong vòng decode vài ms, một cặp malloc/free trăm µs là thảm hoạ.
//
// Cách PyTorch làm (c10/cuda/CUDACachingAllocator.cpp — đọc để học): giữ lại block đã free,
// tách/ghép block lớn, phân biệt pool nhỏ (≤ 1 MiB, làm tròn 512 B) và lớn, gắn block với stream.
// Ở đây bản tối giản để hiểu cái giá và lợi:
//   - lớp cỡ = luỹ thừa 2 từ 512 B; mỗi lớp một danh sách tự do (LIFO);
//   - alloc: làm tròn lên lớp, lấy từ danh sách, rỗng thì cudaMalloc;
//   - free: trả vào danh sách (KHÔNG cudaFree, KHÔNG đồng bộ) — đúng khi mọi kernel chạy trên MỘT
//     stream (thứ tự stream bảo đảm kernel sau dùng lại vùng nhớ chỉ chạy sau kernel trước);
//   - phân mảnh nội bộ = 1 − byte xin / byte giữ (làm tròn luỹ thừa 2 tốn tới ~50%).
//
// Microbenchmark: build/bench/alloc  (make -C csrc alloc)
//   so sánh cudaMalloc/cudaFree, cudaMallocAsync/cudaFreeAsync (pool có sẵn của CUDA ≥ 11.2)
//   và SizePool trên cùng chuỗi yêu cầu ngẫu nhiên cỡ workspace (4 KiB – 32 MiB).
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#define CK(x)                                                                    \
  do {                                                                           \
    cudaError_t e = (x);                                                         \
    if (e != cudaSuccess) {                                                      \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

class SizePool {
 public:
  static constexpr int kMinShift = 9;  // 512 B
  static constexpr int kClasses = 40;

  void* alloc(size_t n, size_t* cls_bytes = nullptr) {
    int c = cls(n);
    size_t sz = size_t(1) << (c + kMinShift);
    requested_ += n;
    in_use_ += sz;
    if (cls_bytes) *cls_bytes = sz;
    auto& fl = free_[c];
    if (!fl.empty()) {
      void* p = fl.back();
      fl.pop_back();
      ++hits_;
      return p;
    }
    void* p = nullptr;
    CK(cudaMalloc(&p, sz));
    reserved_ += sz;
    ++misses_;
    return p;
  }
  void free(void* p, size_t n) {
    int c = cls(n);
    requested_ -= n;
    in_use_ -= size_t(1) << (c + kMinShift);
    free_[c].push_back(p);  // không cudaFree: giữ lại để dùng lại
  }
  void release() {  // trả hết về driver (cuối chương trình / khi thiếu bộ nhớ)
    for (auto& fl : free_) {
      for (void* p : fl) CK(cudaFree(p));
      fl.clear();
    }
    reserved_ = 0;
  }
  size_t reserved() const { return reserved_; }
  size_t requested() const { return requested_; }
  size_t in_use() const { return in_use_; }
  long hits() const { return hits_; }
  long misses() const { return misses_; }

 private:
  static int cls(size_t n) {
    int c = 0;
    while ((size_t(1) << (c + kMinShift)) < n) ++c;
    return c;
  }
  std::vector<void*> free_[kClasses];
  size_t reserved_ = 0, requested_ = 0, in_use_ = 0;
  long hits_ = 0, misses_ = 0;
};

__global__ void touch(char* p, size_t n) {  // kernel giả dùng workspace
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) p[i] = 1;
}

struct Op {
  size_t n;
  int live;  // số yêu cầu còn sống cùng lúc trước khi free cái cũ nhất
};

template <typename A, typename F>
double run(const std::vector<size_t>& sizes, int window, A&& alloc, F&& freef) {
  std::vector<std::pair<void*, size_t>> live;
  auto t0 = std::chrono::steady_clock::now();
  for (size_t n : sizes) {
    void* p = alloc(n);
    touch<<<1, 256>>>(static_cast<char*>(p), 256);
    live.push_back({p, n});
    if (int(live.size()) > window) {
      freef(live.front().first, live.front().second);
      live.erase(live.begin());
    }
  }
  for (auto& [p, n] : live) freef(p, n);
  CK(cudaDeviceSynchronize());
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / sizes.size();
}

int main() {
  CK(cudaFree(nullptr));  // khởi tạo context ngoài vùng đo
  std::mt19937 rng(0);
  // cỡ workspace: log-uniform 4 KiB – 32 MiB (split-K attention, giải nén INT4, logits…)
  std::uniform_real_distribution<double> u(12.0, 25.0);
  std::vector<size_t> sizes(4000);
  for (auto& s : sizes) s = size_t(std::pow(2.0, u(rng))) / 256 * 256 + 256;
  const int window = 8;

  double t_malloc = run(sizes, window,
                        [](size_t n) { void* p; CK(cudaMalloc(&p, n)); return p; },
                        [](void* p, size_t) { CK(cudaFree(p)); });
  cudaStream_t st = 0;
  double t_async = run(sizes, window,
                       [&](size_t n) { void* p; CK(cudaMallocAsync(&p, n, st)); return p; },
                       [&](void* p, size_t) { CK(cudaFreeAsync(p, st)); });
  SizePool pool;
  size_t peak_req = 0, peak_res = 0;
  double t_pool = run(sizes, window,
                      [&](size_t n) {
                        void* p = pool.alloc(n);
                        peak_req = std::max(peak_req, pool.requested());
                        peak_res = std::max(peak_res, pool.reserved());
                        return p;
                      },
                      [&](void* p, size_t n) { pool.free(p, n); });
  // lượt 2 (pool đã ấm): đúng tình huống trong vòng decode
  double t_pool2 = run(sizes, window, [&](size_t n) { return pool.alloc(n); },
                       [&](void* p, size_t n) { pool.free(p, n); });
  printf("{\"ops\": %zu, \"window\": %d,\n", sizes.size(), window);
  printf(" \"us_per_op\": {\"cudaMalloc_cudaFree\": %.2f, \"cudaMallocAsync\": %.2f, "
         "\"size_pool_cold\": %.2f, \"size_pool_warm\": %.2f},\n",
         t_malloc, t_async, t_pool, t_pool2);
  printf(" \"pool\": {\"hits\": %ld, \"misses\": %ld, \"reserved_MiB\": %.1f, "
         "\"peak_live_requested_MiB\": %.1f, \"internal_frag_at_peak\": %.3f}}\n",
         pool.hits(), pool.misses(), pool.reserved() / 1048576.0, peak_req / 1048576.0,
         1.0 - double(peak_req) / double(peak_res));
  pool.release();
  return 0;
}
