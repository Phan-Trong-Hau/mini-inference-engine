// Độ trễ nạp bộ nhớ bằng pointer chase: một luồng duy nhất đi theo chuỗi p = next[p].
// Lần nạp sau phụ thuộc kết quả lần trước, nên không thể chồng lấp: thời gian mỗi bước
// = độ trễ một lần nạp. Kích thước tập làm việc quyết định tầng nào phục vụ (L1 / L2 / DRAM).
//   ../build/bench/latency
#include <numeric>
#include <random>

#include "../common.cuh"

template <bool L2_ONLY>
__global__ void chase(const unsigned* __restrict__ next, int steps, unsigned* out,
                      long long* cycles) {
  unsigned p = 0;
  // khởi động: đi một vòng để nạp dữ liệu vào cache (nếu vừa) và TLB
  for (int i = 0; i < steps; ++i) p = L2_ONLY ? __ldcg(next + p) : next[p];
  long long t0 = clock64();
  for (int i = 0; i < steps; ++i) p = L2_ONLY ? __ldcg(next + p) : next[p];
  long long t1 = clock64();
  out[0] = p;  // dùng kết quả: chống xoá vòng lặp
  cycles[0] = t1 - t0;
}

int main() {
  const int stride_bytes = 128;  // mỗi phần tử chuỗi nằm ở một dòng cache riêng
  const int per_line = stride_bytes / sizeof(unsigned);
  int clk_khz;
  CUDA_CHECK(cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0));
  unsigned* d_out;
  long long* d_cyc;
  CUDA_CHECK(cudaMalloc(&d_out, sizeof(unsigned)));
  CUDA_CHECK(cudaMalloc(&d_cyc, sizeof(long long)));
  std::mt19937 rng(42);
  std::printf("{\"stride_bytes\": %d, \"rows\": [\n", stride_bytes);
  bool first = true;
  for (size_t ws = size_t(4) << 10; ws <= (size_t(512) << 20); ws *= 2) {
    size_t n = ws / sizeof(unsigned), lines = ws / stride_bytes;
    // hoán vị ngẫu nhiên các dòng thành một vòng duy nhất: chống prefetch và chống trùng lặp
    std::vector<unsigned> order(lines);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin() + 1, order.end(), rng);
    std::vector<unsigned> h(n, 0);
    for (size_t i = 0; i < lines; ++i)
      h[size_t(order[i]) * per_line] = order[(i + 1) % lines] * per_line;
    unsigned* d;
    CUDA_CHECK(cudaMalloc(&d, ws));
    CUDA_CHECK(cudaMemcpy(d, h.data(), ws, cudaMemcpyHostToDevice));
    int steps = int(std::min<size_t>(std::max<size_t>(lines, 4096), 1 << 16));
    double res[2];
    for (int mode = 0; mode < 2; ++mode) {
      std::vector<double> v;
      for (int r = 0; r < 5; ++r) {
        if (mode == 0) chase<false><<<1, 1>>>(d, steps, d_out, d_cyc);
        else chase<true><<<1, 1>>>(d, steps, d_out, d_cyc);
        CUDA_CHECK_LAUNCH();
        long long c;
        CUDA_CHECK(cudaMemcpy(&c, d_cyc, sizeof c, cudaMemcpyDeviceToHost));
        v.push_back(double(c) / steps);
      }
      res[mode] = summarize(v).median;
    }
    std::printf("%s  {\"working_set_bytes\": %zu, \"ld_cycles\": %.1f, \"ldcg_cycles\": %.1f}",
                first ? "" : ",\n", ws, res[0], res[1]);
    first = false;
    CUDA_CHECK(cudaFree(d));
  }
  std::printf("\n], \"sm_clock_max_khz\": %d, \"note\": \"chu kỳ SM mỗi lần nạp, trung vị 5 lần; "
              "ld = nạp thường (qua L1), ldcg = bỏ qua L1\"}\n", clk_khz);
  return 0;
}
