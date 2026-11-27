// Băng thông bộ nhớ theo kích thước mảng: đọc thuần (read) và chép (copy), 64 KB → 1 GB.
// Mảng nhỏ hơn L2 (1 MB) được đọc lặp nhiều lần nên nằm trong L2 → thấy rõ "bậc" L2 vs DRAM.
//   ../build/bench/bandwidth > ../results/raw/bandwidth.json
#include "../common.cuh"

// Đọc thuần: mỗi luồng nạp float4 (16 byte) theo vòng grid-stride, cộng dồn.
// Chống trình biên dịch xoá vòng lặp: kết quả được ghi ra nếu (và chỉ nếu) bằng một giá trị
// không thể xảy ra — trình biên dịch không biết trước nên phải tính thật.
__global__ void read_kernel(const float4* __restrict__ in, size_t n4, float* out) {
  float acc = 0.f;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n4;
       i += size_t(gridDim.x) * blockDim.x) {
    float4 v = in[i];
    acc += v.x + v.y + v.z + v.w;
  }
  if (acc == -12345.678f) out[0] = acc;
}

// Đọc lặp `passes` lượt trên một mảng nhỏ trong MỘT lần launch: khử chi phí launch (~2 µs)
// vốn làm số đo mảng nhỏ ở trên thấp giả; dùng để đo trần L2.
// L2_ONLY = true: nạp bằng __ldcg ("cache global": chỉ cache ở L2, bỏ qua L1) để đo L2 thuần.
// L2_ONLY = false: nạp thường, mỗi luồng đọc lại đúng địa chỉ cũ nên trúng L1 khi vừa.
template <bool L2_ONLY>
__global__ void reread_kernel(const float4* __restrict__ in, size_t n4, int passes, float* out) {
  float acc = 0.f;
  for (int p = 0; p < passes; ++p)
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n4;
         i += size_t(gridDim.x) * blockDim.x) {
      float4 v = L2_ONLY ? __ldcg(in + i) : in[i];
      acc += v.x + v.y + v.z + v.w;
    }
  if (acc == -12345.678f) out[0] = acc;
}

__global__ void fill_kernel(float* p, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x)
    p[i] = float((i * 2654435761u) % 1000003) * 1e-3f;  // dữ liệu khác 0, khó nén
}

__global__ void copy_kernel(const float4* __restrict__ in, float4* __restrict__ out, size_t n4) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n4;
       i += size_t(gridDim.x) * blockDim.x)
    out[i] = in[i];
}

int main() {
  int sm;
  CUDA_CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
  const size_t max_bytes = size_t(1) << 30;
  float4 *a, *b;
  float* sink;
  CUDA_CHECK(cudaMalloc(&a, max_bytes));
  CUDA_CHECK(cudaMalloc(&b, max_bytes));
  CUDA_CHECK(cudaMalloc(&sink, sizeof(float)));
  fill_kernel<<<1024, 256>>>(reinterpret_cast<float*>(a), max_bytes / 4);
  CUDA_CHECK_LAUNCH();
  CUDA_CHECK(cudaDeviceSynchronize());
  // Lưới: đủ luồng để mọi SM đầy (1024 luồng/SM) × vài lớp sóng, nhưng không vượt số phần tử.
  int threads = 256;
  std::printf("{\"sm_count\": %d, \"rows\": [\n", sm);
  bool first = true;
  for (size_t bytes = size_t(64) << 10; bytes <= max_bytes; bytes *= 2) {
    size_t n4 = bytes / sizeof(float4);
    int blocks = int(std::min<size_t>((n4 + threads - 1) / threads, size_t(sm) * 4 * 8));
    // Mảng nhỏ: gọi nhiều lần trong một lần đo để tổng thời gian ≫ độ phân giải event.
    int inner = int(std::max<size_t>(10, (size_t(256) << 20) / bytes));
    Stats r = time_ms([&] { read_kernel<<<blocks, threads>>>(a, n4, sink); }, 7, inner);
    size_t half = bytes / 2;  // copy: đọc half + ghi half = bytes lưu lượng, cùng tổng dung lượng
    size_t h4 = half / sizeof(float4);
    int cblocks = int(std::min<size_t>((h4 + threads - 1) / threads, size_t(sm) * 4 * 8));
    Stats c = time_ms([&] { copy_kernel<<<cblocks, threads>>>(a, b, h4); }, 7, inner);
    std::printf("%s  {\"bytes\": %zu, \"read_GBps\": [%.1f, %.1f, %.1f], "
                "\"copy_GBps\": [%.1f, %.1f, %.1f]}", first ? "" : ",\n", bytes,
                bytes / r.median / 1e6, bytes / r.max / 1e6, bytes / r.min / 1e6,
                bytes / c.median / 1e6, bytes / c.max / 1e6, bytes / c.min / 1e6);
    first = false;
  }
  std::printf("\n], \"reread_in_one_launch\": [\n");
  first = true;
  for (size_t bytes = size_t(64) << 10; bytes <= (size_t(8) << 20); bytes *= 2) {
    size_t n4 = bytes / sizeof(float4);
    int blocks = int(std::min<size_t>((n4 + threads - 1) / threads, size_t(sm) * 4));
    int passes = int((size_t(512) << 20) / bytes);
    double tot = double(bytes) * passes;
    Stats r = time_ms([&] { reread_kernel<true><<<blocks, threads>>>(a, n4, passes, sink); }, 7, 3);
    Stats l = time_ms([&] { reread_kernel<false><<<blocks, threads>>>(a, n4, passes, sink); }, 7, 3);
    std::printf("%s  {\"bytes\": %zu, \"ldcg_L2_GBps\": [%.1f, %.1f, %.1f], "
                "\"ld_L1_GBps\": [%.1f, %.1f, %.1f]}", first ? "" : ",\n", bytes,
                tot / r.median / 1e6, tot / r.max / 1e6, tot / r.min / 1e6,
                tot / l.median / 1e6, tot / l.max / 1e6, tot / l.min / 1e6);
    first = false;
  }
  std::printf("\n], \"note\": \"[median, min, max] GB/s; copy tính đọc+ghi; 7 lần lặp\"}\n");
  CUDA_CHECK(cudaFree(a));
  CUDA_CHECK(cudaFree(b));
  CUDA_CHECK(cudaFree(sink));
  return 0;
}
