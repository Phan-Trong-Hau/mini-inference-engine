// Tổng một mảng float: 5 phiên bản, từ ngây thơ tới gần trần băng thông (khối 4, tuần 7).
// Vừa là thư viện (reduce_sum_launch, dùng trong extension) vừa là chương trình đo khi biên dịch
// với -DREDUCE_MAIN:   make -C csrc  →  build/bench/reduce
//
// Mọi phiên bản trả về tổng fp32. Kết quả từng block được cộng bằng atomicAdd vào out[0]
// (thứ tự cộng không cố định → kết quả có thể lệch vài ULP giữa các lần chạy; test dùng rtol).
#include <cuda_runtime.h>

#include "../common.cuh"

namespace reduce {

// v0: mỗi luồng atomicAdd một phần tử vào cùng một ô nhớ. Mọi atomic vào một địa chỉ bị
// tuần tự hoá ở L2 → cực chậm. Chỉ để thấy "song song mà không song song".
__global__ void v0_atomic(const float* __restrict__ x, size_t n, float* out) {
  size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i < n) atomicAdd(out, x[i]);
}

// v1: cây trong shared memory, "interleaved addressing" kiểu Mark Harris bản 1:
// ở bước s, luồng có tid % (2s) == 0 cộng s[tid + s]. Warp phân kỳ (chỉ 1/2, 1/4… luồng làm)
// và phép % chậm.
__global__ void v1_tree_divergent(const float* __restrict__ x, size_t n, float* out) {
  extern __shared__ float s[];
  unsigned tid = threadIdx.x;
  size_t i = blockIdx.x * size_t(blockDim.x) + tid;
  s[tid] = i < n ? x[i] : 0.f;
  __syncthreads();
  for (unsigned st = 1; st < blockDim.x; st *= 2) {
    if (tid % (2 * st) == 0) s[tid] += s[tid + st];
    __syncthreads();  // mọi luồng phải thấy kết quả bước trước
  }
  if (tid == 0) atomicAdd(out, s[0]);
}

// v2: "sequential addressing": ở bước st, luồng tid < st cộng s[tid + st]. Các luồng làm việc
// nằm liền nhau → cả warp cùng làm hoặc cùng nghỉ (không phân kỳ tới khi st < 32), không bank
// conflict. Vẫn: mỗi luồng chỉ nạp 1 phần tử → nửa số luồng rảnh ngay từ bước đầu.
__global__ void v2_tree_sequential(const float* __restrict__ x, size_t n, float* out) {
  extern __shared__ float s[];
  unsigned tid = threadIdx.x;
  size_t i = blockIdx.x * size_t(blockDim.x) + tid;
  s[tid] = i < n ? x[i] : 0.f;
  __syncthreads();
  for (unsigned st = blockDim.x / 2; st > 0; st >>= 1) {
    if (tid < st) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, s[0]);
}

// Tổng trong một warp bằng warp shuffle: mỗi bước, luồng l nhận giá trị của luồng l + off
// trực tiếp từ thanh ghi (không qua shared, không cần __syncthreads). 5 bước cho 32 luồng.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;  // chỉ lane 0 có tổng đúng
}

// Tổng của cả block: warp_sum trong từng warp → lane 0 mỗi warp ghi shared → warp 0 cộng lại.
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float warp_part[32];
  unsigned lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) warp_part[wid] = v;
  __syncthreads();
  unsigned nw = (blockDim.x + 31) >> 5;
  v = threadIdx.x < nw ? warp_part[lane] : 0.f;
  if (wid == 0) v = warp_sum(v);
  return v;
}

// v3: mỗi luồng cộng nhiều phần tử (grid-stride) trong thanh ghi, rồi block_sum bằng shuffle.
// Lưới cố định ~ đủ lấp đầy GPU; một atomic mỗi block.
__global__ void v3_shuffle(const float* __restrict__ x, size_t n, float* out) {
  float acc = 0.f;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x)
    acc += x[i];
  acc = block_sum(acc);
  if (threadIdx.x == 0) atomicAdd(out, acc);
}

// v4: như v3 nhưng nạp float4 (16 byte, lệnh LDG.E.128): 4× ít lệnh nạp, nhiều byte "đang bay"
// hơn mỗi lệnh. Phần đuôi n % 4 và trường hợp con trỏ không căn 16 byte xử lý riêng.
__global__ void v4_vec4(const float* __restrict__ x, size_t n, float* out) {
  float acc = 0.f;
  size_t gtid = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  size_t stride = size_t(gridDim.x) * blockDim.x;
  // số phần tử đầu cần xử lý vô hướng để phần còn lại căn 16 byte
  size_t head = ((16 - (reinterpret_cast<uintptr_t>(x) & 15)) & 15) / sizeof(float);
  if (head > n) head = n;
  if (gtid < head) acc += x[gtid];
  const float4* x4 = reinterpret_cast<const float4*>(x + head);
  size_t n4 = (n - head) / 4;
  for (size_t i = gtid; i < n4; i += stride) {
    float4 v = x4[i];
    acc += (v.x + v.y) + (v.z + v.w);
  }
  for (size_t i = head + n4 * 4 + gtid; i < n; i += stride) acc += x[i];  // đuôi
  acc = block_sum(acc);
  if (threadIdx.x == 0) atomicAdd(out, acc);
}

inline int fill_grid() {
  static int g = 0;
  if (!g) {
    int sm;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
    g = sm * 4;  // 4 block × 256 luồng = 32 warp/SM: occupancy 100%
  }
  return g;
}

// version 0..4. out phải là 1 float trên GPU; hàm tự xoá về 0 trước khi cộng.
inline void launch(int version, const float* x, size_t n, float* out, cudaStream_t st = 0) {
  CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(float), st));
  if (n == 0) return;
  const int T = 256;
  unsigned full = unsigned((n + T - 1) / T);
  switch (version) {
    case 0: v0_atomic<<<full, T, 0, st>>>(x, n, out); break;
    case 1: v1_tree_divergent<<<full, T, T * sizeof(float), st>>>(x, n, out); break;
    case 2: v2_tree_sequential<<<full, T, T * sizeof(float), st>>>(x, n, out); break;
    case 3: v3_shuffle<<<fill_grid(), T, 0, st>>>(x, n, out); break;
    default: v4_vec4<<<fill_grid(), T, 0, st>>>(x, n, out); break;
  }
  CUDA_CHECK_LAUNCH();
}

}  // namespace reduce

#ifdef REDUCE_MAIN
#include <cmath>
int main() {
  const size_t n = size_t(64) << 20;  // 64 M float = 256 MiB ≫ L2
  std::vector<float> h(n);
  double ref = 0;
  for (size_t i = 0; i < n; ++i) {
    h[i] = float((i * 2654435761u) % 1000) * 1e-3f - 0.5f;
    ref += h[i];
  }
  float *d, *out;
  CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&out, sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  const char* names[] = {"v0_atomic", "v1_tree_divergent", "v2_tree_sequential", "v3_shuffle",
                         "v4_vec4"};
  std::printf("{\"n\": %zu, \"bytes\": %zu, \"ref_sum\": %.3f, \"rows\": [\n", n, n * 4, ref);
  for (int v = 0; v < 5; ++v) {
    reduce::launch(v, d, n, out);
    float got;
    CUDA_CHECK(cudaMemcpy(&got, out, 4, cudaMemcpyDeviceToHost));
    int reps = v == 0 ? 5 : 7, inner = v == 0 ? 1 : 10;
    Stats t = time_ms([&] { reduce::launch(v, d, n, out); }, reps, inner);
    double gbs = n * 4.0 / (t.median * 1e-3) / 1e9;
    std::printf("%s  {\"version\": \"%s\", \"ms\": [%.4f, %.4f, %.4f], \"GBps\": %.1f, "
                "\"sum\": %.3f, \"abs_err\": %.3e}", v ? ",\n" : "", names[v], t.median, t.min,
                t.max, gbs, got, std::fabs(got - ref));
  }
  std::printf("\n]}\n");
  return 0;
}
#endif
