// Softmax theo chiều cuối, ổn định số, tích luỹ fp32 (khối 4, tuần 8). Một block một hàng.
//   3 lượt ("safe"):  m = max x;  d = Σ exp(x − m);  y = exp(x − m) / d
//   online (Milakov & Gimelshein 2018): một lượt tính đồng thời (m, d):
//       gặp x mới: m' = max(m, x);  d' = d · exp(m − m') + exp(x − m')
//     rồi một lượt ghi y. Đọc x 2 lần thay vì 3.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "block_reduce.cuh"

using namespace kr;

// Gộp hai cặp (m, d). Xử lý -inf: exp(-inf − (-inf)) = exp(NaN) → phải tránh.
__device__ __forceinline__ void md_merge(float& m, float& d, float m2, float d2) {
  float mn = fmaxf(m, m2);
  if (mn == -INFINITY) return;  // cả hai rỗng
  d = (m == -INFINITY ? 0.f : d * __expf(m - mn)) + (m2 == -INFINITY ? 0.f : d2 * __expf(m2 - mn));
  m = mn;
}

template <typename T, int VEC, bool ONLINE>
__global__ void softmax_kernel(const T* __restrict__ x, T* __restrict__ y, int N) {
  __shared__ float sm[32], sd[32];
  const size_t row = blockIdx.x;
  const T* xr = x + row * N;
  T* yr = y + row * N;
  using P = Pack<T, VEC>;
  const int nv = N / VEC;
  float m = -INFINITY, d = 0.f;
  if (ONLINE) {
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
      P p = reinterpret_cast<const P*>(xr)[i];
#pragma unroll
      for (int k = 0; k < VEC; ++k) md_merge(m, d, to_f(p.v[k]), 1.f);
    }
    // gộp (m, d) trong warp rồi trong block
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float m2 = __shfl_xor_sync(0xffffffffu, m, o), d2 = __shfl_xor_sync(0xffffffffu, d, o);
      md_merge(m, d, m2, d2);
    }
    unsigned lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    if (lane == 0) sm[wid] = m, sd[wid] = d;
    __syncthreads();
    m = lane < nw ? sm[lane] : -INFINITY;
    d = lane < nw ? sd[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float m2 = __shfl_xor_sync(0xffffffffu, m, o), d2 = __shfl_xor_sync(0xffffffffu, d, o);
      md_merge(m, d, m2, d2);
    }
  } else {
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
      P p = reinterpret_cast<const P*>(xr)[i];
#pragma unroll
      for (int k = 0; k < VEC; ++k) m = fmaxf(m, to_f(p.v[k]));
    }
    m = block_reduce<true>(m, sm);
    for (int i = threadIdx.x; i < nv; i += blockDim.x) {
      P p = reinterpret_cast<const P*>(xr)[i];
#pragma unroll
      for (int k = 0; k < VEC; ++k) d += __expf(to_f(p.v[k]) - m);
    }
    d = block_reduce<false>(d, sd);
  }
  // hàng toàn -inf: m = -inf, d = 0 → 0/0 = NaN, giống torch.softmax
  const float inv = 1.f / d;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P p = reinterpret_cast<const P*>(xr)[i];
    P o;
#pragma unroll
    for (int k = 0; k < VEC; ++k) o.v[k] = from_f<T>(__expf(to_f(p.v[k]) - m) * inv);
    reinterpret_cast<P*>(yr)[i] = o;
  }
}

static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

torch::Tensor softmax(torch::Tensor x, bool online) {
  TORCH_CHECK(x.is_cuda(), "softmax: tensor phải ở GPU");
  TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat,
              "softmax: chỉ hỗ trợ float16/float32");
  TORCH_CHECK(x.dim() >= 1 && x.size(-1) > 0, "softmax: chiều cuối rỗng");
  auto xc = x.contiguous();
  auto y = torch::empty_like(xc);
  const int N = int(xc.size(-1));
  const int64_t rows = xc.numel() / N;
  if (rows == 0) return y;
  auto st = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto* tp, auto vec_c) {
    using T = std::remove_pointer_t<decltype(tp)>;
    constexpr int VEC = decltype(vec_c)::value;
    int nv = N / VEC;
    int threads = std::min(1024, std::max(32, (nv + 31) / 32 * 32));
    auto xp = reinterpret_cast<const T*>(xc.data_ptr());
    auto yp = reinterpret_cast<T*>(y.data_ptr());
    if (online) softmax_kernel<T, VEC, true><<<unsigned(rows), threads, 0, st>>>(xp, yp, N);
    else softmax_kernel<T, VEC, false><<<unsigned(rows), threads, 0, st>>>(xp, yp, N);
  };
  bool vec_ok = aligned16(xc.data_ptr()) && aligned16(y.data_ptr());
  if (xc.scalar_type() == at::kHalf) {
    if (vec_ok && N % 8 == 0) launch((__half*)nullptr, std::integral_constant<int, 8>{});
    else launch((__half*)nullptr, std::integral_constant<int, 1>{});
  } else {
    if (vec_ok && N % 4 == 0) launch((float*)nullptr, std::integral_constant<int, 4>{});
    else launch((float*)nullptr, std::integral_constant<int, 1>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
