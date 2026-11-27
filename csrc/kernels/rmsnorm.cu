// RMSNorm: y = w ⊙ cast(x · rsqrt(mean(x²) + eps)), tích luỹ fp32 (khối 4, tuần 8).
// Một block xử lý một hàng. Đúng thứ tự làm tròn của HF/engine/model.py: chuẩn hoá trong fp32,
// ÉP về dtype, rồi mới nhân w trong dtype.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "block_reduce.cuh"

using namespace kr;

template <typename T, int VEC>
__global__ void rmsnorm_kernel(const T* __restrict__ x, const T* __restrict__ w, T* __restrict__ y,
                               int H, float eps) {
  __shared__ float scratch[32];
  const size_t row = blockIdx.x;
  const T* xr = x + row * H;
  T* yr = y + row * H;
  using P = Pack<T, VEC>;
  const int nv = H / VEC;  // VEC > 1 chỉ khi H % VEC == 0 và con trỏ căn 16 byte (kiểm ở host)
  float ss = 0.f;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P p = reinterpret_cast<const P*>(xr)[i];
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      float f = to_f(p.v[k]);
      ss += f * f;  // fp32: tổng bình phương 896 số fp16 có thể vượt 65 504
    }
  }
  ss = block_reduce<false>(ss, scratch);
  const float r = rsqrtf(ss / H + eps);
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P p = reinterpret_cast<const P*>(xr)[i];  // đọc lại: hàng vừa đọc còn trong L1/L2
    P q = reinterpret_cast<const P*>(w)[i];
    P o;
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      T normed = from_f<T>(to_f(p.v[k]) * r);
      o.v[k] = from_f<T>(to_f(normed) * to_f(q.v[k]));
    }
    reinterpret_cast<P*>(yr)[i] = o;
  }
}

static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "rmsnorm: tensor phải ở GPU");
  TORCH_CHECK(x.scalar_type() == w.scalar_type(), "rmsnorm: x và w phải cùng dtype");
  TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat,
              "rmsnorm: chỉ hỗ trợ float16/float32");
  TORCH_CHECK(w.dim() == 1 && x.size(-1) == w.size(0), "rmsnorm: w phải là [H] với H = x.size(-1)");
  TORCH_CHECK(x.size(-1) > 0, "rmsnorm: H = 0");
  auto xc = x.contiguous();
  auto wc = w.contiguous();
  auto y = torch::empty_like(xc);
  const int H = int(xc.size(-1));
  const int64_t rows = xc.numel() / H;
  if (rows == 0) return y;
  auto st = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto* tp, auto vec_c) {
    using T = std::remove_pointer_t<decltype(tp)>;
    constexpr int VEC = decltype(vec_c)::value;
    int nv = H / VEC;
    int threads = std::min(1024, std::max(32, (nv + 31) / 32 * 32));
    rmsnorm_kernel<T, VEC><<<unsigned(rows), threads, 0, st>>>(
        reinterpret_cast<const T*>(xc.data_ptr()), reinterpret_cast<const T*>(wc.data_ptr()),
        reinterpret_cast<T*>(y.data_ptr()), H, float(eps));
  };
  bool vec_ok = aligned16(xc.data_ptr()) && aligned16(wc.data_ptr()) && aligned16(y.data_ptr());
  if (xc.scalar_type() == at::kHalf) {
    if (vec_ok && H % 8 == 0) launch((__half*)nullptr, std::integral_constant<int, 8>{});
    else launch((__half*)nullptr, std::integral_constant<int, 1>{});
  } else {
    if (vec_ok && H % 4 == 0) launch((float*)nullptr, std::integral_constant<int, 4>{});
    else launch((float*)nullptr, std::integral_constant<int, 1>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
