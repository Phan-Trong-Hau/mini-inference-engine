// Kernel gộp cho đường nóng (khối 11, tuần 23). Mỗi kernel thay vài kernel elementwise của
// PyTorch — đọc/ghi activation một lần thay vì nhiều lần, và bớt launch (quan trọng ở decode:
// mỗi kernel elementwise 3–5 µs dù dữ liệu chỉ vài KB).
//
// 1. rope_kv_write: qkv [T, (H + 2·KVH)·D] (đầu ra của MỘT GEMV/GEMM gộp q,k,v) → q xoay [T, H, D]
//    trả về; k xoay và v ghi thẳng vào pool KV tại slot_mapping. Thay: chép q/k/v, 2 × RoPE
//    (cat, 2 nhân, cộng, 3 lần đổi kiểu), 2 × index_put. cos/sin [T, D] fp32 tính MỘT lần mỗi
//    forward ở Python (không tính trong kernel: --use_fast_math biến cosf thành __cosf, sai với
//    góc lớn pos·inv_freq ~ 4 000 rad).
// 2. add_rmsnorm: x += d (tại chỗ, fp16 như PyTorch) rồi h = RMSNorm(x)·w. Thay: add + rmsnorm.
// 3. silu_mul: gu [T, 2I] (gate|up gộp) → silu(g)·u [T, I]. Thay: silu + mul.
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include "block_reduce.cuh"

using namespace kr;

namespace fz {

// grid T; mỗi luồng một cặp (i, i + D/2) của một head; head 0..H−1 = q, H..H+KVH−1 = k,
// H+KVH..H+2KVH−1 = v (chỉ chép).
__global__ void rope_kv_kernel(const __half* __restrict__ qkv, const float* __restrict__ cos,
                               const float* __restrict__ sin, const int64_t* __restrict__ slots,
                               __half* __restrict__ q_out, __half* __restrict__ kc,
                               __half* __restrict__ vc, int H, int KVH, int D) {
  const int t = blockIdx.x, half = D / 2;
  const int nh = H + 2 * KVH;
  const __half* row = qkv + size_t(t) * nh * D;
  const int64_t slot = slots[t];
  for (int idx = threadIdx.x; idx < nh * half; idx += blockDim.x) {
    const int h = idx / half, i = idx % half;
    const __half* x = row + h * D;
    if (h >= H + KVH) {  // v: chép nguyên
      __half* dst = vc + (size_t(slot) * KVH + (h - H - KVH)) * D;
      dst[i] = x[i];
      dst[i + half] = x[i + half];
      continue;
    }
    // giống engine/model.py rope(): (x·cos + rotate_half(x)·sin) trong fp32 rồi ép fp16
    const float a = __half2float(x[i]), b = __half2float(x[i + half]);
    const float c1 = cos[size_t(t) * D + i], s1 = sin[size_t(t) * D + i];
    const float c2 = cos[size_t(t) * D + i + half], s2 = sin[size_t(t) * D + i + half];
    const __half lo = __float2half_rn(a * c1 - b * s1), hi = __float2half_rn(b * c2 + a * s2);
    __half* dst = h < H ? q_out + (size_t(t) * H + h) * D
                        : kc + (size_t(slot) * KVH + (h - H)) * D;
    dst[i] = lo;
    dst[i + half] = hi;
  }
}

template <int VEC>
__global__ void add_rmsnorm_kernel(__half* __restrict__ x, const __half* __restrict__ d,
                                   const __half* __restrict__ w, __half* __restrict__ y, int Hd,
                                   float eps) {
  __shared__ float scratch[32];
  const size_t r = blockIdx.x;
  __half* xr = x + r * Hd;
  const __half* dr = d + r * Hd;
  using P = Pack<__half, VEC>;
  const int nv = Hd / VEC;
  float ss = 0.f;
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P a = reinterpret_cast<const P*>(xr)[i], b = reinterpret_cast<const P*>(dr)[i];
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      a.v[k] = __hadd(a.v[k], b.v[k]);  // cộng fp16 như `x = x + y` của PyTorch
      float f = __half2float(a.v[k]);
      ss += f * f;
    }
    reinterpret_cast<P*>(xr)[i] = a;
  }
  ss = block_reduce<false>(ss, scratch);
  const float rr = rsqrtf(ss / Hd + eps);
  for (int i = threadIdx.x; i < nv; i += blockDim.x) {
    P a = reinterpret_cast<const P*>(xr)[i], q = reinterpret_cast<const P*>(w)[i], o;
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
      __half n = __float2half_rn(__half2float(a.v[k]) * rr);
      o.v[k] = __float2half_rn(__half2float(n) * __half2float(q.v[k]));
    }
    reinterpret_cast<P*>(y + r * Hd)[i] = o;
  }
}

__global__ void silu_mul_kernel(const __half* __restrict__ gu, __half* __restrict__ out, int I,
                                int64_t total) {
  for (int64_t e = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; e < total;
       e += int64_t(gridDim.x) * blockDim.x) {
    const int64_t t = e / I, i = e % I;
    // như F.silu(g) * u trong fp16: silu tính fp32 rồi ép, nhân trong fp16
    const float g = __half2float(gu[t * 2 * I + i]);
    const __half s = __float2half_rn(g / (1.f + __expf(-g)));
    out[e] = __hmul(s, gu[t * 2 * I + I + i]);
  }
}

}  // namespace fz

torch::Tensor rope_kv_write(torch::Tensor qkv, torch::Tensor cos, torch::Tensor sin,
                            torch::Tensor slots, torch::Tensor kc, torch::Tensor vc, int64_t H) {
  TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kHalf && qkv.dim() == 2, "qkv fp16 [T, *]");
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && kc.scalar_type() == at::kHalf,
              "pool KV fp16 liền");
  TORCH_CHECK(cos.scalar_type() == at::kFloat && sin.scalar_type() == at::kFloat, "cos/sin fp32");
  TORCH_CHECK(slots.scalar_type() == at::kLong, "slot_mapping int64");
  const int KVH = kc.size(1), D = kc.size(2), T = qkv.size(0);
  TORCH_CHECK(qkv.size(1) == (H + 2 * KVH) * D && D % 2 == 0, "qkv phải [T, (H+2KVH)·D]");
  TORCH_CHECK(slots.size(0) == T && cos.numel() == int64_t(T) * D && sin.numel() == cos.numel(),
              "T không khớp");
  auto q = torch::empty({T, H, D}, qkv.options());
  if (T == 0) return q;
  auto qc = qkv.contiguous(), cc = cos.contiguous(), sc = sin.contiguous(), sl = slots.contiguous();
  int threads = std::min(1024, int((H + 2 * KVH) * D / 2 + 31) / 32 * 32);
  fz::rope_kv_kernel<<<T, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(qc.data_ptr()), cc.data_ptr<float>(), sc.data_ptr<float>(),
      sl.data_ptr<int64_t>(), reinterpret_cast<__half*>(q.data_ptr()),
      reinterpret_cast<__half*>(kc.data_ptr()), reinterpret_cast<__half*>(vc.data_ptr()),
      int(H), KVH, D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q;
}

// x += d (TẠI CHỖ), trả h = RMSNorm(x)·w
torch::Tensor add_rmsnorm(torch::Tensor x, torch::Tensor d, torch::Tensor w, double eps) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && d.scalar_type() == at::kHalf &&
              w.scalar_type() == at::kHalf, "add_rmsnorm: fp16");
  TORCH_CHECK(x.is_contiguous() && x.sizes() == d.sizes() && w.dim() == 1 &&
              w.size(0) == x.size(-1), "add_rmsnorm: shape / x phải liền (ghi tại chỗ)");
  auto dc = d.contiguous(), wc = w.contiguous();
  auto y = torch::empty_like(x);
  const int Hd = x.size(-1);
  const int64_t rows = x.numel() / Hd;
  if (rows == 0) return y;
  auto st = at::cuda::getCurrentCUDAStream();
  auto al = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
  auto X = reinterpret_cast<__half*>(x.data_ptr());
  auto Dp = reinterpret_cast<const __half*>(dc.data_ptr());
  auto Wp = reinterpret_cast<const __half*>(wc.data_ptr());
  auto Y = reinterpret_cast<__half*>(y.data_ptr());
  if (Hd % 8 == 0 && al(X) && al(Dp) && al(Wp) && al(Y)) {
    int th = std::min(1024, std::max(32, (Hd / 8 + 31) / 32 * 32));
    fz::add_rmsnorm_kernel<8><<<unsigned(rows), th, 0, st>>>(X, Dp, Wp, Y, Hd, float(eps));
  } else {
    int th = std::min(1024, std::max(32, (Hd + 31) / 32 * 32));
    fz::add_rmsnorm_kernel<1><<<unsigned(rows), th, 0, st>>>(X, Dp, Wp, Y, Hd, float(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

torch::Tensor silu_mul(torch::Tensor gu) {
  TORCH_CHECK(gu.is_cuda() && gu.scalar_type() == at::kHalf && gu.dim() == 2 &&
              gu.size(1) % 2 == 0, "silu_mul: gu fp16 [T, 2I]");
  auto g = gu.contiguous();
  const int64_t T = g.size(0), I = g.size(1) / 2;
  auto out = torch::empty({T, I}, g.options());
  if (T * I == 0) return out;
  int blocks = int(std::min<int64_t>((T * I + 255) / 256, 1024));
  fz::silu_mul_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(g.data_ptr()), reinterpret_cast<__half*>(out.data_ptr()),
      int(I), T * I);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
