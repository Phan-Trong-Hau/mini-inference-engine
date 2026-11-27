// GEMV fp16 cho decode (khối 6): y[M, N] = x[M, K] · W[N, K]ᵀ (+ b), M = 1..8 chuỗi.
// W giữ bố trí của PyTorch (row-major [out, in]): một hàng W (một đầu ra) nằm liền trong bộ nhớ.
// Tích luỹ fp32, ghi fp16. Decode batch nhỏ là memory-bound: mục tiêu là đọc W đúng MỘT lần với
// băng thông gần trần; phép nhân gần như miễn phí.
//
// Phiên bản (tham số `version`):
//   0  naive        : một LUỒNG một hàng. Các luồng liền nhau đọc địa chỉ cách nhau K·2 byte
//                     → không coalesce: mỗi lần nạp 32 luồng chạm 32 dòng cache khác nhau.
//   1  warp         : một WARP một hàng, mỗi lane đọc half liền nhau → coalesce; rút gọn shuffle.
//   2  warp_vec     : như 1 nhưng mỗi lane nạp 16 byte (8 half) một lệnh, nhân bằng half2→fp32.
//   3  splitk (mặc định): như 2, thêm split-K: S warp cùng làm một hàng (mỗi warp một đoạn K),
//                     gộp qua shared memory. Dùng khi N nhỏ (k_proj 128×896) để đủ warp lấp GPU.
//   Batch M ≤ 8: mỗi warp nạp đoạn W một lần rồi nhân với M vector x (tái dùng trọng số).
//   colmajor (hàm riêng): W lưu [K, N] (chuyển vị), một luồng một CỘT: coalesce tự nhiên theo n.
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include "block_reduce.cuh"

using namespace kr;

namespace gk {

constexpr int WARPS = 4;  // warp mỗi block (128 luồng)

// ---------------- v0: một luồng một hàng ----------------
template <int M>
__global__ void v0_naive(const __half* __restrict__ x, const __half* __restrict__ W,
                         const __half* __restrict__ b, __half* __restrict__ y, int N, int K) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  float acc[M] = {};
  const __half* w = W + size_t(n) * K;
  for (int k = 0; k < K; ++k) {
    float wk = __half2float(w[k]);
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] += wk * __half2float(x[size_t(m) * K + k]);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
    y[size_t(m) * N + n] = __float2half_rn(acc[m] + (b ? __half2float(b[n]) : 0.f));
}

// ---------------- v1: một warp một hàng, nạp vô hướng ----------------
template <int M>
__global__ void v1_warp(const __half* __restrict__ x, const __half* __restrict__ W,
                        const __half* __restrict__ b, __half* __restrict__ y, int N, int K) {
  int lane = threadIdx.x & 31;
  int n = blockIdx.x * WARPS + (threadIdx.x >> 5);
  if (n >= N) return;  // cả warp cùng thoát: không ảnh hưởng shuffle
  float acc[M] = {};
  const __half* w = W + size_t(n) * K;
  for (int k = lane; k < K; k += 32) {  // lane l đọc w[l], w[l+32]…: 32 lane = 64 byte liền
    float wk = __half2float(w[k]);
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] += wk * __half2float(x[size_t(m) * K + k]);
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = warp_sum(acc[m]);
    if (lane == 0) y[size_t(m) * N + n] = __float2half_rn(v + (b ? __half2float(b[n]) : 0.f));
  }
}

// Tích vô hướng 8 half của W với 8 half của x: half2 → float2, cộng fp32.
__device__ __forceinline__ float dot8(const uint4& wv, const uint4& xv) {
  const __half2* w2 = reinterpret_cast<const __half2*>(&wv);
  const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 a = __half22float2(w2[i]), c = __half22float2(x2[i]);
    s = fmaf(a.x, c.x, s);
    s = fmaf(a.y, c.y, s);
  }
  return s;
}

// ---------------- v2/v3: warp + vector 16 byte + split-K ----------------
// Block = WARPS warp. S = số warp chia nhau một hàng (1, 2 hoặc 4) → mỗi block làm WARPS/S hàng.
// Yêu cầu: K % 8 == 0, W/x căn 16 byte (host kiểm, nếu không thì dùng v1).
template <int M, int S>
__global__ void v3_splitk(const __half* __restrict__ x, const __half* __restrict__ W,
                          const __half* __restrict__ b, __half* __restrict__ y, int N, int K) {
  __shared__ float part[WARPS][M];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int rows_per_block = WARPS / S;
  const int n = blockIdx.x * rows_per_block + wid / S;
  const int seg = wid % S;
  const int K8 = K / 8;
  float acc[M] = {};
  if (n < N) {
    const uint4* w = reinterpret_cast<const uint4*>(W + size_t(n) * K);
    // đoạn K của warp này: chunk 16 byte thứ c với c ≡ lane + 32·seg (mod 32·S)
    for (int c = seg * 32 + lane; c < K8; c += 32 * S) {
      uint4 wv = __ldg(w + c);  // trọng số: đọc đúng một lần (đường read-only)
#pragma unroll
      for (int m = 0; m < M; ++m) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + size_t(m) * K) + c);  // x nằm trong L1/L2
        acc[m] += dot8(wv, xv);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = warp_sum(acc[m]);
  if (S == 1) {
    if (n < N && lane < M) {  // lane m ghi đầu ra của chuỗi m (mọi lane có tổng nhờ shfl_xor)
      float v = 0.f;
#pragma unroll
      for (int m = 0; m < M; ++m) if (m == lane) v = acc[m];
      y[size_t(lane) * N + n] = __float2half_rn(v + (b ? __half2float(b[n]) : 0.f));
    }
    return;
  }
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) part[wid][m] = acc[m];
  }
  __syncthreads();
  if (seg == 0 && n < N && lane < M) {
    float v = 0.f;
#pragma unroll
    for (int s = 0; s < S; ++s) v += part[wid + s][lane];
    y[size_t(lane) * N + n] = __float2half_rn(v + (b ? __half2float(b[n]) : 0.f));
  }
}

// ---------------- column-major: W_t [K, N], một luồng một cột ----------------
template <int M>
__global__ void colmajor(const __half* __restrict__ x, const __half* __restrict__ Wt,
                         const __half* __restrict__ b, __half* __restrict__ y, int N, int K) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  float acc[M] = {};
  for (int k = 0; k < K; ++k) {
    float wk = __half2float(Wt[size_t(k) * N + n]);  // luồng liền nhau → n liền nhau: coalesce
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] += wk * __half2float(x[size_t(m) * K + k]);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
    y[size_t(m) * N + n] = __float2half_rn(acc[m] + (b ? __half2float(b[n]) : 0.f));
}

// Chọn split-K: đủ warp để lấp GPU (14 SM × 32 warp = 448 chỗ). N lớn → S = 1.
inline int choose_s(int N, int K) {
  if (N >= 1024 || K < 512) return 1;
  return N >= 512 ? 2 : 4;
}

template <int M>
void launch_m(int version, const __half* x, const __half* W, const __half* b, __half* y, int N,
              int K, bool vec_ok, int s_override, cudaStream_t st) {
  if (version == 0) {
    v0_naive<M><<<(N + 127) / 128, 128, 0, st>>>(x, W, b, y, N, K);
    return;
  }
  if (version == 1 || !vec_ok) {
    v1_warp<M><<<(N + WARPS - 1) / WARPS, WARPS * 32, 0, st>>>(x, W, b, y, N, K);
    return;
  }
  int S = version == 2 ? 1 : (s_override > 0 ? s_override : choose_s(N, K));
  int rows = WARPS / S;
  dim3 grid((N + rows - 1) / rows);
  switch (S) {
    case 1: v3_splitk<M, 1><<<grid, WARPS * 32, 0, st>>>(x, W, b, y, N, K); break;
    case 2: v3_splitk<M, 2><<<grid, WARPS * 32, 0, st>>>(x, W, b, y, N, K); break;
    default: v3_splitk<M, 4><<<grid, WARPS * 32, 0, st>>>(x, W, b, y, N, K); break;
  }
}

}  // namespace gk

static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

static void check(const torch::Tensor& x, const torch::Tensor& W, const c10::optional<torch::Tensor>& b) {
  TORCH_CHECK(x.is_cuda() && W.is_cuda(), "gemv: tensor phải ở GPU");
  TORCH_CHECK(x.scalar_type() == at::kHalf && W.scalar_type() == at::kHalf, "gemv: chỉ fp16");
  TORCH_CHECK(W.dim() == 2 && x.dim() == 2, "gemv: x [M, K], W 2 chiều");
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 8, "gemv: M phải trong 1..8");
  if (b) TORCH_CHECK(b->is_cuda() && b->scalar_type() == at::kHalf && b->dim() == 1,
                     "gemv: bias fp16 1 chiều trên GPU");
}

#define DISPATCH_M(M_, ...)                                       \
  switch (M_) {                                                   \
    case 1: { constexpr int MM = 1; __VA_ARGS__; } break;         \
    case 2: { constexpr int MM = 2; __VA_ARGS__; } break;         \
    case 3: { constexpr int MM = 3; __VA_ARGS__; } break;         \
    case 4: { constexpr int MM = 4; __VA_ARGS__; } break;         \
    case 5: { constexpr int MM = 5; __VA_ARGS__; } break;         \
    case 6: { constexpr int MM = 6; __VA_ARGS__; } break;         \
    case 7: { constexpr int MM = 7; __VA_ARGS__; } break;         \
    default: { constexpr int MM = 8; __VA_ARGS__; } break;        \
  }

// y = x · Wᵀ + b, W [N, K] row-major. version 0..3; split_k = 0 → tự chọn.
torch::Tensor gemv(torch::Tensor x, torch::Tensor W, c10::optional<torch::Tensor> b,
                   int64_t version, int64_t split_k) {
  check(x, W, b);
  TORCH_CHECK(x.size(1) == W.size(1), "gemv: K của x và W khác nhau");
  auto xc = x.contiguous(), Wc = W.contiguous();
  const int M = int(xc.size(0)), K = int(xc.size(1)), N = int(Wc.size(0));
  TORCH_CHECK(!b || b->size(0) == N, "gemv: bias phải có N phần tử");
  auto bc = b ? c10::optional<torch::Tensor>(b->contiguous()) : c10::nullopt;
  auto y = torch::empty({M, N}, xc.options());
  if (N == 0) return y;
  TORCH_CHECK(split_k == 0 || split_k == 1 || split_k == 2 || split_k == 4, "split_k ∈ {0,1,2,4}");
  auto xp = reinterpret_cast<const __half*>(xc.data_ptr());
  auto wp = reinterpret_cast<const __half*>(Wc.data_ptr());
  auto bp = bc ? reinterpret_cast<const __half*>(bc->data_ptr()) : nullptr;
  auto yp = reinterpret_cast<__half*>(y.data_ptr());
  bool vec_ok = K % 8 == 0 && aligned16(xp) && aligned16(wp);
  auto st = at::cuda::getCurrentCUDAStream();
  DISPATCH_M(M, gk::launch_m<MM>(int(version), xp, wp, bp, yp, N, K, vec_ok, int(split_k), st));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// Bản column-major để đo coalescing: Wt [K, N].
torch::Tensor gemv_colmajor(torch::Tensor x, torch::Tensor Wt, c10::optional<torch::Tensor> b) {
  check(x, Wt, b);
  TORCH_CHECK(x.size(1) == Wt.size(0), "gemv_colmajor: Wt phải là [K, N]");
  auto xc = x.contiguous(), Wc = Wt.contiguous();
  const int M = int(xc.size(0)), K = int(xc.size(1)), N = int(Wc.size(1));
  auto y = torch::empty({M, N}, xc.options());
  auto bp = b ? reinterpret_cast<const __half*>(b->contiguous().data_ptr()) : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
  DISPATCH_M(M, gk::colmajor<MM><<<(N + 127) / 128, 128, 0, st>>>(
      reinterpret_cast<const __half*>(xc.data_ptr()), reinterpret_cast<const __half*>(Wc.data_ptr()),
      bp, reinterpret_cast<__half*>(y.data_ptr()), N, K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
