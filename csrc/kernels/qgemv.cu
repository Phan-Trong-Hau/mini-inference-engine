// GEMV trọng số lượng tử (khối 13): y[M, N] = x[M, K] · Ŵ[N, K]ᵀ (+ b), M = 1..8, x fp16.
// Định dạng trọng số và tham chiếu: quant/pack.py.
//
// Ý tưởng: decode batch nhỏ bị chặn bởi BYTE TRỌNG SỐ (khối 6). INT8 đọc 1/2, INT4 đọc ~1/4 số
// byte của fp16 → trần lý thuyết nhanh 2× / ~3,8×. Cái giá: mỗi phần tử phải GIẢI NÉN thành số
// thực trước khi nhân. Nếu giải nén tốn nhiều lệnh hơn thời gian tiết kiệm được ở bộ nhớ, kernel
// thành compute/issue-bound và mất lợi (bẫy weeks/Q3.md khối 13).
//
// Bố cục chung (giống gemv.cu v3): block 4 warp, một warp một hàng (S warp chia K khi N nhỏ),
// mỗi lane nạp 16 byte trọng số một lệnh (coalesce), tích luỹ fp32, rút gọn shuffle.
//
// INT8 (per-channel đối xứng):  16 int8 / lệnh nạp. Đổi int8 → fp16 CHÍNH XÁC bằng mẹo số mũ:
//   u = b ⊕ 0x80 (về 0..255);  ghép byte 0x64 phía trên bằng __byte_perm (PRMT) → half 1024 + u;
//   trừ 1152 → b. Scale nhân một lần cuối hàng.
//   version 0: x fp16, nhân fp32.   version 1: dp4a — x lượng tử int8 per-token (W8A8), 4 MAC/lệnh.
// INT4 (group G, scale + zero): 32 giá trị / lệnh nạp (uint4 = 4 từ × 8 nibble).
//   (w >> 4i) & 0x000F000F | 0x64006400 bằng MỘT lệnh lop3 → half2 (1024+q_a, 1024+q_b);
//   trừ (1024 + z) → (q − z) chính xác; nhân scale của nhóm một lần mỗi đoạn 32 giá trị.
//   version 0: tích fp32 (cvt half2→float2).  version 1: tích HFMA2 từng 8 giá trị rồi cộng fp32
//   (như GEMM v5, ADR-0005).
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include "block_reduce.cuh"

using namespace kr;

namespace qk {

constexpr int WARPS = 4;

__device__ __forceinline__ __half2 as_h2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }

// (a & b) | c trong một lệnh: bảng tra lop3 với a=0xF0, b=0xCC, c=0xAA → (0xF0&0xCC)|0xAA = 0xEA.
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

// Một từ 32 bit = 8 nibble (bố trí xen kẽ của pack_int4) → 4 half2 (q − z), z2 = 1024 + z.
__device__ __forceinline__ void deq_i4(uint32_t w, __half2 z2, __half2* d) {
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = __hsub2(as_h2(lop3_and_or(w >> (4 * i), 0x000F000Fu,
                                                                0x64006400u)), z2);
}

// Một từ = 4 int8 (b0..b3) → 2 half2 (b0, b1), (b2, b3), chính xác.
__device__ __forceinline__ void deq_i8(uint32_t w, __half2* d) {
  const uint32_t u = w ^ 0x80808080u;
  const __half2 off = as_h2(0x64806480u);  // 1152 = 1024 + 128
  d[0] = __hsub2(as_h2(__byte_perm(u, 0x64646464u, 0x4140)), off);  // [b0, 0x64, b1, 0x64]
  d[1] = __hsub2(as_h2(__byte_perm(u, 0x64646464u, 0x4342)), off);
}

// Σ d[i]·x2[i] (4 half2 = 8 tích).
template <bool H2>
__device__ __forceinline__ float dot4h2(const __half2* d, const __half2* x2) {
  if (H2) {
    __half2 h = __hmul2(d[0], x2[0]);
    h = __hfma2(d[1], x2[1], h);
    h = __hfma2(d[2], x2[2], h);
    h = __hfma2(d[3], x2[3], h);
    float2 f = __half22float2(h);
    return f.x + f.y;
  }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 a = __half22float2(d[i]), c = __half22float2(x2[i]);
    s = fmaf(a.x, c.x, s);
    s = fmaf(a.y, c.y, s);
  }
  return s;
}

// Rút gọn warp + gộp split-K qua shared + ghi. scale = nullptr nếu đã nhân trong vòng lặp.
template <int M, int S>
__device__ __forceinline__ void finish(float (&acc)[M], float (*part)[M], int lane, int wid,
                                       int seg, int n, int N, float rs, const __half* b,
                                       __half* y) {
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = warp_sum(acc[m]);
  if (S == 1) {
    if (n < N && lane < M) {
      float v = 0.f;
#pragma unroll
      for (int m = 0; m < M; ++m) if (m == lane) v = acc[m];
      y[size_t(lane) * N + n] = __float2half_rn(v * rs + (b ? __half2float(b[n]) : 0.f));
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
    y[size_t(lane) * N + n] = __float2half_rn(v * rs + (b ? __half2float(b[n]) : 0.f));
  }
}

// ---------------- INT4: Wq [N, K/8] uint32, sz [N, K/G] half2 (scale, zero) ----------------
template <int M, int S, bool H2>
__global__ void q4_gemv(const __half* __restrict__ x, const uint32_t* __restrict__ Wq,
                        const __half2* __restrict__ sz, const __half* __restrict__ b,
                        __half* __restrict__ y, int N, int K, int G) {
  __shared__ float part[WARPS][M];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int n = blockIdx.x * (WARPS / S) + wid / S, seg = wid % S;
  const int C = K / 32;  // đoạn 16 byte (32 giá trị) mỗi hàng
  float acc[M] = {};
  if (n < N) {
    const uint4* w = reinterpret_cast<const uint4*>(Wq + size_t(n) * (K / 8));
    const __half2* szr = sz + size_t(n) * (K / G);
    const int cpg = G / 32;  // đoạn mỗi nhóm
    for (int c = seg * 32 + lane; c < C; c += 32 * S) {
      const uint4 wv = __ldg(w + c);
      const __half2 p = __ldg(szr + c / cpg);
      const float s = __low2float(p);
      const __half2 z2 = __half2half2(__hadd(__high2half(p), __float2half(1024.f)));
      __half2 d[16];
      deq_i4(wv.x, z2, d);
      deq_i4(wv.y, z2, d + 4);
      deq_i4(wv.z, z2, d + 8);
      deq_i4(wv.w, z2, d + 12);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(m) * K) + c * 4;
        float pm = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint4 xv = __ldg(xp + j);
          pm += dot4h2<H2>(d + 4 * j, reinterpret_cast<const __half2*>(&xv));
        }
        acc[m] = fmaf(pm, s, acc[m]);
      }
    }
  }
  finish<M, S>(acc, part, lane, wid, seg, n, N, 1.f, b, y);
}

// ---------------- INT4, R hàng mỗi warp (tái dùng x) ----------------
// ncu bản trên (3B gate_up M=8): stall mio_throttle + lg_throttle, 45,8 M sector L1 cho 22 MB
// trọng số — nút thắt là NẠP x (4 lệnh 16 B mỗi 16 B trọng số, nhân M), không phải DRAM hay giải
// nén. Ở đây một warp làm R hàng liền nhau với cùng đoạn c: mỗi đoạn x nạp MỘT lần cho R hàng.
// Giải nén lặp lại M lần (ALU đang rảnh) để không phải giữ R·16 half2 trong thanh ghi.
template <int M, int R, bool H2>
__global__ void q4_gemv_rows(const __half* __restrict__ x, const uint32_t* __restrict__ Wq,
                             const __half2* __restrict__ sz, const __half* __restrict__ b,
                             __half* __restrict__ y, int N, int K, int G) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int n0 = (blockIdx.x * WARPS + wid) * R;
  const int C = K / 32, cpg = G / 32, ng = K / G;
  float acc[R][M] = {};
  for (int c = lane; c < C; c += 32) {
    uint4 wv[R];
    float s[R];
    __half2 z2[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int n = min(n0 + r, N - 1);  // hàng ngoài biên: đọc hàng cuối, không ghi
      wv[r] = __ldg(reinterpret_cast<const uint4*>(Wq + size_t(n) * (K / 8)) + c);
      const __half2 p = __ldg(sz + size_t(n) * ng + c / cpg);
      s[r] = __low2float(p);
      z2[r] = __half2half2(__hadd(__high2half(p), __float2half(1024.f)));
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(m) * K) + c * 4;
      uint4 xv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) xv[j] = __ldg(xp + j);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint32_t* wr = reinterpret_cast<const uint32_t*>(&wv[r]);
        float pm = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          __half2 d[4];
          deq_i4(wr[j], z2[r], d);
          pm += dot4h2<H2>(d, reinterpret_cast<const __half2*>(&xv[j]));
        }
        acc[r][m] = fmaf(pm, s[r], acc[r][m]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int n = n0 + r;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float v = warp_sum(acc[r][m]);
      if (lane == m && n < N) y[size_t(m) * N + n] = __float2half_rn(v + (b ? __half2float(b[n]) : 0.f));
    }
  }
}

// ---------------- INT8, x fp16: Wq [N, K] int8, scale [N] ----------------
template <int M, int S>
__global__ void q8_gemv(const __half* __restrict__ x, const int8_t* __restrict__ Wq,
                        const __half* __restrict__ scale, const __half* __restrict__ b,
                        __half* __restrict__ y, int N, int K) {
  __shared__ float part[WARPS][M];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int n = blockIdx.x * (WARPS / S) + wid / S, seg = wid % S;
  const int C = K / 16;
  float acc[M] = {};
  if (n < N) {
    const uint4* w = reinterpret_cast<const uint4*>(Wq + size_t(n) * K);
    for (int c = seg * 32 + lane; c < C; c += 32 * S) {
      const uint4 wv = __ldg(w + c);
      __half2 d[8];
      deq_i8(wv.x, d);
      deq_i8(wv.y, d + 2);
      deq_i8(wv.z, d + 4);
      deq_i8(wv.w, d + 6);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(m) * K) + c * 2;
        const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
        acc[m] += dot4h2<false>(d, reinterpret_cast<const __half2*>(&x0)) +
                  dot4h2<false>(d + 4, reinterpret_cast<const __half2*>(&x1));
      }
    }
  }
  const float rs = n < N ? __half2float(scale[n]) : 0.f;
  finish<M, S>(acc, part, lane, wid, seg, n, N, rs, b, y);
}

// ---------------- INT8, R hàng mỗi warp (tái dùng x) — khối 18 ----------------
// Speculative decoding kiểm k+1 token = GEMV M = k+1; bản warp/hàng ở trên M = 8 chậm hơn fp16
// (issue-bound: nạp x + đổi kiểu cho mỗi m). Như q4_gemv_rows: R hàng cùng đoạn c, nạp x một lần.
template <int M, int R>
__global__ void q8_gemv_rows(const __half* __restrict__ x, const int8_t* __restrict__ Wq,
                             const __half* __restrict__ scale, const __half* __restrict__ b,
                             __half* __restrict__ y, int N, int K) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int n0 = (blockIdx.x * WARPS + wid) * R;
  const int C = K / 16;
  float acc[R][M] = {};
  for (int c = lane; c < C; c += 32) {
    uint4 wv[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int n = min(n0 + r, N - 1);
      wv[r] = __ldg(reinterpret_cast<const uint4*>(Wq + size_t(n) * K) + c);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(m) * K) + c * 2;
      const uint4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        __half2 d[8];
        deq_i8(wv[r].x, d);
        deq_i8(wv[r].y, d + 2);
        deq_i8(wv[r].z, d + 4);
        deq_i8(wv[r].w, d + 6);
        acc[r][m] += dot4h2<false>(d, reinterpret_cast<const __half2*>(&x0)) +
                     dot4h2<false>(d + 4, reinterpret_cast<const __half2*>(&x1));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int n = n0 + r;
    const float rs = n < N ? __half2float(scale[n]) : 0.f;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float v = warp_sum(acc[r][m]);
      if (lane == m && n < N) y[size_t(m) * N + n] = __float2half_rn(v * rs + (b ? __half2float(b[n]) : 0.f));
    }
  }
}

// ---------------- INT8 W8A8 bằng dp4a: xq [M, K] int8, xs [M] float ----------------
template <int M, int S>
__global__ void q8_gemv_dp4a(const int8_t* __restrict__ xq, const float* __restrict__ xs,
                             const int8_t* __restrict__ Wq, const __half* __restrict__ scale,
                             const __half* __restrict__ b, __half* __restrict__ y, int N, int K) {
  __shared__ float part[WARPS][M];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int n = blockIdx.x * (WARPS / S) + wid / S, seg = wid % S;
  const int C = K / 16;
  int iacc[M] = {};
  if (n < N) {
    const int4* w = reinterpret_cast<const int4*>(Wq + size_t(n) * K);
    for (int c = seg * 32 + lane; c < C; c += 32 * S) {
      const int4 wv = __ldg(w + c);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const int4 xv = __ldg(reinterpret_cast<const int4*>(xq + size_t(m) * K) + c);
        int a = iacc[m];
        a = __dp4a(wv.x, xv.x, a);
        a = __dp4a(wv.y, xv.y, a);
        a = __dp4a(wv.z, xv.z, a);
        a = __dp4a(wv.w, xv.w, a);
        iacc[m] = a;
      }
    }
  }
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = float(iacc[m]) * xs[m];  // int32 tổng chính xác
  const float rs = n < N ? __half2float(scale[n]) : 0.f;
  finish<M, S>(acc, part, lane, wid, seg, n, N, rs, b, y);
}

// x fp16 [M, K] → int8 đối xứng per-token. Một block một hàng.
__global__ void quant_x_int8(const __half* __restrict__ x, int8_t* __restrict__ xq,
                             float* __restrict__ xs, int K) {
  __shared__ float scratch[32];
  const __half* r = x + size_t(blockIdx.x) * K;
  float mx = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) mx = fmaxf(mx, fabsf(__half2float(r[k])));
  mx = block_reduce<true>(mx, scratch);
  const float s = fmaxf(mx, 1e-8f) / 127.f, inv = 1.f / s;
  for (int k = threadIdx.x; k < K; k += blockDim.x)
    xq[size_t(blockIdx.x) * K + k] = int8_t(__float2int_rn(__half2float(r[k]) * inv));
  if (threadIdx.x == 0) xs[blockIdx.x] = s;
}

// ---------------- giải nén cả ma trận (cho prefill: rồi GEMM fp16) ----------------
__global__ void dequant4(const uint32_t* __restrict__ Wq, const __half2* __restrict__ sz,
                         __half* __restrict__ out, int N, int K, int G) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;  // chỉ số từ (8 giá trị)
  const size_t words = size_t(N) * (K / 8);
  if (i >= words) return;
  const int n = int(i / (K / 8)), k0 = int(i % (K / 8)) * 8;
  const __half2 p = sz[size_t(n) * (K / G) + k0 / G];
  const __half2 z2 = __half2half2(__hadd(__high2half(p), __float2half(1024.f)));
  const __half2 s2 = __half2half2(__low2half(p));
  __half2 d[4];
  deq_i4(Wq[i], z2, d);
  uint4 o;
  __half2* o2 = reinterpret_cast<__half2*>(&o);
#pragma unroll
  for (int j = 0; j < 4; ++j) o2[j] = __hmul2(d[j], s2);
  reinterpret_cast<uint4*>(out)[i] = o;
}

__global__ void dequant8(const int8_t* __restrict__ Wq, const __half* __restrict__ scale,
                         __half* __restrict__ out, int N, int K) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;  // chỉ số từ (4 giá trị)
  if (i >= size_t(N) * (K / 4)) return;
  const int n = int(i / (K / 4));
  const __half2 s2 = __half2half2(scale[n]);
  __half2 d[2];
  deq_i8(reinterpret_cast<const uint32_t*>(Wq)[i], d);
  uint2 o;
  reinterpret_cast<__half2*>(&o)[0] = __hmul2(d[0], s2);
  reinterpret_cast<__half2*>(&o)[1] = __hmul2(d[1], s2);
  reinterpret_cast<uint2*>(out)[i] = o;
}

inline int choose_s(int N, int K) {
  if (N >= 1024 || K < 512) return 1;
  return N >= 512 ? 2 : 4;
}

}  // namespace qk

#define QDISPATCH_M(M_, ...)                                      \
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

#define QDISPATCH_S(S_, ...)                                      \
  switch (S_) {                                                   \
    case 1: { constexpr int SS = 1; __VA_ARGS__; } break;         \
    case 2: { constexpr int SS = 2; __VA_ARGS__; } break;         \
    default: { constexpr int SS = 4; __VA_ARGS__; } break;        \
  }

static void qcheck_x(const torch::Tensor& x, int64_t K) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 2, "qgemv: x fp16 [M, K]");
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 8, "qgemv: M phải trong 1..8");
  TORCH_CHECK(x.size(1) == K, "qgemv: K của x không khớp trọng số");
  TORCH_CHECK(x.is_contiguous() && (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0,
              "qgemv: x phải liền và căn 16 byte");
}

static const __half* bias_ptr(const c10::optional<torch::Tensor>& b, int64_t N) {
  if (!b) return nullptr;
  TORCH_CHECK(b->is_cuda() && b->scalar_type() == at::kHalf && b->dim() == 1 && b->size(0) == N &&
              b->is_contiguous(), "qgemv: bias fp16 [N] liền");
  return reinterpret_cast<const __half*>(b->data_ptr());
}

static int pick_s(int64_t split_k, int N, int K) {
  TORCH_CHECK(split_k == 0 || split_k == 1 || split_k == 2 || split_k == 4, "split_k ∈ {0,1,2,4}");
  return split_k ? int(split_k) : qk::choose_s(N, K);
}

// Wq int32 [N, K/8] (pack_int4), sz fp16 [N, K/G, 2]. version 0 fp32, 1 HFMA2, 2/3 = R hàng mỗi warp (fp32/HFMA2).
torch::Tensor qgemv_int4(torch::Tensor x, torch::Tensor Wq, torch::Tensor sz,
                         c10::optional<torch::Tensor> b, int64_t G, int64_t version,
                         int64_t split_k) {
  TORCH_CHECK(Wq.is_cuda() && Wq.scalar_type() == at::kInt && Wq.dim() == 2 && Wq.is_contiguous(),
              "qgemv_int4: Wq int32 [N, K/8] liền");
  const int N = int(Wq.size(0)), K = int(Wq.size(1)) * 8;
  TORCH_CHECK(G > 0 && G % 32 == 0 && K % G == 0, "qgemv_int4: G chia hết cho 32 và K % G == 0");
  TORCH_CHECK(sz.is_cuda() && sz.scalar_type() == at::kHalf && sz.is_contiguous() &&
              sz.numel() == int64_t(N) * (K / G) * 2, "qgemv_int4: sz fp16 [N, K/G, 2] liền");
  qcheck_x(x, K);
  auto y = torch::empty({x.size(0), N}, x.options());
  if (N == 0) return y;
  const int M = int(x.size(0)), S = pick_s(split_k, N, K);
  auto xp = reinterpret_cast<const __half*>(x.data_ptr());
  auto wp = reinterpret_cast<const uint32_t*>(Wq.data_ptr());
  auto sp = reinterpret_cast<const __half2*>(sz.data_ptr());
  auto bp = bias_ptr(b, N);
  auto yp = reinterpret_cast<__half*>(y.data_ptr());
  auto st = at::cuda::getCurrentCUDAStream();
  if (version >= 2) {  // R hàng mỗi warp (2: fp32, 3: HFMA2); R = 4
    constexpr int R = 4;
    dim3 g4((N + qk::WARPS * R - 1) / (qk::WARPS * R));
    QDISPATCH_M(M, if (version == 3) {
      qk::q4_gemv_rows<MM, R, true><<<g4, qk::WARPS * 32, 0, st>>>(xp, wp, sp, bp, yp, N, K, int(G));
    } else {
      qk::q4_gemv_rows<MM, R, false><<<g4, qk::WARPS * 32, 0, st>>>(xp, wp, sp, bp, yp, N, K, int(G));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
  }
  dim3 grid((N + qk::WARPS / S - 1) / (qk::WARPS / S));
  QDISPATCH_M(M, QDISPATCH_S(S, if (version == 1) {
    qk::q4_gemv<MM, SS, true><<<grid, qk::WARPS * 32, 0, st>>>(xp, wp, sp, bp, yp, N, K, int(G));
  } else {
    qk::q4_gemv<MM, SS, false><<<grid, qk::WARPS * 32, 0, st>>>(xp, wp, sp, bp, yp, N, K, int(G));
  }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// Wq int8 [N, K], scale fp16 [N]. version 0: x fp16; 1: dp4a (x lượng tử int8 per-token);
// 2: R = 4 hàng mỗi warp (x fp16).
torch::Tensor qgemv_int8(torch::Tensor x, torch::Tensor Wq, torch::Tensor scale,
                         c10::optional<torch::Tensor> b, int64_t version, int64_t split_k) {
  TORCH_CHECK(Wq.is_cuda() && Wq.scalar_type() == at::kChar && Wq.dim() == 2 && Wq.is_contiguous(),
              "qgemv_int8: Wq int8 [N, K] liền");
  const int N = int(Wq.size(0)), K = int(Wq.size(1));
  TORCH_CHECK(K % 16 == 0, "qgemv_int8: K % 16 == 0");
  TORCH_CHECK(scale.is_cuda() && scale.scalar_type() == at::kHalf && scale.numel() == N &&
              scale.is_contiguous(), "qgemv_int8: scale fp16 [N]");
  qcheck_x(x, K);
  auto y = torch::empty({x.size(0), N}, x.options());
  if (N == 0) return y;
  const int M = int(x.size(0)), S = pick_s(split_k, N, K);
  auto wp = reinterpret_cast<const int8_t*>(Wq.data_ptr());
  auto sp = reinterpret_cast<const __half*>(scale.data_ptr());
  auto bp = bias_ptr(b, N);
  auto yp = reinterpret_cast<__half*>(y.data_ptr());
  auto st = at::cuda::getCurrentCUDAStream();
  dim3 grid((N + qk::WARPS / S - 1) / (qk::WARPS / S));
  if (version == 2) {  // R = 4 hàng mỗi warp (khối 18)
    constexpr int R = 4;
    dim3 g4((N + qk::WARPS * R - 1) / (qk::WARPS * R));
    auto xp = reinterpret_cast<const __half*>(x.data_ptr());
    QDISPATCH_M(M, qk::q8_gemv_rows<MM, R><<<g4, qk::WARPS * 32, 0, st>>>(xp, wp, sp, bp, yp, N, K));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
  }
  if (version == 1) {
    auto xq = torch::empty({M, K}, x.options().dtype(at::kChar));
    auto xs = torch::empty({M}, x.options().dtype(at::kFloat));
    qk::quant_x_int8<<<M, 256, 0, st>>>(reinterpret_cast<const __half*>(x.data_ptr()),
                                         reinterpret_cast<int8_t*>(xq.data_ptr()),
                                         xs.data_ptr<float>(), K);
    auto xqp = reinterpret_cast<const int8_t*>(xq.data_ptr());
    auto xsp = xs.data_ptr<float>();
    QDISPATCH_M(M, QDISPATCH_S(S, qk::q8_gemv_dp4a<MM, SS><<<grid, qk::WARPS * 32, 0, st>>>(
        xqp, xsp, wp, sp, bp, yp, N, K)));
  } else {
    auto xp = reinterpret_cast<const __half*>(x.data_ptr());
    QDISPATCH_M(M, QDISPATCH_S(S, qk::q8_gemv<MM, SS><<<grid, qk::WARPS * 32, 0, st>>>(
        xp, wp, sp, bp, yp, N, K)));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

torch::Tensor dequant_int4(torch::Tensor Wq, torch::Tensor sz, int64_t G) {
  TORCH_CHECK(Wq.is_cuda() && Wq.scalar_type() == at::kInt && Wq.dim() == 2 && Wq.is_contiguous(),
              "dequant_int4: Wq int32 [N, K/8] liền");
  const int N = int(Wq.size(0)), K = int(Wq.size(1)) * 8;
  TORCH_CHECK(G > 0 && G % 8 == 0 && K % G == 0, "dequant_int4: K % G == 0, G % 8 == 0");
  TORCH_CHECK(sz.is_cuda() && sz.scalar_type() == at::kHalf && sz.is_contiguous() &&
              sz.numel() == int64_t(N) * (K / G) * 2, "dequant_int4: sz fp16 [N, K/G, 2]");
  auto out = torch::empty({N, K}, Wq.options().dtype(at::kHalf));
  const size_t words = size_t(N) * (K / 8);
  if (words == 0) return out;
  qk::dequant4<<<unsigned((words + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint32_t*>(Wq.data_ptr()),
      reinterpret_cast<const __half2*>(sz.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()), N, K, int(G));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor dequant_int8(torch::Tensor Wq, torch::Tensor scale) {
  TORCH_CHECK(Wq.is_cuda() && Wq.scalar_type() == at::kChar && Wq.dim() == 2 && Wq.is_contiguous(),
              "dequant_int8: Wq int8 [N, K] liền");
  const int N = int(Wq.size(0)), K = int(Wq.size(1));
  TORCH_CHECK(K % 4 == 0, "dequant_int8: K % 4 == 0");
  TORCH_CHECK(scale.is_cuda() && scale.scalar_type() == at::kHalf && scale.numel() == N,
              "dequant_int8: scale fp16 [N]");
  auto out = torch::empty({N, K}, Wq.options().dtype(at::kHalf));
  const size_t words = size_t(N) * (K / 4);
  if (words == 0) return out;
  qk::dequant8<<<unsigned((words + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const int8_t*>(Wq.data_ptr()),
      reinterpret_cast<const __half*>(scale.contiguous().data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()), N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
