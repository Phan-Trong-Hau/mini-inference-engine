// GEMM fp16 cho prefill (khối 8): Y[M, N] = X[M, K] · W[N, K]ᵀ (+ b). Cả X và W liền theo K
// (bố trí của F.linear, "NT"). Đọc fp16, tính và tích luỹ fp32 (FFMA), ghi fp16.
//
// Vì sao fp32: GTX 1650 (TU117) không có Tensor Core thật; HMMA mà cuBLAS fp16 chọn chạy chậm
// 33× (ADR-0002). Trần FFMA đo được: 3 156 GFLOP/s. (v5 thử HFMA2 tích luỹ fp16 từng đoạn ngắn
// để vượt trần fp32 — xem docs/notes/gemm.md.)
//
// Phiên bản (`version`), mỗi bản đổi ĐÚNG MỘT ý so với bản trước:
//   0 naive     : một luồng một phần tử Y; đọc X và W thẳng từ global.
//   1 smem      : tile 32×32 trong shared memory, BK = 32; mỗi luồng một phần tử Y.
//   2 reg       : register tiling: block 64×64, BK = 16, mỗi luồng tính 4×4 (256 luồng → 64×64).
//   3 vec       : như 2 nhưng block 128×128 / 64×64 tuỳ shape, mỗi luồng 8×8; nạp global 16 byte,
//                 lưu shared ĐÃ CHUYỂN VỊ [BK][BM] fp32 → vòng trong đọc float4 không xung đột bank.
//   4 dbuf      : như 3 + double buffering: nạp tile k+1 (global → thanh ghi) trong lúc tính tile k,
//                 hai bộ đệm shared → một __syncthreads mỗi tile.
//   5 hfma2     : như 4 nhưng nhân-cộng bằng HFMA2 (2 phép fp16/lệnh), tích luỹ fp16 trong một tile
//                 BK = 8 rồi cộng vào bộ tích luỹ fp32 (sai số lớn hơn; đo ở notes).
// Mọi bản đều đúng với M, N, K bất kỳ (biên được kiểm, phần thiếu điền 0). Nạp vector 16 byte chỉ
// khi K % 8 == 0 và con trỏ căn 16 byte; không thì nạp vô hướng (cùng kernel, nhánh khác).
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

namespace gm {

// ---------------- v0 ----------------
__global__ void v0_naive(const __half* __restrict__ X, const __half* __restrict__ W,
                         const __half* __restrict__ b, __half* __restrict__ Y, int M, int N,
                         int K) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;  // luồng liền nhau → n liền nhau
  int m = blockIdx.y * blockDim.y + threadIdx.y;
  if (m >= M || n >= N) return;
  const __half* x = X + size_t(m) * K;
  const __half* w = W + size_t(n) * K;
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc = fmaf(__half2float(x[k]), __half2float(w[k]), acc);
  Y[size_t(m) * N + n] = __float2half_rn(acc + (b ? __half2float(b[n]) : 0.f));
}

// ---------------- v1: tile shared 32×32 ----------------
constexpr int T1 = 32;
__global__ void v1_smem(const __half* __restrict__ X, const __half* __restrict__ W,
                        const __half* __restrict__ b, __half* __restrict__ Y, int M, int N,
                        int K) {
  // As[m][k], Ws[n][k]; +1 cột đệm để luồng đọc Ws[tx][k] (cùng k, khác hàng) không trùng bank
  __shared__ float As[T1][T1 + 1], Ws[T1][T1 + 1];
  int tx = threadIdx.x, ty = threadIdx.y;
  int m0 = blockIdx.y * T1, n0 = blockIdx.x * T1;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += T1) {
    // nạp: luồng (ty, tx) lấy phần tử k = k0 + tx của hàng ty → coalesce theo k
    int k = k0 + tx;
    As[ty][tx] = (m0 + ty < M && k < K) ? __half2float(X[size_t(m0 + ty) * K + k]) : 0.f;
    Ws[ty][tx] = (n0 + ty < N && k < K) ? __half2float(W[size_t(n0 + ty) * K + k]) : 0.f;
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < T1; ++kk) acc = fmaf(As[ty][kk], Ws[tx][kk], acc);
    __syncthreads();
  }
  int m = m0 + ty, n = n0 + tx;
  if (m < M && n < N) Y[size_t(m) * N + n] = __float2half_rn(acc + (b ? __half2float(b[n]) : 0.f));
}

// ---------------- v2: register tiling 4×4, block 64×64, BK 16 ----------------
__global__ void __launch_bounds__(256) v2_reg(const __half* __restrict__ X,
                                              const __half* __restrict__ W,
                                              const __half* __restrict__ b,
                                              __half* __restrict__ Y, int M, int N, int K) {
  constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
  __shared__ float As[BK][BM + 4], Ws[BK][BN + 4];  // chuyển vị: [k][m]
  int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  float acc[TM][TN] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    // 64 hàng × 16 k = 1024 phần tử mỗi ma trận; 256 luồng × 4
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int e = tid + i * 256, r = e / BK, c = e % BK, k = k0 + c;
      As[c][r] = (m0 + r < M && k < K) ? __half2float(X[size_t(m0 + r) * K + k]) : 0.f;
      Ws[c][r] = (n0 + r < N && k < K) ? __half2float(W[size_t(n0 + r) * K + k]) : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], w[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[kk][ty * TM + i];
#pragma unroll
      for (int j = 0; j < TN; ++j) w[j] = Ws[kk][tx * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], w[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    int m = m0 + ty * TM + i;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int n = n0 + tx * TN + j;
      if (n < N) Y[size_t(m) * N + n] = __float2half_rn(acc[i][j] + (b ? __half2float(b[n]) : 0.f));
    }
  }
}

// ---------------- v3/v4/v5: 8×8 mỗi luồng, nạp 16 byte, shared chuyển vị, (double buffer) ----
// Block BM×BN với 256 luồng (16×16), mỗi luồng 8×8 = TM×TN. BK = 8: mỗi hàng của tile là đúng
// một uint4 (8 half). Luồng (ty, tx) giữ hàng {ty·4..ty·4+3} ∪ {BM/2 + ty·4..} và tương tự cột:
// hai float4 mỗi toán hạng, các lane trong warp đọc float4 liền nhau → không xung đột bank.
constexpr int BK = 8;

// nạp một hàng 8 half (k0..k0+7) của ma trận [R, K] thành 8 float; ngoài biên = 0
template <bool VEC>
__device__ __forceinline__ void load_row8(const __half* __restrict__ P, int r, int R, int k0,
                                          int K, float (&v)[8]) {
  if (r >= R) {
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
    return;
  }
  const __half* p = P + size_t(r) * K + k0;
  if (VEC && k0 + 8 <= K) {
    uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(h[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = (k0 + i < K) ? __half2float(p[i]) : 0.f;
  }
}

template <int BM, int BN, bool VEC, bool DBUF>
__global__ void __launch_bounds__(256) v34(const __half* __restrict__ X,
                                           const __half* __restrict__ W,
                                           const __half* __restrict__ b, __half* __restrict__ Y,
                                           int M, int N, int K) {
  constexpr int TM = BM / 16, TN = BN / 16;  // 128 → 8, 64 → 4
  constexpr int NB = DBUF ? 2 : 1;
  __shared__ __align__(16) float As[NB][BK][BM], Ws[NB][BK][BN];
  const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  // luồng nạp: BM + BN hàng, mỗi luồng tối đa (BM+BN)/256 hàng (128+128 → 1; 64+64 → nửa luồng)
  constexpr int ROWS = BM + BN;
  float reg[(ROWS + 255) / 256][8];
  auto gload = [&](int k0) {
#pragma unroll
    for (int i = 0; i < (ROWS + 255) / 256; ++i) {
      int r = tid + i * 256;
      if (r < BM) load_row8<VEC>(X, m0 + r, M, k0, K, reg[i]);
      else if (r < ROWS) load_row8<VEC>(W, n0 + r - BM, N, k0, K, reg[i]);
    }
  };
  auto sstore = [&](int buf) {
#pragma unroll
    for (int i = 0; i < (ROWS + 255) / 256; ++i) {
      int r = tid + i * 256;
      if (r < BM) {
#pragma unroll
        for (int c = 0; c < BK; ++c) As[buf][c][r] = reg[i][c];  // luồng liền nhau → r liền
      } else if (r < ROWS) {
#pragma unroll
        for (int c = 0; c < BK; ++c) Ws[buf][c][r - BM] = reg[i][c];
      }
    }
  };
  float acc[TM][TN] = {};
  auto compute = [&](int buf) {
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], w[TN];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if constexpr (TM == 8) {
          float4 t = *reinterpret_cast<const float4*>(&As[buf][kk][h * (BM / 2) + ty * 4]);
          a[h * 4 + 0] = t.x; a[h * 4 + 1] = t.y; a[h * 4 + 2] = t.z; a[h * 4 + 3] = t.w;
        } else {
          float2 t = *reinterpret_cast<const float2*>(&As[buf][kk][h * (BM / 2) + ty * 2]);
          a[h * 2 + 0] = t.x; a[h * 2 + 1] = t.y;
        }
        if constexpr (TN == 8) {
          float4 t = *reinterpret_cast<const float4*>(&Ws[buf][kk][h * (BN / 2) + tx * 4]);
          w[h * 4 + 0] = t.x; w[h * 4 + 1] = t.y; w[h * 4 + 2] = t.z; w[h * 4 + 3] = t.w;
        } else {
          float2 t = *reinterpret_cast<const float2*>(&Ws[buf][kk][h * (BN / 2) + tx * 2]);
          w[h * 2 + 0] = t.x; w[h * 2 + 1] = t.y;
        }
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], w[j], acc[i][j]);
    }
  };
  const int ntiles = (K + BK - 1) / BK;
  if constexpr (DBUF) {
    gload(0);
    sstore(0);
    __syncthreads();
    for (int t = 0; t < ntiles; ++t) {
      int cur = t & 1;
      if (t + 1 < ntiles) gload((t + 1) * BK);  // lệnh nạp phát ra, chưa chờ: chồng với compute
      compute(cur);
      if (t + 1 < ntiles) sstore(cur ^ 1);  // ghi vào bộ đệm KIA: không ai đang đọc nó
      __syncthreads();
    }
  } else {
    for (int t = 0; t < ntiles; ++t) {
      gload(t * BK);
      sstore(0);
      __syncthreads();
      compute(0);
      __syncthreads();
    }
  }
  // ghi: hàng i của luồng ↔ m = m0 + (i / H)·BM/2 + ty·H + i % H, H = TM/2
  constexpr int HM = TM / 2, HN = TN / 2;
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    int m = m0 + (i / HM) * (BM / 2) + ty * HM + i % HM;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int n = n0 + (j / HN) * (BN / 2) + tx * HN + j % HN;
      if (n < N) Y[size_t(m) * N + n] = __float2half_rn(acc[i][j] + (b ? __half2float(b[n]) : 0.f));
    }
  }
}

// ---------------- v5: như v4 (128×128 hoặc 64×64) nhưng HFMA2 ----------------
// shared lưu half (không đổi kiểu khi nạp). Mỗi luồng giữ acc fp32 [TM][TN] và tích tạm half2
// [TM][TN/2] cho một tile BK = 8: 8 HFMA2 nối tiếp trong fp16 rồi cộng vào fp32. Sai số tích tạm
// ~ 8 phép cộng fp16 ≈ 8 · 2⁻¹¹ tương đối của tổng đoạn — nhỏ so với tổng cả K (vẫn cộng fp32).
template <int BM, int BN, bool VEC>
__global__ void __launch_bounds__(256) v5_hfma2(const __half* __restrict__ X,
                                                const __half* __restrict__ W,
                                                const __half* __restrict__ b,
                                                __half* __restrict__ Y, int M, int N, int K) {
  constexpr int TM = BM / 16, TN = BN / 16, HM = TM / 2, HN = TN / 2;
  __shared__ __align__(16) __half As[2][BK][BM], Ws[2][BK][BN];
  const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  constexpr int ROWS = BM + BN;
  __half reg[(ROWS + 255) / 256][8];
  auto gload = [&](int k0) {
#pragma unroll
    for (int i = 0; i < (ROWS + 255) / 256; ++i) {
      int r = tid + i * 256;
      const __half* P = r < BM ? X : W;
      int row = r < BM ? m0 + r : n0 + r - BM, R = r < BM ? M : N;
      if (r >= ROWS || row >= R) {
#pragma unroll
        for (int c = 0; c < 8; ++c) reg[i][c] = __float2half(0.f);
        continue;
      }
      const __half* p = P + size_t(row) * K + k0;
      if (VEC && k0 + 8 <= K) {
        uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
        const __half* hu = reinterpret_cast<const __half*>(&u);
#pragma unroll
        for (int c = 0; c < 8; ++c) reg[i][c] = hu[c];
      } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) reg[i][c] = (k0 + c < K) ? p[c] : __float2half(0.f);
      }
    }
  };
  auto sstore = [&](int buf) {
#pragma unroll
    for (int i = 0; i < (ROWS + 255) / 256; ++i) {
      int r = tid + i * 256;
      if (r < BM) {
#pragma unroll
        for (int c = 0; c < BK; ++c) As[buf][c][r] = reg[i][c];
      } else if (r < ROWS) {
#pragma unroll
        for (int c = 0; c < BK; ++c) Ws[buf][c][r - BM] = reg[i][c];
      }
    }
  };
  float acc[TM][TN] = {};
  auto compute = [&](int buf) {
    __half2 p2[TM][TN / 2];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN / 2; ++j) p2[i][j] = __float2half2_rn(0.f);
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      __half2 a2[TM], w2[TN / 2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int i = 0; i < HM; ++i) a2[h * HM + i] = __half2half2(As[buf][kk][h * (BM / 2) + ty * HM + i]);
#pragma unroll
        for (int j = 0; j < HN / 2; ++j)
          w2[h * (HN / 2) + j] = *reinterpret_cast<const __half2*>(&Ws[buf][kk][h * (BN / 2) + tx * HN + 2 * j]);
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN / 2; ++j) p2[i][j] = __hfma2(a2[i], w2[j], p2[i][j]);
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
      for (int j = 0; j < TN / 2; ++j) {
        float2 f = __half22float2(p2[i][j]);
        acc[i][2 * j] += f.x;
        acc[i][2 * j + 1] += f.y;
      }
  };
  const int ntiles = (K + BK - 1) / BK;
  gload(0);
  sstore(0);
  __syncthreads();
  for (int t = 0; t < ntiles; ++t) {
    int cur = t & 1;
    if (t + 1 < ntiles) gload((t + 1) * BK);
    compute(cur);
    if (t + 1 < ntiles) sstore(cur ^ 1);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    int m = m0 + (i / HM) * (BM / 2) + ty * HM + i % HM;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int n = n0 + (j / HN) * (BN / 2) + tx * HN + j % HN;
      if (n < N) Y[size_t(m) * N + n] = __float2half_rn(acc[i][j] + (b ? __half2float(b[n]) : 0.f));
    }
  }
}

// Chọn tile: 128×128 khi đủ block lấp 14 SM (≥ 2 block/SM), không thì 64×64.
inline bool big_tile(int M, int N) {
  long blocks = long((M + 127) / 128) * ((N + 127) / 128);
  return blocks >= 28;
}

}  // namespace gm

static bool al16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

// version 0..5; tile: 0 = tự chọn, 1 = 64×64, 2 = 128×128 (chỉ v3–v5)
torch::Tensor gemm(torch::Tensor x, torch::Tensor W, c10::optional<torch::Tensor> b,
                   int64_t version, int64_t tile) {
  TORCH_CHECK(x.is_cuda() && W.is_cuda(), "gemm: tensor phải ở GPU");
  TORCH_CHECK(x.scalar_type() == at::kHalf && W.scalar_type() == at::kHalf, "gemm: chỉ fp16");
  TORCH_CHECK(x.dim() == 2 && W.dim() == 2 && x.size(1) == W.size(1), "gemm: x [M,K], W [N,K]");
  TORCH_CHECK(version >= 0 && version <= 5, "gemm: version 0..5");
  if (b) TORCH_CHECK(b->is_cuda() && b->scalar_type() == at::kHalf && b->dim() == 1 &&
                     b->size(0) == W.size(0), "gemm: bias fp16 [N] trên GPU");
  auto xc = x.contiguous(), Wc = W.contiguous();
  const int M = int(xc.size(0)), K = int(xc.size(1)), N = int(Wc.size(0));
  auto y = torch::empty({M, N}, xc.options());
  if (M == 0 || N == 0) return y;
  if (K == 0) return b ? b->unsqueeze(0).expand({M, N}).contiguous() : y.zero_();
  auto bc = b ? c10::optional<torch::Tensor>(b->contiguous()) : c10::nullopt;
  auto X = reinterpret_cast<const __half*>(xc.data_ptr());
  auto Wp = reinterpret_cast<const __half*>(Wc.data_ptr());
  auto bp = bc ? reinterpret_cast<const __half*>(bc->data_ptr()) : nullptr;
  auto Y = reinterpret_cast<__half*>(y.data_ptr());
  auto st = at::cuda::getCurrentCUDAStream();
  bool vec = K % 8 == 0 && al16(X) && al16(Wp);
  bool big = tile == 2 || (tile == 0 && gm::big_tile(M, N));
  switch (version) {
    case 0: {
      dim3 blk(32, 8), grd((N + 31) / 32, (M + 7) / 8);
      gm::v0_naive<<<grd, blk, 0, st>>>(X, Wp, bp, Y, M, N, K);
      break;
    }
    case 1: {
      dim3 blk(32, 32), grd((N + 31) / 32, (M + 31) / 32);
      gm::v1_smem<<<grd, blk, 0, st>>>(X, Wp, bp, Y, M, N, K);
      break;
    }
    case 2: {
      dim3 grd((N + 63) / 64, (M + 63) / 64);
      gm::v2_reg<<<grd, 256, 0, st>>>(X, Wp, bp, Y, M, N, K);
      break;
    }
    default: {
      const int T = big ? 128 : 64;
      dim3 grd((N + T - 1) / T, (M + T - 1) / T);
#define L34(BMN, DB) (vec ? gm::v34<BMN, BMN, true, DB> : gm::v34<BMN, BMN, false, DB>)
#define L5(BMN) (vec ? gm::v5_hfma2<BMN, BMN, true> : gm::v5_hfma2<BMN, BMN, false>)
      if (version == 3) {
        auto k = big ? L34(128, false) : L34(64, false);
        k<<<grd, 256, 0, st>>>(X, Wp, bp, Y, M, N, K);
      } else if (version == 4) {
        auto k = big ? L34(128, true) : L34(64, true);
        k<<<grd, 256, 0, st>>>(X, Wp, bp, Y, M, N, K);
      } else {
        auto k = big ? L5(128) : L5(64);
        k<<<grd, 256, 0, st>>>(X, Wp, bp, Y, M, N, K);
      }
#undef L34
#undef L5
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
