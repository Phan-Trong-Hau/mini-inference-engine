// Khối 19: thử Tensor Core trên GTX 1650 (TU117, sm_75) bằng chứng cứ đo được.
//
// Ba phép thử:
//  (1) Thông lượng lệnh: chuỗi mma.sync.m16n8k8 fp16 (tích luỹ fp16 và fp32) dày đặc, không chạm
//      bộ nhớ — đối chiếu với trần HFMA2 đo ở khối 2 (~6,4 TFLOP/s). Trên card có Tensor Core thật
//      (T4, cùng sm_75) mma phải nhanh hơn HFMA2 vài lần; trên TU117 thì không.
//  (2) GEMM bằng WMMA (nvcuda::wmma, 16x16x16) — đúng số so với tham chiếu fp32 trên CPU.
//  (3) GEMM bằng mma.sync.m16n8k8 + ldmatrix (PTX inline) — đúng số và thời gian.
//
//   make -C csrc && build/bench/tensor_core            # in bảng + kiểm đúng
//   cuobjdump -sass build/bench/tensor_core | grep -c HMMA
#include <cuda_fp16.h>
#include <mma.h>

#include <cmath>

#include "../common.cuh"

using namespace nvcuda;

// ---------- (1) thông lượng lệnh ----------
// Mỗi warp giữ ACC bộ tích luỹ độc lập (ILP) để che độ trễ lệnh mma.
constexpr int ACC = 4;

__global__ void mma_tput_f16acc(int iters, float* out) {
  unsigned a0 = 0x3c003c00u ^ threadIdx.x, a1 = 0x3c003c00u, b0 = 0x3c003c00u;
  unsigned c[ACC][2];
#pragma unroll
  for (int k = 0; k < ACC; ++k) c[k][0] = c[k][1] = 0u;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int k = 0; k < ACC; ++k)
      asm volatile(
          "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
          : "+r"(c[k][0]), "+r"(c[k][1])
          : "r"(a0), "r"(a1), "r"(b0));
  }
  unsigned s = 0;
#pragma unroll
  for (int k = 0; k < ACC; ++k) s ^= c[k][0] ^ c[k][1];
  if (s == 0xdeadbeefu) out[0] = 1.f;
}

__global__ void mma_tput_f32acc(int iters, float* out) {
  unsigned a0 = 0x3c003c00u ^ threadIdx.x, a1 = 0x3c003c00u, b0 = 0x3c003c00u;
  float c[ACC][4];
#pragma unroll
  for (int k = 0; k < ACC; ++k) c[k][0] = c[k][1] = c[k][2] = c[k][3] = 0.f;
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int k = 0; k < ACC; ++k)
      asm volatile(
          "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
          "{%0,%1,%2,%3};\n"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a0), "r"(a1), "r"(b0));
  }
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < ACC; ++k) s += c[k][0] + c[k][1] + c[k][2] + c[k][3];
  if (s == -1.f) out[0] = s;
}

__global__ void hfma2_tput(int iters, float* out) {
  __half2 x[8];
  __half2 a = __floats2half2_rn(0.999f, 0.999f), b = __floats2half2_rn(1e-3f, 1e-3f);
#pragma unroll
  for (int k = 0; k < 8; ++k) x[k] = __floats2half2_rn(threadIdx.x * 1e-3f, k * 1e-2f);
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = __hfma2(x[k], a, b);
  }
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) s += __low2float(x[k]);
  if (s == -1.f) out[0] = s;
}

// ---------- (2) GEMM WMMA: C[M,N] (fp32) = A[M,K] (fp16, hàng) · B[K,N] (fp16, hàng) ----------
// Mỗi warp tính một ô 16x16, đọc thẳng từ global (bản tham chiếu đúng, không tối ưu).
__global__ void gemm_wmma(const half* A, const half* B, float* C, int M, int N, int K) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int tiles_n = N / 16;
  int tm = warp / tiles_n, tn = warp % tiles_n;
  if (tm * 16 >= M) return;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
  wmma::fill_fragment(fc, 0.f);
  for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(fa, A + (size_t)tm * 16 * K + k, K);
    wmma::load_matrix_sync(fb, B + (size_t)k * N + tn * 16, N);
    wmma::mma_sync(fc, fa, fb, fc);
  }
  wmma::store_matrix_sync(C + (size_t)tm * 16 * N + tn * 16, fc, N, wmma::mem_row_major);
}

// ---------- (3) GEMM mma.sync m16n8k8 + ldmatrix ----------
// Block 128 luồng = 4 warp, tile block 64x64, mỗi warp 32x32 (2x4 ô m16n8), BK = 32.
// A [M,K] hàng; Bt = B chuyển vị [N,K] hàng (để toán hạng B "col" nạp bằng ldmatrix không .trans).
// Shared đệm thêm 8 half mỗi hàng để 8 địa chỉ hàng của ldmatrix rơi vào 8 nhóm bank khác nhau.
constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;

__device__ __forceinline__ unsigned smem_u32(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__global__ void __launch_bounds__(128) gemm_mma(const half* A, const half* Bt, float* C, int M,
                                                 int N, int K) {
  __shared__ __align__(16) half sA[BM][BK + PAD];
  __shared__ __align__(16) half sB[BN][BK + PAD];
  int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  int wm = (warp / 2) * 32, wn = (warp % 2) * 32;
  int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  float acc[2][4][4] = {};

  for (int k0 = 0; k0 < K; k0 += BK) {
    // 64x32 half = 256 vector 16 byte; 128 luồng → 2 vector/luồng cho mỗi ma trận.
    for (int v = tid; v < BM * BK / 8; v += 128) {
      int r = v / (BK / 8), c = (v % (BK / 8)) * 8;
      *reinterpret_cast<int4*>(&sA[r][c]) =
          *reinterpret_cast<const int4*>(A + (size_t)(bm + r) * K + k0 + c);
      *reinterpret_cast<int4*>(&sB[r][c]) =
          *reinterpret_cast<const int4*>(Bt + (size_t)(bn + r) * K + k0 + c);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk += 8) {
      unsigned a[2][2], b[4];
      // A 16x8: ldmatrix.x2 — luồng 0..15 trỏ hàng 0..15 của ô (8 half = 16 byte mỗi hàng).
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const half* p = &sA[wm + i * 16 + (lane % 16)][kk];
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(a[i][0]), "=r"(a[i][1])
                     : "r"(smem_u32(p)));
      }
      // B 8x8 (col) cho 4 ô n: ldmatrix.x4 — luồng 8j..8j+7 trỏ hàng n của ô j.
      {
        const half* p = &sB[wn + (lane / 8) * 8 + (lane % 8)][kk];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
                     : "r"(smem_u32(p)));
      }
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          asm volatile(
              "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
              "{%0,%1,%2,%3};\n"
              : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
              : "r"(a[i][0]), "r"(a[i][1]), "r"(b[j]));
    }
    __syncthreads();
  }
  // Bố trí fragment C của m16n8: luồng l giữ (hàng l/4, cột 2·(l%4)+{0,1}) và hàng +8.
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int r = bm + wm + i * 16 + lane / 4, c = bn + wn + j * 8 + 2 * (lane % 4);
      C[(size_t)r * N + c] = acc[i][j][0];
      C[(size_t)r * N + c + 1] = acc[i][j][1];
      C[(size_t)(r + 8) * N + c] = acc[i][j][2];
      C[(size_t)(r + 8) * N + c + 1] = acc[i][j][3];
    }
}

// ---------- (4) GEMM HFMA2 cùng bố trí block (đối chứng không Tensor Core) ----------
// Mỗi luồng 4x8 ô C, tích luỹ fp32 bằng FFMA từ half chuyển đổi — đơn giản, để so cùng điều kiện.
__global__ void __launch_bounds__(128) gemm_fma(const half* A, const half* Bt, float* C, int M,
                                                 int N, int K) {
  __shared__ float sA[BK][BM + 4];
  __shared__ float sB[BK][BN + 4];
  int tid = threadIdx.x;
  int ty = tid / 8, tx = tid % 8;  // 16 x 8 luồng, mỗi luồng 4 hàng x 8 cột
  int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  float acc[4][8] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int v = tid; v < BM * BK; v += 128) {
      int r = v / BK, c = v % BK;
      sA[c][r] = __half2float(A[(size_t)(bm + r) * K + k0 + c]);
      sB[c][r] = __half2float(Bt[(size_t)(bn + r) * K + k0 + c]);
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < BK; ++k) {
      float a[4], b[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i] = sA[k][ty * 4 + i];
#pragma unroll
      for (int j = 0; j < 8; ++j) b[j] = sB[k][tx * 8 + j];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 8; ++j) C[(size_t)(bm + ty * 4 + i) * N + bn + tx * 8 + j] = acc[i][j];
}

static float time_ms(void (*launch)(void*), void* arg, int reps = 10) {
  cudaEvent_t s, e;
  CUDA_CHECK(cudaEventCreate(&s));
  CUDA_CHECK(cudaEventCreate(&e));
  launch(arg);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> t;
  for (int r = 0; r < reps; ++r) {
    CUDA_CHECK(cudaEventRecord(s));
    launch(arg);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    t.push_back(ms);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

struct G {
  const half *A, *B, *Bt;
  float* C;
  int M, N, K, kind;
};

static void launch_gemm(void* p) {
  G* g = static_cast<G*>(p);
  if (g->kind == 0) {
    int warps = (g->M / 16) * (g->N / 16);
    gemm_wmma<<<(warps * 32 + 127) / 128, 128>>>(g->A, g->B, g->C, g->M, g->N, g->K);
  } else if (g->kind == 1) {
    gemm_mma<<<dim3(g->N / BN, g->M / BM), 128>>>(g->A, g->Bt, g->C, g->M, g->N, g->K);
  } else {
    gemm_fma<<<dim3(g->N / BN, g->M / BM), 128>>>(g->A, g->Bt, g->C, g->M, g->N, g->K);
  }
  CUDA_CHECK_LAUNCH();
}

struct T {
  int kind, iters, blocks;
  float* out;
};
static void launch_tput(void* p) {
  T* t = static_cast<T*>(p);
  if (t->kind == 0) mma_tput_f16acc<<<t->blocks, 256>>>(t->iters, t->out);
  else if (t->kind == 1) mma_tput_f32acc<<<t->blocks, 256>>>(t->iters, t->out);
  else hfma2_tput<<<t->blocks, 256>>>(t->iters, t->out);
  CUDA_CHECK_LAUNCH();
}

int main() {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("GPU: %s, sm_%d%d, %d SM\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount);
  float* dout;
  CUDA_CHECK(cudaMalloc(&dout, 4));
  int blocks = prop.multiProcessorCount * 8, iters = 4096;
  // m16n8k8 = 16·8·8 FMA = 2 048 FLOP/warp-lệnh; HFMA2 = 4 FLOP/luồng-lệnh.
  double warps = blocks * 256.0 / 32;
  const char* names[3] = {"mma.sync m16n8k8 f16 acc", "mma.sync m16n8k8 f32 acc",
                          "HFMA2 (đối chứng)"};
  for (int k = 0; k < 3; ++k) {
    T t{k, iters, blocks, dout};
    float ms = time_ms(launch_tput, &t);
    double flop = (k < 2) ? warps * iters * ACC * 2048.0 : blocks * 256.0 * iters * 8 * 4.0;
    std::printf("TPUT %-28s %8.1f GFLOP/s\n", names[k], flop / ms / 1e6);
  }

  // GEMM đúng số + thời gian.
  const int M = 1024, N = 1024, K = 1024;
  std::vector<half> hA((size_t)M * K), hB((size_t)K * N), hBt((size_t)N * K);
  std::vector<float> fA((size_t)M * K), fB((size_t)K * N);
  unsigned seed = 1234;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return ((seed >> 9) & 0xffff) / 65536.f - 0.5f;
  };
  for (size_t i = 0; i < hA.size(); ++i) {
    hA[i] = __float2half(rnd());
    fA[i] = __half2float(hA[i]);
  }
  for (int k = 0; k < K; ++k)
    for (int n = 0; n < N; ++n) {
      half v = __float2half(rnd());
      hB[(size_t)k * N + n] = v;
      hBt[(size_t)n * K + k] = v;
      fB[(size_t)k * N + n] = __half2float(v);
    }
  std::vector<float> ref((size_t)M * N, 0.f);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k) {
      float a = fA[(size_t)m * K + k];
      for (int n = 0; n < N; ++n) ref[(size_t)m * N + n] += a * fB[(size_t)k * N + n];
    }
  half *dA, *dB, *dBt;
  float* dC;
  CUDA_CHECK(cudaMalloc(&dA, hA.size() * 2));
  CUDA_CHECK(cudaMalloc(&dB, hB.size() * 2));
  CUDA_CHECK(cudaMalloc(&dBt, hBt.size() * 2));
  CUDA_CHECK(cudaMalloc(&dC, ref.size() * 4));
  CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dBt, hBt.data(), hBt.size() * 2, cudaMemcpyHostToDevice));
  const char* gnames[3] = {"WMMA 16x16x16 (naive)", "mma.sync+ldmatrix 64x64", "FFMA cùng tile"};
  int bad_total = 0;
  for (int kind = 0; kind < 3; ++kind) {
    CUDA_CHECK(cudaMemset(dC, 0xff, ref.size() * 4));  // NaN: ô nào không ghi sẽ lộ ra
    G g{dA, dB, dBt, dC, M, N, K, kind};
    float ms = time_ms(launch_gemm, &g);
    std::vector<float> out(ref.size());
    CUDA_CHECK(cudaMemcpy(out.data(), dC, out.size() * 4, cudaMemcpyDeviceToHost));
    double maxerr = 0;
    int bad = 0;
    for (size_t i = 0; i < out.size(); ++i) {
      double e = std::fabs(out[i] - ref[i]);
      if (!(e <= 1e-2 + 1e-3 * std::fabs(ref[i]))) ++bad;
      if (e > maxerr || std::isnan(out[i])) maxerr = std::isnan(out[i]) ? INFINITY : e;
    }
    bad_total += bad;
    std::printf("GEMM %-26s %7.3f ms %8.1f GFLOP/s  max|err| %.2e  sai %d/%zu\n", gnames[kind],
                ms, 2.0 * M * N * K / ms / 1e6, maxerr, bad, out.size());
  }
  std::printf("%s\n", bad_total == 0 ? "KIEM DUNG: OK" : "KIEM DUNG: SAI");
  return bad_total == 0 ? 0 : 1;
}
