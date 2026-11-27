// Đáp án bài 4: tile 64x64, BK 16, 256 luồng, mỗi luồng 4x4 ô C; A lưu chuyển vị trong shared.
#include "harness.cuh"

constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;

__global__ void __launch_bounds__(256) gemm(const float* A, const float* B, float* C, int M, int N,
                                            int K) {
  __shared__ float sA[BK][BM], sB[BK][BN];
  int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  float acc[TM][TN] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = threadIdx.x; i < BM * BK; i += 256) {
      int r = i / BK, c = i % BK;  // A: hàng r, cột k
      int gr = bm + r, gc = k0 + c;
      sA[c][r] = (gr < M && gc < K) ? A[(size_t)gr * K + gc] : 0.f;
      int kr = i / BN, nc = i % BN;  // B: hàng k, cột n
      int gk = k0 + kr, gn = bn + nc;
      sB[kr][nc] = (gk < K && gn < N) ? B[(size_t)gk * N + gn] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = sA[k][ty * TM + i];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = sB[k][tx * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
  for (int i = 0; i < TM; ++i)
    for (int j = 0; j < TN; ++j) {
      int r = bm + ty * TM + i, c = bn + tx * TN + j;
      if (r < M && c < N) C[(size_t)r * N + c] = acc[i][j];
    }
}

void launch(const float* A, const float* B, float* C, int M, int N, int K) {
  gemm<<<dim3((N + BN - 1) / BN, (M + BM - 1) / BM), 256>>>(A, B, C, M, N, K);
}

#include "main_04.inc"
