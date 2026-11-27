// Bài 4 (≤ 45 phút): C[M,N] = A[M,K] · B[K,N], fp32, hàng liền. Tiled shared + register tiling.
// Mục tiêu: đúng mọi shape (cả không chia hết tile); ≥ 1 000 GFLOP/s ở 1024³ (trần FFMA ~3 150; đáp án 4x4/luồng ~1 100, GEMM v3 khối 8 ~2 300).
//   make -C drills 04 && build/drills/04
#include "harness.cuh"

__global__ void gemm(const float* A, const float* B, float* C, int M, int N, int K) {
  // TODO
}

void launch(const float* A, const float* B, float* C, int M, int N, int K) {
  dim3 b(16, 16), g((N + 15) / 16, (M + 15) / 16);  // TODO
  gemm<<<g, b>>>(A, B, C, M, N, K);
}

#include "main_04.inc"
