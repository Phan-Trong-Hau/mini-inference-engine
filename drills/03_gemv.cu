// Bài 3 (≤ 45 phút): y[N] = W[N,K] · x[K], W và x fp16 (hàng liền), tích luỹ fp32, y fp32.
// Mục tiêu: ≥ 80% băng thông ở N = 4864, K = 896 (gate/up của Qwen2.5-0.5B); đúng khi K % 8 ≠ 0.
//   make -C drills 03 && build/drills/03
#include "harness.cuh"

__global__ void gemv(const half* W, const half* x, float* y, int N, int K) {
  // TODO: một warp một hàng; nạp 16 byte khi căn được; warp shuffle cộng.
}

void launch(const half* W, const half* x, float* y, int N, int K) {
  gemv<<<N, 32>>>(W, x, y, N, K);  // TODO
}

#include "main_03.inc"
