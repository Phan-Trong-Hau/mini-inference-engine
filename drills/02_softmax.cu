// Bài 2 (≤ 45 phút): softmax theo hàng, x [rows, cols] fp32, ổn định số (trừ max).
// Mục tiêu: đúng cả cols = 1, 7, 151936; ≥ 100 GB/s (đếm 8 byte/phần tử) ở [4096, 4096] — đáp án 3 lượt đạt ~106.
//   make -C drills 02 && build/drills/02
#include "harness.cuh"

__global__ void softmax_rows(const float* x, float* y, int rows, int cols) {
  // TODO
}

void launch(const float* x, float* y, int rows, int cols) {
  softmax_rows<<<rows, 32>>>(x, y, rows, cols);  // TODO
}

#include "main_02.inc"
