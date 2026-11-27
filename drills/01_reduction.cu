// Bài 1 (mục tiêu ≤ 45 phút): tổng một mảng float lớn, đạt ≥ 80% băng thông DRAM (~150 GB/s).
// Gợi ý cấu trúc: grid-stride + float4, warp shuffle, shared cho tổng mỗi warp, atomicAdd mỗi block.
//   make -C drills 01 && build/drills/01      (đáp án: make -C drills SOL=1 01 && build/drills/01_sol)
#include "harness.cuh"

// TODO: viết kernel. out đã được đặt 0 trước mỗi lần gọi.
__global__ void reduce_sum(const float* x, int n, float* out) {
  // ...
}

void launch(const float* x, int n, float* out) {
  // TODO: chọn grid/block.
  reduce_sum<<<1, 32>>>(x, n, out);
}

#include "main_01.inc"
