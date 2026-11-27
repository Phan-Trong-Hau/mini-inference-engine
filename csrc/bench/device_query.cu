// In thông số thiết bị dạng JSON. Tương đương deviceQuery của cuda-samples, rút gọn.
#include "../common.cuh"

int main() {
  int dev = 0;
  cudaDeviceProp p;
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  auto attr = [&](cudaDeviceAttr a) {
    int v = 0;
    cudaDeviceGetAttribute(&v, a, dev);  // CUDA 13 bỏ clockRate khỏi cudaDeviceProp
    return v;
  };
  int drv = 0, rt = 0;
  CUDA_CHECK(cudaDriverGetVersion(&drv));
  CUDA_CHECK(cudaRuntimeGetVersion(&rt));
  std::printf("{\n");
  std::printf("  \"name\": \"%s\",\n", p.name);
  std::printf("  \"compute_capability\": \"%d.%d\",\n", p.major, p.minor);
  std::printf("  \"sm_count\": %d,\n", p.multiProcessorCount);
  std::printf("  \"sm_clock_max_khz\": %d,\n", attr(cudaDevAttrClockRate));
  std::printf("  \"mem_clock_max_khz\": %d,\n", attr(cudaDevAttrMemoryClockRate));
  std::printf("  \"mem_bus_width_bits\": %d,\n", attr(cudaDevAttrGlobalMemoryBusWidth));
  std::printf("  \"global_mem_bytes\": %zu,\n", p.totalGlobalMem);
  std::printf("  \"l2_bytes\": %d,\n", p.l2CacheSize);
  std::printf("  \"shared_per_sm_bytes\": %zu,\n", p.sharedMemPerMultiprocessor);
  std::printf("  \"shared_per_block_bytes\": %zu,\n", p.sharedMemPerBlock);
  std::printf("  \"shared_per_block_optin_bytes\": %zu,\n", p.sharedMemPerBlockOptin);
  std::printf("  \"regs_per_sm\": %d,\n", p.regsPerMultiprocessor);
  std::printf("  \"regs_per_block\": %d,\n", p.regsPerBlock);
  std::printf("  \"warp_size\": %d,\n", p.warpSize);
  std::printf("  \"max_threads_per_sm\": %d,\n", p.maxThreadsPerMultiProcessor);
  std::printf("  \"max_threads_per_block\": %d,\n", p.maxThreadsPerBlock);
  std::printf("  \"max_blocks_per_sm\": %d,\n", p.maxBlocksPerMultiProcessor);
  std::printf("  \"driver_version\": %d,\n", drv);
  std::printf("  \"runtime_version\": %d\n", rt);
  std::printf("}\n");
  return 0;
}
