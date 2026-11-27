int main() {
  const int n = (1 << 26) + 3;  // lẻ: bắt lỗi phần đuôi
  auto h = rand_vec(n, 1);
  double ref = 0;
  for (float v : h) ref += v;
  float *dx, *dout;
  CK(cudaMalloc(&dx, (size_t)n * 4));
  CK(cudaMalloc(&dout, 4));
  CK(cudaMemcpy(dx, h.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
  float ms = time_ms([&] {
    cudaMemsetAsync(dout, 0, 4);
    launch(dx, n, dout);
  });
  float got;
  CK(cudaMemcpy(&got, dout, 4, cudaMemcpyDeviceToHost));
  std::printf("%.3f ms, %.1f GB/s\n", ms, n * 4.0 / ms / 1e6);
  return check({got}, {(float)ref}, 0.5f, 1e-4f, "reduction");
}
