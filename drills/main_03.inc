static int one(int N, int K, bool timed) {
  auto fw = rand_vec((size_t)N * K, N + K), fx = rand_vec(K, 7);
  std::vector<half> hw(fw.size()), hx(K);
  for (size_t i = 0; i < fw.size(); ++i) { hw[i] = __float2half(fw[i]); fw[i] = __half2float(hw[i]); }
  for (int i = 0; i < K; ++i) { hx[i] = __float2half(fx[i]); fx[i] = __half2float(hx[i]); }
  std::vector<float> ref(N);
  for (int r = 0; r < N; ++r) {
    double s = 0;
    for (int k = 0; k < K; ++k) s += (double)fw[(size_t)r * K + k] * fx[k];
    ref[r] = (float)s;
  }
  half *dw, *dx;
  float* dy;
  CK(cudaMalloc(&dw, hw.size() * 2));
  CK(cudaMalloc(&dx, K * 2));
  CK(cudaMalloc(&dy, N * 4));
  CK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dx, hx.data(), K * 2, cudaMemcpyHostToDevice));
  float ms = time_ms([&] { launch(dw, dx, dy, N, K); }, timed ? 50 : 1);
  std::vector<float> got(N);
  CK(cudaMemcpy(got.data(), dy, N * 4, cudaMemcpyDeviceToHost));
  if (timed) std::printf("[%d x %d] %.1f µs, %.1f GB/s\n", N, K, ms * 1e3, hw.size() * 2.0 / ms / 1e6);
  char name[64];
  std::snprintf(name, sizeof name, "gemv %dx%d", N, K);
  CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dy));
  return check(got, ref, 1e-2f, 1e-3f, name);
}

int main() { return (one(37, 13, false) + one(129, 1001, false) + one(4864, 896, true)) ? 1 : 0; }
