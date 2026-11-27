static int one(int M, int N, int K, bool timed) {
  auto a = rand_vec((size_t)M * K, M), b = rand_vec((size_t)K * N, N + 1);
  std::vector<float> ref((size_t)M * N, 0.f);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k) {
      float av = a[(size_t)m * K + k];
      for (int n = 0; n < N; ++n) ref[(size_t)m * N + n] += av * b[(size_t)k * N + n];
    }
  float *da, *db, *dc;
  CK(cudaMalloc(&da, a.size() * 4));
  CK(cudaMalloc(&db, b.size() * 4));
  CK(cudaMalloc(&dc, ref.size() * 4));
  CK(cudaMemcpy(da, a.data(), a.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(dc, 0xff, ref.size() * 4));
  float ms = time_ms([&] { launch(da, db, dc, M, N, K); }, timed ? 10 : 1);
  std::vector<float> got(ref.size());
  CK(cudaMemcpy(got.data(), dc, ref.size() * 4, cudaMemcpyDeviceToHost));
  if (timed) std::printf("%dx%dx%d %.3f ms, %.0f GFLOP/s\n", M, N, K, ms, 2.0 * M * N * K / ms / 1e6);
  char name[64];
  std::snprintf(name, sizeof name, "gemm %dx%dx%d", M, N, K);
  CK(cudaFree(da)); CK(cudaFree(db)); CK(cudaFree(dc));
  return check(got, ref, 1e-3f, 1e-3f, name);
}

int main() {
  return (one(1, 1, 1, false) + one(67, 129, 33, false) + one(1024, 1024, 1024, true)) ? 1 : 0;
}
