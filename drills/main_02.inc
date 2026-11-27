static int one(int rows, int cols, bool timed) {
  auto h = rand_vec((size_t)rows * cols, rows * 31 + cols, 20.f);  // ±20: exp tràn nếu không trừ max
  std::vector<float> ref(h.size());
  for (int r = 0; r < rows; ++r) {
    const float* x = &h[(size_t)r * cols];
    float m = -INFINITY;
    for (int c = 0; c < cols; ++c) m = std::max(m, x[c]);
    double s = 0;
    for (int c = 0; c < cols; ++c) s += std::exp((double)x[c] - m);
    for (int c = 0; c < cols; ++c) ref[(size_t)r * cols + c] = std::exp((double)x[c] - m) / s;
  }
  float *dx, *dy;
  CK(cudaMalloc(&dx, h.size() * 4));
  CK(cudaMalloc(&dy, h.size() * 4));
  CK(cudaMemcpy(dx, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
  float ms = time_ms([&] { launch(dx, dy, rows, cols); }, timed ? 20 : 1);
  std::vector<float> got(h.size());
  CK(cudaMemcpy(got.data(), dy, h.size() * 4, cudaMemcpyDeviceToHost));
  if (timed) std::printf("[%d,%d] %.3f ms, %.1f GB/s\n", rows, cols, ms, h.size() * 8.0 / ms / 1e6);
  char name[64];
  std::snprintf(name, sizeof name, "softmax [%d,%d]", rows, cols);
  CK(cudaFree(dx));
  CK(cudaFree(dy));
  return check(got, ref, 1e-6f, 1e-4f, name);
}

int main() {
  int bad = one(3, 1, false) + one(5, 7, false) + one(2, 151936, false) + one(4096, 4096, true);
  return bad ? 1 : 0;
}
