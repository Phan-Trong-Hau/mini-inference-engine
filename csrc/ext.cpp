// Điểm gắn kernel CUDA tự viết vào Python (torch.utils.cpp_extension). Xem engine/ops.py.
#include <torch/extension.h>

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps);
torch::Tensor softmax(torch::Tensor x, bool online);
torch::Tensor reduce_sum(torch::Tensor x, int64_t version);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rmsnorm", &rmsnorm, "RMSNorm (fp16/fp32, tích luỹ fp32)");
  m.def("softmax", &softmax, "Softmax chiều cuối (online=True: một lượt tính max+tổng)");
  m.def("reduce_sum", &reduce_sum, "Tổng float32, version 0..4");
}
