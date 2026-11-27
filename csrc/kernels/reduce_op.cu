// Bọc reduce.cu cho PyTorch: tổng một tensor float32 bằng phiên bản 0..4.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "reduce.cu"

torch::Tensor reduce_sum(torch::Tensor x, int64_t version) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat, "reduce_sum: cần float32 trên GPU");
  TORCH_CHECK(version >= 0 && version <= 4, "reduce_sum: version 0..4");
  auto xc = x.contiguous();
  auto out = torch::empty({}, x.options());
  reduce::launch(int(version), xc.data_ptr<float>(), size_t(xc.numel()), out.data_ptr<float>(),
                 at::cuda::getCurrentCUDAStream());
  return out;
}
