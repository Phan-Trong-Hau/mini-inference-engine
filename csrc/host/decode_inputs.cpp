// Dựng đầu vào của CUDA Graph decode bằng C++ (khối 17, tuần 36).
//
// Bản Python (engine/graphs.py, Q2) mỗi bước: 3 list comprehension + torch.tensor (ids, pos, slot),
// một torch.full cho block table rồi MỘT torch.tensor + gán lát cho MỖI chuỗi, rồi 5 lần copy_.
// bench.host_overhead: 0,60 ms (B = 1) → 2,34 ms (B = 32) mỗi bước, trong lúc GPU ngồi chờ.
// Ở đây: một lời gọi ghi thẳng vào 5 bộ đệm host PINNED (con trỏ thô), Python chỉ còn phát 5 lần
// chép H2D bất đồng bộ. Không phụ thuộc CUDA (biên dịch như extension CPU thuần, vài giây).
#include <torch/extension.h>

#include <vector>

// last_tok[i], ctx[i] (gồm token mới), tables[i] (block table của chuỗi i), cho n chuỗi thật;
// hàng n..B-1 là đệm: token 0, vị trí 0, slot rác, block rác, ctx 1.
void fill_decode_inputs(const std::vector<int64_t>& last_tok, const std::vector<int64_t>& ctx,
                        const std::vector<std::vector<int32_t>>& tables, int64_t bs,
                        int64_t dummy_block, int64_t dummy_slot, torch::Tensor ids,
                        torch::Tensor pos, torch::Tensor slot, torch::Tensor bt,
                        torch::Tensor lens) {
  const int64_t n = int64_t(last_tok.size());
  const int64_t B = ids.size(0), nb = bt.size(1);
  TORCH_CHECK(int64_t(ctx.size()) == n && int64_t(tables.size()) == n && n <= B,
              "fill_decode_inputs: số chuỗi không khớp");
  TORCH_CHECK(!ids.is_cuda() && ids.scalar_type() == at::kLong && pos.scalar_type() == at::kLong &&
              slot.scalar_type() == at::kLong && bt.scalar_type() == at::kInt &&
              lens.scalar_type() == at::kInt && bt.is_contiguous(),
              "fill_decode_inputs: bộ đệm host sai kiểu");
  auto* pi = ids.data_ptr<int64_t>();
  auto* pp = pos.data_ptr<int64_t>();
  auto* ps = slot.data_ptr<int64_t>();
  auto* pb = bt.data_ptr<int32_t>();
  auto* pl = lens.data_ptr<int32_t>();
  for (int64_t i = 0; i < B; ++i) {
    int32_t* row = pb + i * nb;
    if (i < n) {
      const int64_t c = ctx[i];
      const auto& t = tables[i];
      const int64_t blk = (c - 1) / bs;
      TORCH_CHECK(c >= 1 && blk < int64_t(t.size()), "fill_decode_inputs: block table thiếu");
      pi[i] = last_tok[i];
      pp[i] = c - 1;
      ps[i] = int64_t(t[blk]) * bs + (c - 1) % bs;
      pl[i] = int32_t(c);
      const int64_t m = std::min<int64_t>(nb, int64_t(t.size()));
      for (int64_t j = 0; j < m; ++j) row[j] = t[j];
      for (int64_t j = m; j < nb; ++j) row[j] = int32_t(dummy_block);
    } else {
      pi[i] = 0;
      pp[i] = 0;
      ps[i] = dummy_slot;
      pl[i] = 1;
      for (int64_t j = 0; j < nb; ++j) row[j] = int32_t(dummy_block);
    }
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fill_decode_inputs", &fill_decode_inputs, "Ghi đầu vào graph decode vào bộ đệm pinned");
}
