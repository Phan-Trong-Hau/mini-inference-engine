// Điểm gắn kernel CUDA tự viết vào Python (torch.utils.cpp_extension). Xem engine/ops.py.
#include <torch/extension.h>

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps);
torch::Tensor softmax(torch::Tensor x, bool online);
torch::Tensor reduce_sum(torch::Tensor x, int64_t version);
torch::Tensor gemv(torch::Tensor x, torch::Tensor W, c10::optional<torch::Tensor> b,
                   int64_t version, int64_t split_k);
torch::Tensor gemv_colmajor(torch::Tensor x, torch::Tensor Wt, c10::optional<torch::Tensor> b);
torch::Tensor gemm(torch::Tensor x, torch::Tensor W, c10::optional<torch::Tensor> b,
                   int64_t version, int64_t tile);
torch::Tensor attn_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
                          torch::Tensor block_tables, torch::Tensor ctx_lens, int64_t block_size,
                          int64_t max_ctx, double scale, int64_t splits);
torch::Tensor attn_prefill(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
                           torch::Tensor cu_q, torch::Tensor ctx_lens, torch::Tensor block_tables,
                           int64_t block_size, int64_t max_n, double scale);
torch::Tensor rope_kv_write(torch::Tensor qkv, torch::Tensor cos, torch::Tensor sin,
                            torch::Tensor slots, torch::Tensor kc, torch::Tensor vc, int64_t H);
torch::Tensor add_rmsnorm(torch::Tensor x, torch::Tensor d, torch::Tensor w, double eps);
torch::Tensor silu_mul(torch::Tensor gu);
torch::Tensor qgemv_int4(torch::Tensor x, torch::Tensor Wq, torch::Tensor sz,
                         c10::optional<torch::Tensor> b, int64_t G, int64_t version,
                         int64_t split_k);
torch::Tensor qgemv_int8(torch::Tensor x, torch::Tensor Wq, torch::Tensor scale,
                         c10::optional<torch::Tensor> b, int64_t version, int64_t split_k);
torch::Tensor dequant_int4(torch::Tensor Wq, torch::Tensor sz, int64_t G);
torch::Tensor dequant_int8(torch::Tensor Wq, torch::Tensor scale);
torch::Tensor sample_tokens(torch::Tensor logits, torch::Tensor temp, torch::Tensor topk,
                            torch::Tensor topp, torch::Tensor seed, torch::Tensor offset);
torch::Tensor philox_u64(torch::Tensor seed, torch::Tensor offset);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rmsnorm", &rmsnorm, "RMSNorm (fp16/fp32, tích luỹ fp32)");
  m.def("softmax", &softmax, "Softmax chiều cuối (online=True: một lượt tính max+tổng)");
  m.def("reduce_sum", &reduce_sum, "Tổng float32, version 0..4");
  m.def("gemv", &gemv, "y = x·Wᵀ + b, fp16, M ≤ 8; version 0..3; split_k 0 = tự chọn");
  m.def("gemv_colmajor", &gemv_colmajor, "GEMV với W chuyển vị [K, N] (đo coalescing)");
  m.def("gemm", &gemm, "Y = X·Wᵀ + b, fp16, version 0..5; tile 0 tự chọn / 1 64² / 2 128²");
  m.def("attn_decode", &attn_decode, "Paged decode attention, split-K (flash-decoding)");
  m.def("attn_prefill", &attn_prefill, "Prefill attention kiểu FlashAttention trên pool paged");
  m.def("rope_kv_write", &rope_kv_write, "RoPE q,k + ghi k,v vào pool (gộp)");
  m.def("add_rmsnorm", &add_rmsnorm, "x += d tại chỗ; trả RMSNorm(x)·w (gộp)");
  m.def("silu_mul", &silu_mul, "silu(g)·u từ [T, 2I] (gộp)");
  m.def("qgemv_int4", &qgemv_int4, "GEMV INT4 group-wise (khối 13); version 0 fp32, 1 HFMA2, 2/3 R=4 hàng/warp");
  m.def("qgemv_int8", &qgemv_int8, "GEMV INT8 per-channel (khối 13); version 0 fp16 x / 1 dp4a");
  m.def("dequant_int4", &dequant_int4, "Giải nén INT4 → fp16 cả ma trận");
  m.def("dequant_int8", &dequant_int8, "Giải nén INT8 → fp16 cả ma trận");
  m.def("sample_tokens", &sample_tokens, "Sampling cả batch trên GPU (khối 15)");
  m.def("philox_u64", &philox_u64, "Philox4x32-10 → u64 (test)");
}
