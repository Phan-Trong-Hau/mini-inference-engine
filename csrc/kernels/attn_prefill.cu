// Prefill attention kiểu FlashAttention v1 (khối 10, tuần 20), không Tensor Core, đọc K/V thẳng
// từ pool KV phân trang. Không bao giờ tạo ma trận điểm n×n: mỗi block giữ BQ hàng query, quét
// K/V theo tile 32 khoá, giữ max m và tổng l chạy (online softmax) cho từng hàng.
//
//   q        [T, H, D] fp16, batch phẳng; chuỗi b có token cu_q[b] .. cu_q[b+1]−1
//   k/v pool [num_slots, KVH, D] fp16 (K/V của token mới ĐÃ được ghi vào pool trước khi gọi)
//   o        [T, H, D] fp16
// Token mới thứ i của chuỗi b ở vị trí tuyệt đối qp = ctx_b − n_b + i, nhìn được khoá kp ≤ qp
// (causal). Chuỗi decode (n = 1) cũng chạy được (một hàng) → batch trộn prefill + decode.
//
// Lưới (⌈max_n / BQ⌉, H, B); 4 warp; warp w giữ R = BQ/4 hàng (w·R .. w·R+R−1) trong thanh ghi.
// Mỗi tile 32 khoá:
//   1. cả block nạp K, V của 32 khoá vào shared (fp32; K đệm +1 cột chống xung đột bank).
//   2. điểm: lane l lo khoá l; với từng đoạn 32 chiều, nạp k_s[l][đoạn] vào thanh ghi một lần
//      rồi dùng cho cả R hàng (q đọc broadcast float4) — 1 LDS.128 cho 4 FFMA.
//   3. online softmax từng hàng (max/tổng qua shuffle).
//   4. o += p·V: duyệt 32 khoá, nạp v_s[t][chiều của lane] một lần cho cả R hàng, p_t lấy
//      bằng shuffle từ lane t.
// GQA: head h đọc head KV h / G. Tràn fp16: Q·K tính fp32, q nhân sẵn 1/√D.
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cfloat>

namespace ap {

constexpr int WARPS = 4, KT = 32;

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

template <int D, int BQ>
__global__ void __launch_bounds__(WARPS * 32) prefill_kernel(
    const __half* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    const int* __restrict__ cu_q, const int* __restrict__ ctx_lens,
    const int* __restrict__ block_tables, __half* __restrict__ o, int H, int KVH, int max_blocks,
    int bs, float scale) {
  constexpr int R = BQ / WARPS, DL = D / 32;
  const int b = blockIdx.z, h = blockIdx.y, tile = blockIdx.x;
  const int q0 = cu_q[b], n = cu_q[b + 1] - q0, ctx = ctx_lens[b];
  if (tile * BQ >= n) return;  // cả block thoát cùng lúc: không vướng __syncthreads
  const int G = H / KVH, kvh = h / G;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int* bt = block_tables + size_t(b) * max_blocks;

  __shared__ __align__(16) float qs[BQ][D];
  __shared__ float ks[KT][D + 1];
  __shared__ __align__(16) float vs[KT][D];

  for (int i = threadIdx.x; i < BQ * D; i += blockDim.x) {
    int r = i / D, d = i % D, qi = tile * BQ + r;
    qs[r][d] = qi < n ? __half2float(q[(size_t(q0 + qi) * H + h) * D + d]) * scale : 0.f;
  }

  float m[R], l[R], acc[R][DL];
  int qp[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    m[r] = -FLT_MAX;
    l[r] = 0.f;
    const int qi = tile * BQ + warp * R + r;
    qp[r] = qi < n ? ctx - n + qi : -1;  // −1: hàng đệm, không nhìn khoá nào
#pragma unroll
    for (int j = 0; j < DL; ++j) acc[r][j] = 0.f;
  }
  // khoá cuối cần nhìn của cả block: vị trí của query cuối trong tile
  const int last_q = min(n, (tile + 1) * BQ) - 1;
  const int kend = ctx - n + last_q + 1;

  for (int k0 = 0; k0 < kend; k0 += KT) {
    __syncthreads();  // tile trước dùng xong ks/vs (và qs đã ghi xong ở vòng đầu)
    // nạp 32 khoá: mỗi lệnh 16 byte = 8 half; KT·D/8 lệnh cho K và cho V
    for (int i = threadIdx.x; i < KT * D / 8; i += blockDim.x) {
      const int t = i / (D / 8), c = i % (D / 8), kp = k0 + t;
      float kf[8], vf[8];
      if (kp < kend) {
        const size_t row = (size_t(bt[kp / bs]) * bs + kp % bs) * KVH + kvh;
        uint4 ku = __ldg(reinterpret_cast<const uint4*>(kc + row * D) + c);
        uint4 vu = __ldg(reinterpret_cast<const uint4*>(vc + row * D) + c);
        const __half2* kh = reinterpret_cast<const __half2*>(&ku);
        const __half2* vh = reinterpret_cast<const __half2*>(&vu);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float2 a = __half22float2(kh[j]), bb = __half22float2(vh[j]);
          kf[2 * j] = a.x; kf[2 * j + 1] = a.y;
          vf[2 * j] = bb.x; vf[2 * j + 1] = bb.y;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) kf[j] = vf[j] = 0.f;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        ks[t][c * 8 + j] = kf[j];
        vs[t][c * 8 + j] = vf[j];
      }
    }
    __syncthreads();

    // 2. điểm cho R hàng × khoá của lane
    float sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) sc[r] = 0.f;
#pragma unroll
    for (int dc = 0; dc < D; dc += 32) {
      float kr[32];
#pragma unroll
      for (int d = 0; d < 32; ++d) kr[d] = ks[lane][dc + d];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float* qr = &qs[warp * R + r][dc];
#pragma unroll
        for (int d = 0; d < 32; d += 4) {
          float4 a = *reinterpret_cast<const float4*>(qr + d);
          sc[r] += a.x * kr[d] + a.y * kr[d + 1] + a.z * kr[d + 2] + a.w * kr[d + 3];
        }
      }
    }
    // 3. online softmax từng hàng
    const int kp = k0 + lane;
    float p[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const bool ok = kp <= qp[r];  // causal (+ hàng đệm qp = −1 không nhìn gì)
      float x = ok ? sc[r] : -FLT_MAX;
      float mn = fmaxf(m[r], wmax(x));
      p[r] = ok ? __expf(x - mn) : 0.f;
      float corr = mn == -FLT_MAX ? 1.f : __expf(m[r] - mn);
      l[r] = l[r] * corr + wsum(p[r]);
      m[r] = mn;
#pragma unroll
      for (int j = 0; j < DL; ++j) acc[r][j] *= corr;
    }
    // 4. o += p·V
    const int nt = min(KT, kend - k0);
    for (int t = 0; t < nt; ++t) {
      float v[DL];
#pragma unroll
      for (int j = 0; j < DL; ++j) v[j] = vs[t][lane * DL + j];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float pt = __shfl_sync(0xffffffffu, p[r], t);
#pragma unroll
        for (int j = 0; j < DL; ++j) acc[r][j] = fmaf(pt, v[j], acc[r][j]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int qi = tile * BQ + warp * R + r;
    if (qi >= n) continue;
    const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
#pragma unroll
    for (int j = 0; j < DL; ++j)
      o[(size_t(q0 + qi) * H + h) * D + lane * DL + j] = __float2half_rn(acc[r][j] * inv);
  }
}

}  // namespace ap

torch::Tensor attn_prefill(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
                           torch::Tensor cu_q, torch::Tensor ctx_lens, torch::Tensor block_tables,
                           int64_t block_size, int64_t max_n, double scale) {
  TORCH_CHECK(q.is_cuda() && kc.is_cuda() && vc.is_cuda(), "attn_prefill: tensor ở GPU");
  TORCH_CHECK(q.scalar_type() == at::kHalf && kc.scalar_type() == at::kHalf &&
              vc.scalar_type() == at::kHalf, "attn_prefill: fp16");
  TORCH_CHECK(q.dim() == 3 && kc.dim() == 3 && vc.sizes() == kc.sizes(), "attn_prefill: shape");
  TORCH_CHECK(cu_q.scalar_type() == at::kInt && ctx_lens.scalar_type() == at::kInt &&
              block_tables.scalar_type() == at::kInt, "attn_prefill: chỉ số int32");
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous(), "attn_prefill: pool KV phải liền");
  auto qc = q.contiguous();
  auto cq = cu_q.contiguous(), cl = ctx_lens.contiguous(), bt = block_tables.contiguous();
  const int H = qc.size(1), D = qc.size(2), KVH = kc.size(1), B = cl.size(0);
  TORCH_CHECK(kc.size(2) == D && H % KVH == 0 && (D == 64 || D == 128),
              "attn_prefill: D ∈ {64, 128}, H chia hết KVH");
  TORCH_CHECK(cq.size(0) == B + 1 && bt.size(0) == B, "attn_prefill: B không khớp");
  auto o = torch::empty_like(qc);
  if (B == 0 || qc.size(0) == 0 || max_n <= 0) return o;
  auto st = at::cuda::getCurrentCUDAStream();
  auto args = [&](auto kern, int BQ) {
    dim3 grid((max_n + BQ - 1) / BQ, H, B);
    kern<<<grid, ap::WARPS * 32, 0, st>>>(
        reinterpret_cast<const __half*>(qc.data_ptr()), reinterpret_cast<const __half*>(kc.data_ptr()),
        reinterpret_cast<const __half*>(vc.data_ptr()), cq.data_ptr<int>(), cl.data_ptr<int>(),
        bt.data_ptr<int>(), reinterpret_cast<__half*>(o.data_ptr()), H, KVH, int(bt.size(1)),
        int(block_size), float(scale));
  };
  if (D == 64) args(ap::prefill_kernel<64, 32>, 32);
  else args(ap::prefill_kernel<128, 16>, 16);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return o;
}
