// Paged decode attention (khối 10, tuần 21): mỗi chuỗi đúng MỘT query, K/V đọc thẳng từ pool KV
// phân trang theo block table — không gom K/V thành tensor đệm như bản tham chiếu (SDPA).
//
//   q        [B, H, D] fp16          (token mới của mỗi chuỗi, sau RoPE)
//   k/v pool [num_slots, KVH, D] fp16 slot = block_table[b][pos / bs] · bs + pos % bs
//   o        [B, H, D] fp16
//
// Lưới: (B, KVH, S). Một block xử lý MỘT head KV và cả nhóm G = H / KVH head Q dùng chung nó
// (GQA: nạp K/V một lần cho G head). S = số đoạn split-K (flash-decoding): đoạn s lo vị trí
// [s·chunk, (s+1)·chunk). S > 1 → mỗi đoạn ghi (m, l, acc) chưa chuẩn hoá vào workspace, kernel
// thứ hai gộp. S = 1 (ngữ cảnh ngắn) → ghi thẳng đầu ra (bẫy: split khi ngữ cảnh ngắn chỉ thêm
// một kernel và một lượt ghi/đọc workspace).
//
// Trong block: 4 warp, mỗi warp lấy lần lượt các tile 32 token của đoạn.
//   Điểm: lane l giữ token t0 + l, nạp trọn hàng K (D half = D/8 lệnh 16 byte), tính G tích vô
//         hướng với q (q·scale ở shared, đọc float4 broadcast). fp32 → không tràn fp16 ở Q·K.
//   Softmax online: mỗi warp giữ m[g], l[g] chạy; tile mới: m' = max(m, max tile), hệ số
//         exp(m − m'), p = exp(s − m').
//   V: lane sở hữu D/32 chiều; duyệt 32 token, p đọc từ shared (broadcast), hàng V liền nhau
//         → 32 lane đọc 1 hàng = coalesce.
//   Cuối: gộp 4 warp qua shared (cùng công thức gộp như giữa các đoạn).
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cfloat>

namespace ad {

constexpr int WARPS = 4;
constexpr int MAXG = 8;  // tối đa head Q mỗi head KV (Qwen 0.5B: 7, 1.5B: 6)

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

template <int D, int G>
__global__ void __launch_bounds__(WARPS * 32) decode_kernel(
    const __half* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    const int* __restrict__ block_tables, const int* __restrict__ ctx_lens,
    __half* __restrict__ o, float* __restrict__ part_acc, float* __restrict__ part_ml, int H,
    int KVH, int max_blocks, int bs, int chunk, float scale) {
  constexpr int DL = D / 32;  // số chiều V mỗi lane sở hữu
  const int b = blockIdx.x, kvh = blockIdx.y, s = blockIdx.z, S = gridDim.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int ctx = ctx_lens[b];
  const int beg = s * chunk, end = min(ctx, beg + chunk);
  const int* bt = block_tables + size_t(b) * max_blocks;

  __shared__ __align__(16) float qs[G][D];
  __shared__ __align__(16) float ps[WARPS][G][32];
  __shared__ float wm[WARPS][G], wl[WARPS][G];
  __shared__ float wacc[WARPS][G][D];

  for (int i = threadIdx.x; i < G * D; i += blockDim.x) {
    int g = i / D, d = i % D;
    qs[g][d] = __half2float(q[(size_t(b) * H + kvh * G + g) * D + d]) * scale;
  }
  __syncthreads();

  float m[G], l[G], acc[G][DL];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    m[g] = -FLT_MAX;
    l[g] = 0.f;
#pragma unroll
    for (int j = 0; j < DL; ++j) acc[g][j] = 0.f;
  }

  for (int t0 = beg + warp * 32; t0 < end; t0 += WARPS * 32) {
    const int t = t0 + lane;
    const bool valid = t < end;
    float sc[G];
    int row = 0;  // chỉ số hàng (slot·KVH + kvh); int đủ cho pool ≤ 2³¹/D hàng
    if (valid) row = (bt[t / bs] * bs + t % bs) * KVH + kvh;
    // Nạp V của 32 token NGAY (trước khi tính điểm): 32 lệnh nạp độc lập bay cùng lúc và độ trễ
    // DRAM bị che bởi phần tính điểm. Hàng của token i lấy bằng shuffle từ lane i (lane đó đã tra
    // block table) — không tra lại block table 32 lần. (Bản đầu nạp V trong vòng không unroll,
    // mỗi lần nạp chờ ~460 chu kỳ: 42% băng thông; xem docs/notes/attention.md.)
    const int nt = min(32, end - t0);
    __half2 vh[32][DL / 2];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int ri = __shfl_sync(0xffffffffu, row, i);
      const __half2* vr = reinterpret_cast<const __half2*>(vc + size_t(ri) * D + lane * DL);
#pragma unroll
      for (int j = 0; j < DL / 2; ++j) vh[i][j] = i < nt ? vr[j] : __float2half2_rn(0.f);
    }
    {
      const uint4* kr = reinterpret_cast<const uint4*>(kc + size_t(row) * D);
#pragma unroll
      for (int g = 0; g < G; ++g) sc[g] = 0.f;
#pragma unroll
      for (int c = 0; c < D / 8; ++c) {
        uint4 u = valid ? __ldg(kr + c) : make_uint4(0, 0, 0, 0);
        const __half2* h = reinterpret_cast<const __half2*>(&u);
        float kf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 f = __half22float2(h[i]);
          kf[2 * i] = f.x;
          kf[2 * i + 1] = f.y;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
          float4 a = *reinterpret_cast<const float4*>(&qs[g][c * 8]);
          float4 bq = *reinterpret_cast<const float4*>(&qs[g][c * 8 + 4]);
          sc[g] += a.x * kf[0] + a.y * kf[1] + a.z * kf[2] + a.w * kf[3] + bq.x * kf[4] +
                   bq.y * kf[5] + bq.z * kf[6] + bq.w * kf[7];
        }
      }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float x = valid ? sc[g] : -FLT_MAX;
      float mn = fmaxf(m[g], wmax(x));
      float p = valid ? __expf(x - mn) : 0.f;
      float corr = __expf(m[g] - mn);
      l[g] = l[g] * corr + wsum(p);
      m[g] = mn;
#pragma unroll
      for (int j = 0; j < DL; ++j) acc[g][j] *= corr;
      ps[warp][g][lane] = p;
    }
    __syncwarp();
    // p đọc 4 token một lần (LDS.128 broadcast): ncu bản đầu — stall short_scoreboard (chờ shared)
    // đứng đầu, vì 7 × 32 lệnh LDS vô hướng mỗi tile chỉ để lấy p. Token ngoài [0, nt) có p = 0
    // và vh = 0 nên không cần nhánh.
#pragma unroll
    for (int i0 = 0; i0 < 32; i0 += 4) {
      float4 p4[G];
#pragma unroll
      for (int g = 0; g < G; ++g) p4[g] = *reinterpret_cast<const float4*>(&ps[warp][g][i0]);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float vf[DL];
#pragma unroll
        for (int j = 0; j < DL / 2; ++j) {
          float2 f = __half22float2(vh[i0 + u][j]);
          vf[2 * j] = f.x;
          vf[2 * j + 1] = f.y;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
          const float p = u == 0 ? p4[g].x : u == 1 ? p4[g].y : u == 2 ? p4[g].z : p4[g].w;
#pragma unroll
          for (int j = 0; j < DL; ++j) acc[g][j] = fmaf(p, vf[j], acc[g][j]);
        }
      }
    }
    __syncwarp();
  }

  // gộp 4 warp: M = max m_w; L = Σ l_w·e^{m_w − M}; ACC = Σ acc_w·e^{m_w − M}
#pragma unroll
  for (int g = 0; g < G; ++g) {
    if (lane == 0) {
      wm[warp][g] = m[g];
      wl[warp][g] = l[g];
    }
#pragma unroll
    for (int j = 0; j < DL; ++j) wacc[warp][g][lane * DL + j] = acc[g][j];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < G * D; i += blockDim.x) {
    const int g = i / D, d = i % D;
    float M = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) M = fmaxf(M, wm[w][g]);
    float L = 0.f, A = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      float e = wm[w][g] == -FLT_MAX ? 0.f : __expf(wm[w][g] - M);
      L += wl[w][g] * e;
      A += wacc[w][g][d] * e;
    }
    const int h = kvh * G + g;
    if (S == 1) {
      o[(size_t(b) * H + h) * D + d] = __float2half_rn(L > 0.f ? A / L : 0.f);
    } else {
      size_t pi = (size_t(b) * H + h) * S + s;
      part_acc[pi * D + d] = A;
      if (d == 0) {
        part_ml[pi * 2] = M;
        part_ml[pi * 2 + 1] = L;
      }
    }
  }
}

// gộp S đoạn: lưới (B, H), D luồng
__global__ void combine_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_ml,
                               __half* __restrict__ o, int H, int S, int D) {
  const int b = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const size_t base = (size_t(b) * H + h) * S;
  float M = -FLT_MAX;
  for (int s = 0; s < S; ++s) M = fmaxf(M, part_ml[(base + s) * 2]);
  float L = 0.f, A = 0.f;
  for (int s = 0; s < S; ++s) {
    float ms = part_ml[(base + s) * 2];
    float e = ms == -FLT_MAX ? 0.f : __expf(ms - M);
    L += part_ml[(base + s) * 2 + 1] * e;
    A += part_acc[(base + s) * D + d] * e;
  }
  o[(size_t(b) * H + h) * D + d] = __float2half_rn(L > 0.f ? A / L : 0.f);
}

// Chọn số đoạn: lưới đủ ~4 đợt block (14 SM × 4 block/SM — chặn bởi 110 thanh ghi — × 4 = 224)
// để đuôi đợt cuối nhỏ, nhưng mỗi đoạn ≥ 256 token; ngữ cảnh ngắn → S = 1. Bản đầu nhắm 56 block:
// B = 32 có 64 block = 1,14 đợt → đợt hai gần trống, ncu: DRAM 42%, SM 42% (không cái nào bão hoà). Gọi từ host với độ dài TỐI ĐA (không đọc ctx_lens từ GPU: tránh đồng bộ, và để
// CUDA Graph ghi được — lưới cố định theo bucket).
inline int choose_splits(int B, int KVH, int max_ctx, int min_chunk = 256, int target = 224) {
  int base = B * KVH;
  if (base >= target || max_ctx <= min_chunk) return 1;
  int s = (target + base - 1) / base;
  s = std::min(s, (max_ctx + min_chunk - 1) / min_chunk);
  return std::max(1, std::min(s, 32));
}

}  // namespace ad

// splits: 0 = tự chọn theo max_ctx; ≥1 = ép
// max_ctx: chặn trên của ctx_lens (host biết, không đọc từ GPU) — dùng để chọn số đoạn S.
torch::Tensor attn_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
                          torch::Tensor block_tables, torch::Tensor ctx_lens, int64_t block_size,
                          int64_t max_ctx, double scale, int64_t splits) {
  TORCH_CHECK(q.is_cuda() && kc.is_cuda() && vc.is_cuda(), "attn_decode: tensor ở GPU");
  TORCH_CHECK(q.scalar_type() == at::kHalf && kc.scalar_type() == at::kHalf &&
              vc.scalar_type() == at::kHalf, "attn_decode: fp16");
  TORCH_CHECK(q.dim() == 3 && kc.dim() == 3 && vc.sizes() == kc.sizes(), "attn_decode: shape");
  TORCH_CHECK(block_tables.scalar_type() == at::kInt && ctx_lens.scalar_type() == at::kInt,
              "attn_decode: block_tables/ctx_lens int32");
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous(), "attn_decode: pool KV phải liền");
  auto qc = q.contiguous();
  auto btc = block_tables.contiguous(), cl = ctx_lens.contiguous();
  const int B = qc.size(0), H = qc.size(1), D = qc.size(2), KVH = kc.size(1);
  TORCH_CHECK(kc.size(2) == D && H % KVH == 0, "attn_decode: D/H không khớp");
  const int G = H / KVH;
  TORCH_CHECK(G <= ad::MAXG && (D == 64 || D == 128), "attn_decode: G ≤ 8, D ∈ {64, 128}");
  TORCH_CHECK(btc.size(0) == B && cl.size(0) == B, "attn_decode: B không khớp");
  const int max_blocks = btc.size(1);
  TORCH_CHECK(block_size > 0 && max_ctx > 0 && max_ctx <= int64_t(max_blocks) * block_size,
              "attn_decode: cần 0 < max_ctx ≤ max_blocks·block_size");
  auto o = torch::empty_like(qc);
  if (B == 0) return o;
  int S = splits > 0 ? int(splits) : ad::choose_splits(B, KVH, int(max_ctx));
  int chunk = int((max_ctx + S - 1) / S);
  chunk = (chunk + 31) / 32 * 32;
  torch::Tensor pa, pm;
  if (S > 1) {
    pa = torch::empty({B, H, S, D}, qc.options().dtype(at::kFloat));
    pm = torch::empty({B, H, S, 2}, qc.options().dtype(at::kFloat));
  }
  auto st = at::cuda::getCurrentCUDAStream();
  dim3 grid(B, KVH, S);
  auto Q = reinterpret_cast<const __half*>(qc.data_ptr());
  auto K = reinterpret_cast<const __half*>(kc.data_ptr());
  auto V = reinterpret_cast<const __half*>(vc.data_ptr());
  auto O = reinterpret_cast<__half*>(o.data_ptr());
  float* PA = S > 1 ? pa.data_ptr<float>() : nullptr;
  float* PM = S > 1 ? pm.data_ptr<float>() : nullptr;
#define LAUNCH(DD, GG)                                                                         \
  ad::decode_kernel<DD, GG><<<grid, ad::WARPS * 32, 0, st>>>(Q, K, V, btc.data_ptr<int>(),     \
                                                             cl.data_ptr<int>(), O, PA, PM, H, \
                                                             KVH, max_blocks, int(block_size), \
                                                             chunk, float(scale))
#define DISPATCH_G(DD)                    \
  switch (G) {                            \
    case 1: LAUNCH(DD, 1); break;         \
    case 2: LAUNCH(DD, 2); break;         \
    case 4: LAUNCH(DD, 4); break;         \
    case 6: LAUNCH(DD, 6); break;         \
    case 7: LAUNCH(DD, 7); break;         \
    case 8: LAUNCH(DD, 8); break;         \
    default: TORCH_CHECK(false, "attn_decode: G không hỗ trợ"); \
  }
  if (D == 64) {
    DISPATCH_G(64)
  } else {
    DISPATCH_G(128)
  }
#undef DISPATCH_G
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (S > 1) {
    ad::combine_kernel<<<dim3(B, H), D, 0, st>>>(PA, PM, O, H, S, D);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return o;
}
