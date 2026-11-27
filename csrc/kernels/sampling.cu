// Sampling trên GPU (khối 15): greedy / temperature / top-k / top-p cho cả batch trong MỘT kernel,
// mỗi hàng (chuỗi) một block 1024 luồng. Trả token int64 [B] nằm sẵn trên GPU.
//
// Vì sao: bản Python (engine/sampling.py) mỗi chuỗi có sampling ngẫu nhiên tốn ~10 kernel
// (chia, topk, softmax, sort 151 936 phần tử, cumsum, scatter, multinomial) + một `int(...)` =
// một lần đồng bộ CPU mỗi chuỗi mỗi bước. Ở đây: một kernel cho cả batch, không đồng bộ, và ghi
// được vào CUDA Graph cùng forward.
//
// Thuật toán một hàng (V logits fp32, tham số T, k, p, seed, offset):
//  1. argmax (cặp giá trị/chỉ số, hoà → chỉ số nhỏ nhất như torch.argmax). T ≤ 0 → trả luôn.
//  2. top-k: RADIX SELECT phần tử lớn thứ k trên khoá uint32 giữ thứ tự của float
//     (4 lượt × 8 bit, histogram 256 ngăn đếm số nguyên trong shared). Giữ khoá ≥ ngưỡng
//     (hoà ở ngưỡng giữ hết — cùng ngữ nghĩa `logits < kth → -inf` của bản Python).
//  3. "Khối lượng" mỗi token ở dạng SỐ NGUYÊN điểm cố định: q = ⌊exp((x − max)/T) · 2³²⌋ (u64).
//     Cộng số nguyên có tính kết hợp → kết quả KHÔNG phụ thuộc thứ tự cộng/nguyên tử → tái lập
//     được từng bit theo seed (cộng float bằng atomicAdd thì không). Token có p < 2⁻³²·(max) mất
//     hẳn (tổng sai lệch ≤ V·2⁻³² ≈ 3,5e-5 trường hợp xấu nhất).
//  4. top-p: radix select theo KHỐI LƯỢNG: tìm khoá τ mà khối lượng các token lớn hơn hẳn τ < p·Z
//     ≤ khối lượng các token ≥ τ (giữ token nếu tổng xác suất các token ĐỨNG TRƯỚC < p — đúng
//     ngữ nghĩa bản Python). Histogram 256 ngăn u64, atomicAdd số nguyên.
//  5. Rút: r = Philox4x32-10(key = seed, counter = offset) → u64; đích = ⌊r · Z'/2⁶⁴⌋; quét tiền
//     tố số nguyên theo thứ tự chỉ số (mỗi luồng một đoạn liền) → token chứa đích.
//     offset = số token chuỗi đã sinh → kết quả không phụ thuộc chuỗi nằm ở hàng nào của batch.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <cstdint>

namespace sk {

constexpr int NT = 1024;
constexpr int NW = NT / 32;

__device__ __forceinline__ uint32_t fkey(float x) {  // float → uint32 giữ thứ tự
  uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Philox4x32-10 (Salmon et al. 2011, “Parallel random numbers: as easy as 1, 2, 3”).
__device__ __forceinline__ uint4 philox(uint2 key, uint4 c) {
  constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = __umulhi(M0, c.x), lo0 = M0 * c.x;
    const uint32_t hi1 = __umulhi(M1, c.z), lo1 = M1 * c.z;
    c = make_uint4(hi1 ^ c.y ^ key.x, lo1, hi0 ^ c.w ^ key.y, lo0);
    key.x += W0;
    key.y += W1;
  }
  return c;
}

template <typename T>
__device__ __forceinline__ T block_sum(T v, T* red) {  // số nguyên: thứ tự không ảnh hưởng
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (lane == 0) red[w] = v;
  __syncthreads();
  v = lane < NW ? red[lane] : T(0);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  return v;
}

// Radix select từ trên xuống: tìm khoá τ sao cho  Σ_{khoá > τ} w < target ≤ Σ_{khoá ≥ τ} w,
// với w = 1 (top-k, target = k) hoặc w = khối lượng (top-p, target = ⌈p·Z⌉). Chỉ xét khoá ≥ lo.
template <bool MASS>
__device__ uint32_t radix_select(const float* x, int V, uint32_t lo, float mx, float invT,
                                 unsigned long long target, unsigned long long* hist,
                                 uint32_t* sh) {
  uint32_t prefix = 0, mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += NT) hist[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < V; i += NT) {
      const uint32_t k = fkey(x[i]);
      if (k >= lo && (k & mask) == prefix) {
        unsigned long long w = 1;
        if (MASS) w = (unsigned long long)(__expf((x[i] - mx) * invT) * 4294967296.f);
        atomicAdd(&hist[(k >> shift) & 0xFF], w);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {  // 256 ngăn, từ cao xuống: một luồng, không đáng song song hoá
      unsigned long long cum = 0;
      int d = 0;
      for (int b = 255; b >= 0; --b) {
        if (cum + hist[b] >= target) { d = b; break; }
        cum += hist[b];
      }
      target -= cum;
      sh[0] = uint32_t(d);
      sh[1] = uint32_t(target >> 32);
      sh[2] = uint32_t(target);
    }
    __syncthreads();
    prefix |= sh[0] << shift;
    mask |= 0xFFu << shift;
    target = (unsigned long long)sh[1] << 32 | sh[2];
    __syncthreads();
  }
  return prefix;
}

__global__ void __launch_bounds__(NT) sample_rows(
    const float* __restrict__ logits, int V, const float* __restrict__ temp,
    const int* __restrict__ topk, const float* __restrict__ topp, const int64_t* __restrict__ seed,
    const int64_t* __restrict__ offset, int64_t* __restrict__ out) {
  __shared__ unsigned long long hist[256];
  __shared__ unsigned long long red[NW];
  __shared__ float rv[NW];
  __shared__ int ri[NW];
  __shared__ uint32_t sh[3];
  const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const float* x = logits + size_t(b) * V;

  // 1. argmax
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int i = tid; i < V; i += NT) {
    const float v = x[i];
    if (v > bv) { bv = v; bi = i; }  // i tăng dần trong luồng → giữ chỉ số nhỏ nhất khi hoà
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { rv[w] = bv; ri[w] = bi; }
  __syncthreads();
  if (w == 0) {
    bv = lane < NW ? rv[lane] : -INFINITY;
    bi = lane < NW ? ri[lane] : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { rv[0] = bv; ri[0] = bi; }
  }
  __syncthreads();
  const float mx = rv[0];
  const float T = temp[b];
  if (!(T > 0.f) || !isfinite(mx)) {
    if (tid == 0) out[b] = ri[0];
    return;
  }
  const float invT = 1.f / T;

  // 2. top-k
  uint32_t lo = 0;
  const int k = topk[b];
  if (k > 0 && k < V) lo = radix_select<false>(x, V, 0, mx, invT, (unsigned long long)k, hist, sh);

  // 3. tổng khối lượng Z (chỉ token còn giữ)
  auto mass = [&](int i) -> unsigned long long {
    return fkey(x[i]) >= lo ? (unsigned long long)(__expf((x[i] - mx) * invT) * 4294967296.f) : 0ull;
  };
  unsigned long long z = 0;
  for (int i = tid; i < V; i += NT) z += mass(i);
  z = block_sum(z, red);

  // 4. top-p
  const float p = topp[b];
  if (p < 1.f) {
    unsigned long long tgt = (unsigned long long)ceil(double(p) * double(z));
    if (tgt < 1) tgt = 1;
    lo = radix_select<true>(x, V, lo, mx, invT, tgt, hist, sh);
    z = 0;
    for (int i = tid; i < V; i += NT) z += mass(i);
    z = block_sum(z, red);
  }

  // 5. rút: đích ∈ [0, Z), quét tiền tố theo thứ tự chỉ số, mỗi luồng một đoạn liền
  const uint64_t s = uint64_t(seed[b]), off = uint64_t(offset[b]);
  const uint4 r = philox(make_uint2(uint32_t(s), uint32_t(s >> 32)),
                         make_uint4(uint32_t(off), uint32_t(off >> 32), 0u, 0u));
  const unsigned long long r64 = (unsigned long long)r.x << 32 | r.y;
  const unsigned long long target = __umul64hi(r64, z);
  const int C = (V + NT - 1) / NT, beg = min(V, tid * C), end = min(V, beg + C);
  unsigned long long own = 0;
  for (int i = beg; i < end; ++i) own += mass(i);
  // quét tiền tố loại trừ trong block (số nguyên)
  unsigned long long inc = own;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned long long v = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += v;
  }
  if (lane == 31) red[w] = inc;
  __syncthreads();
  if (w == 0) {
    unsigned long long v = lane < NW ? red[lane] : 0ull;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned long long t = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += t;
    }
    if (lane < NW) red[lane] = v;  // tổng bao gồm của warp 0..lane
  }
  __syncthreads();
  const unsigned long long before = inc - own + (w > 0 ? red[w - 1] : 0ull);
  if (own > 0 && before <= target && target < before + own) {
    unsigned long long cum = before;
    for (int i = beg; i < end; ++i) {
      cum += mass(i);
      if (target < cum) { out[b] = i; break; }
    }
  }
}

// Khoá Philox → u64 cho test (so với bản Python).
__global__ void philox_kernel(const int64_t* seed, const int64_t* off, int64_t* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint64_t s = uint64_t(seed[i]), o = uint64_t(off[i]);
  const uint4 r = philox(make_uint2(uint32_t(s), uint32_t(s >> 32)),
                         make_uint4(uint32_t(o), uint32_t(o >> 32), 0u, 0u));
  out[i] = int64_t((unsigned long long)r.x << 32 | r.y);
}

}  // namespace sk

// logits [B, V] fp32; temp/topp [B] fp32; topk [B] int32; seed/offset [B] int64 → token [B] int64.
torch::Tensor sample_tokens(torch::Tensor logits, torch::Tensor temp, torch::Tensor topk,
                            torch::Tensor topp, torch::Tensor seed, torch::Tensor offset) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.dim() == 2,
              "sample: logits fp32 [B, V] trên GPU");
  auto lg = logits.contiguous();
  const int B = int(lg.size(0)), V = int(lg.size(1));
  auto chk = [&](const torch::Tensor& t, at::ScalarType st, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == st && t.dim() == 1 && t.size(0) >= B &&
                t.is_contiguous(), "sample: ", name, " sai kiểu/shape");
  };
  chk(temp, at::kFloat, "temp");
  chk(topk, at::kInt, "topk");
  chk(topp, at::kFloat, "topp");
  chk(seed, at::kLong, "seed");
  chk(offset, at::kLong, "offset");
  auto out = torch::zeros({B}, lg.options().dtype(at::kLong));
  if (B == 0 || V == 0) return out;
  sk::sample_rows<<<B, sk::NT, 0, at::cuda::getCurrentCUDAStream()>>>(
      lg.data_ptr<float>(), V, temp.data_ptr<float>(), topk.data_ptr<int>(),
      topp.data_ptr<float>(), seed.data_ptr<int64_t>(), offset.data_ptr<int64_t>(),
      out.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor philox_u64(torch::Tensor seed, torch::Tensor offset) {
  TORCH_CHECK(seed.is_cuda() && offset.is_cuda() && seed.scalar_type() == at::kLong &&
              offset.scalar_type() == at::kLong && seed.numel() == offset.numel(),
              "philox_u64: seed/offset int64 cùng cỡ trên GPU");
  auto s = seed.contiguous(), o = offset.contiguous();
  auto out = torch::empty_like(s);
  const int n = int(s.numel());
  if (n == 0) return out;
  sk::philox_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      s.data_ptr<int64_t>(), o.data_ptr<int64_t>(), out.data_ptr<int64_t>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
