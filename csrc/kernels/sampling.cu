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
//  3. "Khối lượng" mỗi token ở dạng SỐ NGUYÊN điểm cố định: q = ⌊exp((x − max)/T) · 2³¹⌋ (u32, cộng vào u64).
//     Cộng số nguyên có tính kết hợp → kết quả KHÔNG phụ thuộc thứ tự cộng/nguyên tử → tái lập
//     được từng bit theo seed (cộng float bằng atomicAdd thì không). Token có p < 2⁻³¹·(max) mất
//     hẳn (tổng sai lệch ≤ V·2⁻³¹ ≈ 7e-5 trường hợp xấu nhất).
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

// Khối lượng điểm cố định của một token: ⌊exp((x − max)/T) · 2³¹⌋ ∈ [0, 2³¹] — vừa u32.
// Bản đầu nhân 2³² và đổi sang u64: F2I.U64 trên Turing chậm (nhiều lệnh), và mỗi lượt đổi
// 151 936 lần trên MỘT SM (temperature một hàng 205 µs). F2I.U32 là một lệnh.
__device__ __forceinline__ uint32_t qmass(float x, float mx, float invT) {
  return __float2uint_rz(exp2f((x - mx) * invT * 1.4426950408889634f) * 2147483648.f);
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

// Duyệt x[0..V) theo kiểu block-stride bằng float4 (16 B/lệnh): một block chỉ chạy trên MỘT SM,
// nên mỗi lượt bị chặn bởi độ trễ nạp — nạp 4 phần tử/lệnh = 4× ít vòng chờ. Chỉ số trong một luồng
// vẫn tăng dần (giữ quy tắc hoà của argmax). Đuôi V % 4 và hàng không căn 16 B: vô hướng.
template <typename F>
__device__ __forceinline__ void for_each(const float* x, int V, F&& f) {
  const bool vec = (reinterpret_cast<uintptr_t>(x) & 15) == 0;
  const int V4 = vec ? V / 4 : 0;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int j = threadIdx.x; j < V4; j += NT) {
    const float4 v = x4[j];
    f(4 * j, v.x); f(4 * j + 1, v.y); f(4 * j + 2, v.z); f(4 * j + 3, v.w);
  }
  for (int i = 4 * V4 + threadIdx.x; i < V; i += NT) f(i, x[i]);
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
// Histogram nhân bản REP lần (warp w dùng bản w % REP): ncu bản một histogram — 59% stall chờ
// MIO (atomic shared), L1 bận 85% trên đúng một SM.
constexpr int REP = 8;
// Đếm (top-k): atomic u32 (một lệnh ATOMS.ADD); khối lượng (top-p): u64.
template <bool MASS>
__device__ __forceinline__ void add_bin(unsigned long long* hist, int bin, unsigned long long v) {
  unsigned* h = reinterpret_cast<unsigned*>(hist);
  if (!MASS) {
    atomicAdd(h + bin, unsigned(v));
    return;
  }
  // u64 = hai atomic u32 (thấp + cao) có nhớ: atomicAdd u64 trên shared của sm_75 là vòng CAS
  // (top-p một hàng 677 µs). Cộng số nguyên vẫn chính xác và không phụ thuộc thứ tự.
  const unsigned lo = unsigned(v), old = atomicAdd(h + bin, lo);
  const unsigned hi = unsigned(v >> 32) + (old + lo < old ? 1u : 0u);
  if (hi) atomicAdd(h + 256 + bin, hi);
}
template <bool MASS>
__device__ uint32_t radix_select(const float* x, int V, uint32_t lo, float mx, float invT,
                                 unsigned long long target, unsigned long long* hist_all,
                                 uint32_t* sh) {
  uint32_t prefix = 0, mask = 0;
  unsigned long long* hist = hist_all + 256 * ((threadIdx.x >> 5) % REP);
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256 * REP; i += NT) hist_all[i] = 0;
    __syncthreads();
    // Gộp theo "đoạn chạy" trong luồng trước khi atomicAdd: ở lượt đầu gần như MỌI khoá có cùng
    // byte cao (logits nằm trong một khoảng hẹp) → 1 024 luồng cùng cộng nguyên tử vào MỘT ngăn,
    // bị tuần tự hoá hoàn toàn (bản đầu: top-k 2,8 ms một hàng). Mỗi luồng giữ (ngăn, tổng) và
    // chỉ xả khi ngăn đổi → thường một atomic mỗi luồng mỗi lượt.
    int run_bin = -1;
    unsigned long long run = 0;
    for_each(x, V, [&](int, float xv) {
      const uint32_t k = fkey(xv);
      if (k >= lo && (k & mask) == prefix) {
        unsigned long long w = 1;
        if (MASS) w = (unsigned long long)qmass(xv, mx, invT);
        const int bin = (k >> shift) & 0xFF;
        if (bin != run_bin) {
          if (run_bin >= 0 && run) add_bin<MASS>(hist, run_bin, run);
          run_bin = bin;
          run = 0;
        }
        run += w;
      }
    });
    if (run_bin >= 0 && run) add_bin<MASS>(hist, run_bin, run);
    __syncthreads();
    unsigned long long t = 0;
    if (threadIdx.x < 256) {  // gộp các bản sao vào bản 0 (thứ tự cố định, số nguyên)
      const unsigned* h32 = reinterpret_cast<const unsigned*>(hist_all);
      for (int r = 0; r < REP; ++r)
        t += h32[r * 512 + threadIdx.x] +  // bản r ở u64 thứ 256r: [thấp 256 | cao 256] u32
             (MASS ? (unsigned long long)h32[r * 512 + 256 + threadIdx.x] << 32 : 0ull);
    }
    __syncthreads();  // mọi luồng đọc xong bản u32 trước khi ghi đè bằng u64 (ngoài nhánh!)
    if (threadIdx.x < 256) hist_all[threadIdx.x] = t;
    __syncthreads();
    hist = hist_all;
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
    hist = hist_all + 256 * ((threadIdx.x >> 5) % REP);
    __syncthreads();
  }
  return prefix;
}

__global__ void __launch_bounds__(NT) sample_rows(
    const float* __restrict__ logits, int V, const float* __restrict__ temp,
    const int* __restrict__ topk, const float* __restrict__ topp, const int64_t* __restrict__ seed,
    const int64_t* __restrict__ offset, int64_t* __restrict__ out) {
  __shared__ unsigned long long hist[256 * REP];
  __shared__ unsigned long long red[NW];
  __shared__ float rv[NW];
  __shared__ int ri[NW];
  __shared__ uint32_t sh[3];
  const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const float* x = logits + size_t(b) * V;

  // 1. argmax
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for_each(x, V, [&](int i, float v) {
    if (v > bv) { bv = v; bi = i; }  // i tăng dần trong luồng → giữ chỉ số nhỏ nhất khi hoà
  });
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
  auto massv = [&](float v) -> unsigned long long {
    return fkey(v) >= lo ? (unsigned long long)qmass(v, mx, invT) : 0ull;
  };
  auto mass = [&](int i) -> unsigned long long { return massv(x[i]); };
  unsigned long long z = 0;
  for_each(x, V, [&](int, float v) { z += massv(v); });
  z = block_sum(z, red);

  // 4. top-p
  const float p = topp[b];
  if (p < 1.f) {
    unsigned long long tgt = (unsigned long long)ceil(double(p) * double(z));
    if (tgt < 1) tgt = 1;
    lo = radix_select<true>(x, V, lo, mx, invT, tgt, hist, sh);
    z = 0;
    for_each(x, V, [&](int, float v) { z += massv(v); });
    z = block_sum(z, red);
  }

  // 5. rút: đích ∈ [0, Z), quét tiền tố theo thứ tự chỉ số, mỗi luồng một đoạn liền
  const uint64_t s = uint64_t(seed[b]), off = uint64_t(offset[b]);
  const uint4 r = philox(make_uint2(uint32_t(s), uint32_t(s >> 32)),
                         make_uint4(uint32_t(off), uint32_t(off >> 32), 0u, 0u));
  const unsigned long long r64 = (unsigned long long)r.x << 32 | r.y;
  const unsigned long long target = __umul64hi(r64, z);
  // Mỗi WARP sở hữu một đoạn liền [beg, end); trong đoạn, lane đọc xen kẽ (coalesce). Bản đầu
  // cho mỗi LUỒNG một đoạn liền: 32 lane chạm 32 dòng cache khác nhau mỗi lệnh, L1 bị xoá liên
  // tục (temperature một hàng 205 µs).
  // đoạn là bội của 128 phần tử → lane nạp float4 coalesce trong đoạn (khi hàng căn 16 B)
  const int seg = ((V + NW - 1) / NW + 127) / 128 * 128;
  const int beg = min(V, w * seg), end = min(V, beg + seg);
  unsigned long long own = 0;
  if ((reinterpret_cast<uintptr_t>(x) & 15) == 0) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int i = beg + 4 * lane;
    for (; i + 3 < end; i += 128) {
      const float4 v = x4[i / 4];
      own += massv(v.x) + massv(v.y) + massv(v.z) + massv(v.w);
    }
    for (; i < end; ++i) own += mass(i);  // đuôi (chỉ đoạn cuối): lane cuối cùng có phần dư
  } else {
    for (int i = beg + lane; i < end; i += 32) own += mass(i);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) own += __shfl_xor_sync(0xffffffffu, own, o);
  if (lane == 0) red[w] = own;
  __syncthreads();
  unsigned long long before = 0;
  for (int j = 0; j < w; ++j) before += red[j];  // 32 số, thứ tự cố định
  if (own > 0 && before <= target && target < before + own) {
    // warp này chứa đích: đi từng ô 32 phần tử, quét tiền tố trong warp
    unsigned long long cum = before;
    for (int t0 = beg; t0 < end; t0 += 32) {
      const int i = t0 + lane;
      const unsigned long long m = i < end ? mass(i) : 0ull;
      unsigned long long inc = m;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
      }
      const unsigned hit = __ballot_sync(0xffffffffu, m > 0 && target < cum + inc);
      if (hit) {
        if (lane == __ffs(hit) - 1) out[b] = i;
        break;
      }
      cum += __shfl_sync(0xffffffffu, inc, 31);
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
