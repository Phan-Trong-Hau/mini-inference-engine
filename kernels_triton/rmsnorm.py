"""RMSNorm bằng Triton (khối 12): cùng thứ tự làm tròn với engine/model.py rms_norm (chuẩn hoá
fp32, ép về dtype, rồi nhân w trong dtype)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm(x_ptr, w_ptr, y_ptr, N, stride, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(x_ptr + row * stride + cols, mask=m, other=0.0).to(tl.float32)
    r = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    w = tl.load(w_ptr + cols, mask=m, other=0.0)
    normed = (x * r).to(w.dtype)
    tl.store(y_ptr + row * stride + cols, (normed.to(tl.float32) * w.to(tl.float32)).to(w.dtype),
             mask=m)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x2 = x.contiguous().view(-1, x.shape[-1])
    y = torch.empty_like(x2)
    n = x2.shape[1]
    block = triton.next_power_of_2(n)
    _rmsnorm[(x2.shape[0],)](x2, w, y, n, x2.stride(0), eps, BLOCK=block,
                             num_warps=4 if block <= 2048 else 8)
    return y.view_as(x)
