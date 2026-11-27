"""Softmax theo hàng bằng Triton (khối 12). Một program một hàng; cả hàng nằm trong một khối
BLOCK = next_pow2(N) phần tử (Triton giữ trong thanh ghi), tích luỹ fp32."""

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax(x_ptr, y_ptr, N, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(x_ptr + row * stride + cols, mask=m, other=float("-inf")).to(tl.float32)
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    y = e / tl.sum(e, axis=0)
    tl.store(y_ptr + row * stride + cols, y.to(y_ptr.dtype.element_ty), mask=m)


def softmax(x: torch.Tensor) -> torch.Tensor:
    x2 = x.contiguous().view(-1, x.shape[-1])
    y = torch.empty_like(x2)
    n = x2.shape[1]
    block = triton.next_power_of_2(n)
    warps = 4 if block <= 2048 else (8 if block <= 8192 else 16)
    _softmax[(x2.shape[0],)](x2, y, n, x2.stride(0), BLOCK=block, num_warps=warps)
    return y.view_as(x)
