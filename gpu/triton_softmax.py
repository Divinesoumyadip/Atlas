"""Row-wise softmax as a Triton kernel. NOT RUN: needs an NVIDIA GPU and `pip install triton`."""

import torch
import triton
import triton.language as tl


@triton.jit
def kernel(x, y, cols, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    start = tl.program_id(0) * cols
    row = tl.load(x + start + offsets, mask=offsets < cols, other=-float("inf"))
    exp = tl.exp(row - tl.max(row, axis=0))
    tl.store(y + start + offsets, exp / tl.sum(exp, axis=0), mask=offsets < cols)


if __name__ == "__main__":
    x = torch.randn(8, 100, device="cuda")
    y = torch.empty_like(x)
    kernel[(8,)](x, y, 100, BLOCK=128)
    print(torch.allclose(y, x.softmax(1)))
