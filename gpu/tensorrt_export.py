"""Compile a model with TensorRT. NOT RUN: needs a GPU and `pip install torch-tensorrt`."""

import torch
import torch_tensorrt

if __name__ == "__main__":
    model = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU()).eval().cuda()
    example = torch.randn(1, 64).cuda()
    fast = torch_tensorrt.compile(model, inputs=[example])
    print(torch.allclose(model(example), fast(example), atol=1e-3))
