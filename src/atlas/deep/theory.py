"""Small, checkable pieces of deep-learning theory."""

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn


def gd_steps(condition: float, tolerance: float = 1e-6) -> int:
    """Gradient descent on 0.5*(x^2 + condition*y^2) with the best fixed step size."""
    if condition < 1:
        raise ValueError("condition number is at least 1")
    curvature = np.array([1.0, condition])
    x, step = np.ones(2), 2 / (1 + condition)
    for k in range(1, 1_000_000):
        x -= step * curvature * x
        if np.linalg.norm(x) < tolerance:
            return k
    raise RuntimeError("did not converge")


def power_law(sizes: list[int], errors: list[float]) -> tuple[float, float]:
    """Fit error = a * size^b on log scales; b says how fast more helps."""
    b, log_a = np.polyfit(np.log(sizes), np.log(errors), 1)
    return float(np.exp(log_a)), float(b)


def ntk(model: nn.Module, x: Tensor) -> NDArray[np.float64]:
    """Empirical neural tangent kernel for the first output."""
    rows = []
    for item in x:
        model.zero_grad()
        model(item[None])[0, 0].backward()
        rows.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
    j = torch.stack(rows).double()
    return np.asarray((j @ j.T).numpy())


@torch.no_grad()
def landscape(model: nn.Module, x: Tensor, y: Tensor, steps: list[float], seed: int) -> list[float]:
    """Loss along one random direction, scaled layer by layer, through the trained weights."""
    model.eval()
    torch.manual_seed(seed)
    start = [p.clone() for p in model.parameters()]
    direction = [torch.randn_like(p) for p in start]
    direction = [d * (p.norm() / d.norm()) for d, p in zip(direction, start, strict=True)]
    losses = []
    for step in steps:
        for p, s, d in zip(model.parameters(), start, direction, strict=True):
            p.copy_(s + step * d)
        losses.append(float(nn.functional.cross_entropy(model(x), y)))
    for p, s in zip(model.parameters(), start, strict=True):
        p.copy_(s)
    return losses
