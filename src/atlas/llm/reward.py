"""A reward model learned from preference pairs (Bradley-Terry), and compute-optimal fitting."""

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from atlas.llm.model import GPT


def features(model: GPT, batch: Tensor) -> Tensor:
    """The mean last-layer state of each row, ignoring padding (id 0)."""
    with torch.no_grad():
        x = model.tokens(batch) + model.positions(torch.arange(batch.shape[1]))
        for block in model.blocks:
            x = block(x)
        x = model.norm(x)
    keep = (batch != 0).unsqueeze(-1).float()
    pooled: Tensor = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
    return pooled


def fit_reward(chosen: Tensor, rejected: Tensor, steps: int = 300, seed: int = 0) -> nn.Module:
    """Train a scorer so that the preferred row of each pair scores higher."""
    torch.manual_seed(seed)
    width = chosen.shape[1]
    head = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(head.parameters(), 3e-3, weight_decay=0.05)
    for _ in range(steps):
        loss = -F.logsigmoid(head(chosen) - head(rejected)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


def pair_accuracy(head: nn.Module, chosen: Tensor, rejected: Tensor) -> float:
    with torch.no_grad():
        return float((head(chosen) > head(rejected)).float().mean())


def power_law(compute: list[float], loss: list[float]) -> tuple[float, float]:
    """Fit loss = a * compute^-b on log axes. Returns (a, b)."""
    if len(compute) != len(loss) or len(compute) < 3:
        raise ValueError("need at least three matching points")
    slope, intercept = np.polyfit(np.log(compute), np.log(loss), 1)
    return float(np.exp(intercept)), float(-slope)
