"""Changed architectures and training signals: mixture of experts, windows, distillation, reward."""

import copy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from atlas.llm.fast import quantise
from atlas.llm.lora import add_lora
from atlas.llm.model import GPT, Block
from atlas.llm.train import IGNORE


class ExpertFeedForward(nn.Module):
    """Each token is sent to one of several small feed-forward experts."""

    def __init__(self, width: int, experts: int = 4) -> None:
        super().__init__()
        self.router = nn.Linear(width, experts)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
            for _ in range(experts)
        )

    def forward(self, x: Tensor) -> Tensor:
        weight, index = self.router(x).softmax(-1).max(-1)
        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            chosen = index == i
            if chosen.any():  # only the chosen tokens are computed
                out[chosen] = expert(x[chosen]) * weight[chosen][:, None]
        return out


def with_experts(model: GPT, experts: int = 4) -> GPT:
    out = copy.deepcopy(model)
    for block in out.blocks:
        assert isinstance(block, Block)
        block.ffn = ExpertFeedForward(model.config.width, experts)  # type: ignore[assignment]
    return out


def with_window(model: GPT, window: int) -> GPT:
    """Sliding-window attention: each token sees only the last `window`, itself included."""
    if window < 1:
        raise ValueError("window must be at least 1")
    out = copy.deepcopy(model)
    for block in out.blocks:
        assert isinstance(block, Block)
        rows = torch.arange(model.config.context)
        block.mask = (rows[:, None] >= rows) & (rows[:, None] - rows < window)
    return out


def distil_loss(student: Tensor, teacher: Tensor, targets: Tensor, temperature: float = 2.0,
                mix: float = 0.5) -> Tensor:  # fmt: skip
    """Match the teacher's whole distribution as well as the right next token."""
    used = targets != IGNORE
    soft = F.kl_div(F.log_softmax(student[used] / temperature, -1),
                    F.softmax(teacher[used] / temperature, -1), reduction="batchmean")  # fmt: skip
    hard = F.cross_entropy(student[used], targets[used])
    return mix * soft * temperature**2 + (1 - mix) * hard


def qlora(model: GPT, bits: int = 4, rank: int = 4) -> GPT:
    """QLoRA's shape: frozen low-bit base weights, small full-precision adapters on top."""
    return add_lora(quantise(model, bits)[0], rank)


def policy_gradient_loss(
    log_probs: Tensor, rewards: Tensor, old: Tensor, clip: float = 0.2
) -> Tensor:
    """PPO's clipped objective against the mean reward."""
    advantage = rewards - rewards.mean()
    ratio = (log_probs - old).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()


def training_cost(parameters: int, tokens: float, flops_per_second: float,
                  price_per_hour: float) -> dict[str, float]:  # fmt: skip
    """A rough estimate: about 6 floating-point operations per parameter per training token."""
    if min(parameters, tokens, flops_per_second) <= 0 or price_per_hour < 0:
        raise ValueError("sizes must be positive")
    flops = 6 * parameters * tokens
    hours = flops / flops_per_second / 3600
    return {"flops": float(flops), "hours": hours, "cost": hours * price_per_hour}


class ImageSolver(nn.Module):
    """Multimodal: a picture of an equation becomes the first tokens of the language model."""

    def __init__(self, model: GPT, pixels: int, slots: int = 8) -> None:
        super().__init__()
        self.model, self.slots = model, slots
        self.see = nn.Sequential(nn.Linear(pixels, 256), nn.GELU(),
                                 nn.Linear(256, slots * model.config.width))  # fmt: skip

    def forward(self, images: Tensor, ids: Tensor) -> Tensor:
        """Scores for every position of `ids`, given the picture."""
        m = self.model
        front = self.see(images).view(len(images), self.slots, m.config.width)
        x = torch.cat([front, m.tokens(ids)], 1)
        x = x + m.positions(torch.arange(x.shape[1]))
        for block in m.blocks:
            x = block(x)
        out: Tensor = F.linear(m.norm(x[:, self.slots :]), m.tokens.weight)
        return out
