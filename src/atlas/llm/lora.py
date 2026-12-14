"""LoRA and DPO written from scratch, on top of the P4 model."""

import copy
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from atlas.llm.model import GPT
from atlas.llm.train import IGNORE


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank correction B(Ax)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))  # starts as no change
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale
        return out

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        layer = copy.deepcopy(self.base)
        layer.weight += self.b @ self.a * self.scale
        return layer


def _replace(module: nn.Module, kind: type, make: object) -> None:
    for name, child in module.named_children():
        if isinstance(child, kind):
            setattr(module, name, make(child))  # type: ignore[operator]
        else:
            _replace(child, kind, make)


def add_lora(model: GPT, rank: int = 4, alpha: float = 8.0) -> GPT:
    """A copy of the model where only the LoRA matrices train."""
    if rank < 1:
        raise ValueError("rank must be at least 1")
    out = copy.deepcopy(model).requires_grad_(False)
    _replace(out, nn.Linear, lambda layer: LoRALinear(layer, rank, alpha))
    return out


def merge_lora(model: GPT) -> GPT:
    out = copy.deepcopy(model)
    _replace(out, LoRALinear, lambda layer: layer.merged())
    return out


def trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def log_prob(model: GPT, batch: Tensor, prompt_lengths: Tensor) -> Tensor:
    """Summed log-probability of each row's completion, ignoring prompt and padding."""
    logits = model(batch[:, :-1].clamp(min=0))
    targets = batch[:, 1:].clone()
    position = torch.arange(targets.shape[1])[None]
    targets[position < prompt_lengths[:, None] - 1] = IGNORE
    loss = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=IGNORE, reduction="none")
    return -loss.sum(dim=1)


def dpo_loss(
    chosen: Tensor, rejected: Tensor, chosen_ref: Tensor, rejected_ref: Tensor, beta: float = 0.1
) -> Tensor:
    """Direct preference optimisation: widen the preferred answer's lead over the reference."""
    return -F.logsigmoid(beta * ((chosen - chosen_ref) - (rejected - rejected_ref))).mean()
