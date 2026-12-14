"""Faster inference: batched generation with a KV cache, and 8-bit weights."""

import copy
import math

import torch
from torch import Tensor, nn

from atlas.llm.model import GPT, Block


def _attend(
    block: Block, x: Tensor, cache: tuple[Tensor, Tensor] | None
) -> tuple[Tensor, tuple[Tensor, Tensor]]:
    b, t, w = x.shape
    q, k, v = (
        part.view(b, t, block.heads, w // block.heads).transpose(1, 2)
        for part in block.qkv(x).split(w, dim=-1)
    )
    if cache:
        k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
    scores = q @ k.transpose(-1, -2) / math.sqrt(w // block.heads)
    total = k.shape[2]
    scores = scores.masked_fill(~block.mask[total - t : total, :total], float("-inf"))
    mixed = scores.softmax(dim=-1) @ v
    return block.out(mixed.transpose(1, 2).reshape(b, t, w)), (k, v)


@torch.no_grad()
def generate(model: GPT, prompts: list[list[int]], max_new: int) -> list[list[int]]:
    """Greedy, for prompts of one shared length. Stops a row at the end token (id 0)."""
    if not prompts or len({len(p) for p in prompts}) != 1:
        raise ValueError("prompts must be non-empty and the same length")
    model.eval()
    ids = torch.tensor(prompts)
    caches: list[tuple[Tensor, Tensor] | None] = [None] * len(model.blocks)
    done = torch.zeros(len(prompts), dtype=torch.bool)
    out: list[list[int]] = [[] for _ in prompts]
    start = 0
    room = model.config.context - ids.shape[1]
    for _ in range(min(max_new, room)):
        x = model.tokens(ids) + model.positions(torch.arange(start, start + ids.shape[1]))
        for i, block in enumerate(model.blocks):
            assert isinstance(block, Block)
            attended, caches[i] = _attend(block, block.norm1(x), caches[i])
            x = x + attended
            x = x + block.ffn(block.norm2(x))
        start += ids.shape[1]
        chosen = (model.norm(x[:, -1]) @ model.tokens.weight.T).argmax(dim=-1)
        done |= chosen == 0
        if done.all():
            break
        for row, token in enumerate(chosen.tolist()):
            if not done[row]:
                out[row].append(token)
        ids = chosen[:, None]
    return out


@torch.no_grad()
def quantise(model: GPT, bits: int = 8) -> tuple[GPT, int]:
    """Round each weight matrix to `bits` bits. Returns the model and its stored bytes.

    This measures the quality cost and size. It does not run integer arithmetic, so it is
    not faster.
    """
    if not 2 <= bits <= 8:
        raise ValueError("bits must be between 2 and 8")
    out = copy.deepcopy(model)
    levels = 2 ** (bits - 1) - 1
    size = 0
    for name, weight in out.named_parameters():
        if weight.dim() < 2:
            size += weight.numel() * 4
            continue
        scale = weight.abs().max() / levels
        weight.copy_((weight / scale).round() * scale)
        size += math.ceil(weight.numel() * bits / 8) + 4
        assert name
    return out, size


def float_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())
