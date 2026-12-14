"""Data-parallel training over several processes with torch.distributed (gloo, one machine)."""

import os
import socket
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.multiprocessing.spawn import spawn


def _make() -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    x = torch.randn(64, 8)
    return nn.Linear(8, 2), x, (x[:, 0] > 0).long()


def _worker(rank: int, world: int, port: int, steps: int, out: str) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.set_num_threads(1)
        model, x, y = _make()
        opt = torch.optim.SGD(model.parameters(), 0.5)
        for _ in range(steps):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x[rank::world]), y[rank::world]).backward()
            for p in model.parameters():
                assert p.grad is not None
                dist.all_reduce(p.grad)
                p.grad /= world
            opt.step()
        if rank == 0:
            torch.save(model.state_dict(), out)
    finally:
        dist.destroy_process_group()


def train(world: int, steps: int, out: Path) -> dict[str, torch.Tensor]:
    """Each worker sees its own slice; averaged gradients must match single-process training."""
    if world == 1:
        model, x, y = _make()
        opt = torch.optim.SGD(model.parameters(), 0.5)
        for _ in range(steps):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            opt.step()
        return dict(model.state_dict())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    spawn(_worker, args=(world, port, steps, str(out)), nprocs=world)
    loaded: dict[str, torch.Tensor] = torch.load(out, weights_only=True)
    return loaded
