"""Learning features without labels, and reusing features learned on one task for another."""

import copy

import torch
from torch import Tensor, nn

from atlas.deep.data import shift


class Autoencoder(nn.Module):
    """With `variational`, the code is a distribution pulled towards a unit Gaussian (a VAE)."""

    def __init__(self, side: int, code: int = 16, variational: bool = False) -> None:
        super().__init__()
        self.side, self.variational = side, variational
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(side * side, 128), nn.ReLU())
        self.mean, self.logvar = nn.Linear(128, code), nn.Linear(128, code)
        self.dec = nn.Sequential(nn.Linear(code, 128), nn.ReLU(), nn.Linear(128, side * side))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Reconstruction and the KL term (zero for a plain autoencoder)."""
        h = self.enc(x)
        mean, code, kl = self.mean(h), self.mean(h), torch.zeros(())
        if self.variational:
            logvar = self.logvar(h)
            if self.training:
                code = mean + torch.randn_like(mean) * (logvar / 2).exp()
            kl = -0.5 * (1 + logvar - mean**2 - logvar.exp()).sum(1).mean()
        return torch.sigmoid(self.dec(code)).view_as(x), kl


def train_autoencoder(model: Autoencoder, x: Tensor, epochs: int, seed: int = 0) -> list[float]:
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    history = []
    model.train()
    for _ in range(epochs):
        total = 0.0
        for rows in torch.randperm(len(x)).split(64):
            out, kl = model(x[rows])
            error = ((out - x[rows]) ** 2).sum((1, 2, 3)).mean()
            opt.zero_grad()
            (error + 0.5 * kl).backward()
            opt.step()
            total += float(error.detach()) * len(rows)
        history.append(total / len(x))
    return history


def info_nce(a: Tensor, b: Tensor, temperature: float = 0.2) -> Tensor:
    """Two views of one image should be nearer each other than to any other image."""
    a, b = nn.functional.normalize(a, dim=1), nn.functional.normalize(b, dim=1)
    scores = a @ b.T / temperature
    target = torch.arange(len(a))
    return (nn.functional.cross_entropy(scores, target)
            + nn.functional.cross_entropy(scores.T, target)) / 2  # fmt: skip


def contrastive(x: Tensor, epochs: int, seed: int = 0) -> nn.Sequential:
    """Self-supervised: no labels, only shifted and noisy copies of each image."""
    torch.manual_seed(seed)
    side = x.shape[-1]
    encoder = nn.Sequential(nn.Flatten(), nn.Linear(side * side, 128), nn.ReLU(),
                            nn.Linear(128, 64))  # fmt: skip
    opt = torch.optim.Adam(encoder.parameters(), 2e-3)
    for epoch in range(epochs):
        for i, rows in enumerate(torch.randperm(len(x)).split(128)):
            views = [shift(x[rows], 2, seed + epoch * 1000 + i + k * 500) for k in (0, 1)]
            views = [v + 0.1 * torch.randn_like(v) for v in views]
            opt.zero_grad()
            info_nce(encoder(views[0]), encoder(views[1])).backward()
            opt.step()
    return encoder


def transfer(trained: nn.Sequential, classes: int) -> nn.Sequential:
    """Keep every layer but the last, freeze them, and add a new head."""
    body = copy.deepcopy(trained[:-1])
    for p in body.parameters():
        p.requires_grad = False
    last = trained[-1]
    assert isinstance(last, nn.Linear)
    return nn.Sequential(*body, nn.Linear(last.in_features, classes))
