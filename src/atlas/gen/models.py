"""A small VAE and GAN on 8x8 digits, and Q-learning for what to practise next."""

import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import Tensor, nn
from torch.nn import functional as F


def digits() -> Tensor:
    out: Tensor = torch.from_numpy(load_digits().data / 16).float()
    return out


class VAE(nn.Module):
    def __init__(self, latent: int = 8) -> None:
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2 * latent))
        self.decode = nn.Sequential(nn.Linear(latent, 64), nn.ReLU(), nn.Linear(64, 64))

    def loss(self, x: Tensor) -> Tensor:
        mean, logvar = self.encode(x).chunk(2, -1)
        z = mean + torch.randn_like(mean) * (logvar / 2).exp()
        recon = F.binary_cross_entropy_with_logits(self.decode(z), x, reduction="sum")
        kl = -0.5 * (1 + logvar - mean**2 - logvar.exp()).sum()
        total: Tensor = (recon + kl) / len(x)
        return total


def train_vae(x: Tensor, steps: int) -> tuple[VAE, list[float]]:
    torch.manual_seed(0)
    model = VAE()
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    losses = []
    for _ in range(steps):
        loss = model.loss(x[torch.randint(len(x), (64,))])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses


def train_gan(x: Tensor, steps: int) -> Tensor:
    """Alternate the two players, then return 500 generated digits."""
    torch.manual_seed(0)
    g = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 64), nn.Sigmoid())
    d = nn.Sequential(nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1))
    og = torch.optim.Adam(g.parameters(), 1e-3, betas=(0.5, 0.999))
    od = torch.optim.Adam(d.parameters(), 1e-3, betas=(0.5, 0.999))
    one, zero = torch.ones(64, 1), torch.zeros(64, 1)
    for _ in range(steps):
        real = x[torch.randint(len(x), (64,))]
        fake = g(torch.randn(64, 16))
        loss_d = F.binary_cross_entropy_with_logits(d(real), one)
        loss_d = loss_d + F.binary_cross_entropy_with_logits(d(fake.detach()), zero)
        od.zero_grad()
        loss_d.backward()
        od.step()
        loss_g = F.binary_cross_entropy_with_logits(d(fake), one)
        og.zero_grad()
        loss_g.backward()
        og.step()
    with torch.no_grad():
        out: Tensor = g(torch.randn(500, 16))
    return out


def nearest_distance(samples: Tensor, real: Tensor) -> float:
    """Mean distance from each sample to its closest real digit. Lower is more digit-like."""
    return float(torch.cdist(samples, real).min(1).values.mean())


GAIN = (0.3, 0.2, 0.1)  # assumed chance that practising a topic moves it up a level


def practise(policy: str, episodes: int, seed: int = 0) -> float:
    """Q-learning on a made-up student: 3 topics, mastered or not. Mean steps to master all."""
    rng = np.random.default_rng(seed)
    q = np.zeros((8, 3))

    def run(learn: bool) -> int:
        state = 0
        for _step in range(1, 201):
            if policy == "random" or (learn and rng.random() < 0.1):
                action = int(rng.integers(3))
            else:
                action = int(q[state].argmax())
            done = not state >> action & 1 and rng.random() < GAIN[action]
            after = state | (1 << action) if done else state
            if learn:
                target = -1 + (0 if after == 7 else q[after].max())
                q[state, action] += 0.1 * (target - q[state, action])
            state = after
            if state == 7:
                break
        return _step

    if policy == "q":
        for _ in range(episodes):
            run(True)
    return float(np.mean([run(False) for _ in range(500)]))
