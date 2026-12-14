"""Small versions of the standard architectures, all taking (n, 1, side, side) images."""

import torch
from torch import Tensor, nn


def fit(model: nn.Module, x: Tensor, y: Tensor, epochs: int, lr: float = 2e-3,
        weight_decay: float = 0.0, seed: int = 0, batch: int = 64,
        mixed: bool = False) -> list[float]:  # fmt: skip
    """Train a classifier with AdamW; returns the mean loss of each epoch."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay
    )
    history = []
    model.train()
    for _ in range(epochs):
        total = 0.0
        for rows in torch.randperm(len(x)).split(batch):
            opt.zero_grad()
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed):
                loss = nn.functional.cross_entropy(model(x[rows]), y[rows])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(rows)
        history.append(total / len(x))
    return history


@torch.no_grad()
def accuracy(model: nn.Module, x: Tensor, y: Tensor) -> float:
    model.eval()
    return float((model(x).argmax(1) == y).float().mean())


def mlp(side: int, width: int = 128, norm: str = "", dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Flatten(), nn.Linear(side * side, width)]
    if norm == "batch":
        layers.append(nn.BatchNorm1d(width))
    elif norm == "layer":
        layers.append(nn.LayerNorm(width))
    elif norm:
        raise ValueError("norm is '', 'batch' or 'layer'")
    return nn.Sequential(*layers, nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, 10))


class Residual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels),
        )  # fmt: skip

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = torch.relu(x + self.body(x))
        return out


def resnet(channels: int = 12, classes: int = 10) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(1, channels, 3, stride=2, padding=1), nn.ReLU(), Residual(channels),
        nn.MaxPool2d(2), Residual(channels), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(channels, classes),
    )  # fmt: skip


class Recurrent(nn.Module):
    """Reads the image one row at a time."""

    def __init__(self, side: int, kind: str, hidden: int = 64) -> None:
        super().__init__()
        cells = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
        self.rnn = cells[kind](side, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 10)

    def forward(self, x: Tensor) -> Tensor:
        out, _ = self.rnn(x.squeeze(1))
        scores: Tensor = self.head(out[:, -1])
        return scores


class VisionTransformer(nn.Module):
    def __init__(self, side: int, patch: int, width: int = 48, layers: int = 2) -> None:
        super().__init__()
        self.patches = nn.Conv2d(1, width, patch, stride=patch)
        self.places = nn.Parameter(torch.zeros(1, (side // patch) ** 2, width))
        layer = nn.TransformerEncoderLayer(width, 4, width * 2, 0.0, batch_first=True,
                                           norm_first=True)  # fmt: skip
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(width, 10)

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.patches(x).flatten(2).transpose(1, 2) + self.places
        scores: Tensor = self.head(self.body(tokens).mean(1))
        return scores


class MixtureOfExperts(nn.Module):
    """A router sends each image to its two best experts only."""

    def __init__(self, side: int, experts: int = 4, width: int = 48, top: int = 2) -> None:
        super().__init__()
        self.router = nn.Linear(side * side, experts)
        self.experts = nn.ModuleList(mlp(side, width) for _ in range(experts))
        self.top = top

    def gates(self, x: Tensor) -> Tensor:
        scores = self.router(x.flatten(1))
        kept, index = scores.topk(self.top, dim=1)
        return torch.full_like(scores, float("-inf")).scatter(1, index, kept).softmax(1)

    def forward(self, x: Tensor) -> Tensor:
        outputs = torch.stack([e(x) for e in self.experts], dim=1)
        return (self.gates(x)[:, :, None] * outputs).sum(1)


class StateSpace(nn.Module):
    """A diagonal linear state-space layer over image rows: h = a*h + B x, read out at the end."""

    def __init__(self, side: int, hidden: int = 64) -> None:
        super().__init__()
        self.decay = nn.Parameter(torch.linspace(0, 4, hidden))  # a = sigmoid(decay), stable
        self.inp = nn.Linear(side, hidden)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 64), nn.ReLU(),
                                  nn.Linear(64, 10))  # fmt: skip

    def forward(self, x: Tensor) -> Tensor:
        a = torch.sigmoid(self.decay)
        h = torch.zeros(len(x), len(a))
        for row in x.squeeze(1).unbind(1):
            h = a * h + self.inp(row)
        scores: Tensor = self.head(h)
        return scores


def prune(model: nn.Module, share: float) -> float:
    """Zero the smallest weights of each linear layer; returns the share now zero."""
    if not 0 <= share < 1:
        raise ValueError("share must be in [0, 1)")
    zero = total = 0
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, nn.Linear):
                cut = layer.weight.abs().flatten().quantile(share)
                layer.weight[layer.weight.abs() <= cut] = 0
                zero += int((layer.weight == 0).sum())
                total += layer.weight.numel()
    return zero / total
