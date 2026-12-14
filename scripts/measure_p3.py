"""P3: our autograd against PyTorch on the same data, weights and batch order.

Data is scikit-learn's bundled 8x8 handwritten digits: no download, and a small first step
towards reading handwritten working.
"""

import time

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from atlas.nn.autograd import Array, Tensor
from atlas.nn.mlp import forward, init_weights
from atlas.nn.optim import SGD, Adam, Optimizer
from record import record

SIZES = [64, 128, 64, 10]
EPOCHS, BATCH, SEEDS = 15, 64, [0, 1, 2, 3, 4]
OPTIMIZERS = {"sgd_momentum": 0.05, "adam": 0.003, "adamw": 0.003}
Run = tuple[list[float], list[Array]]


def data(seed: int) -> list[np.ndarray]:
    x, y = load_digits(return_X_y=True)
    parts: list[np.ndarray] = train_test_split(
        x / 16.0, y, test_size=0.25, random_state=seed, stratify=y
    )
    return parts


def batches(n: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        out += [order[i : i + BATCH] for i in range(0, n, BATCH)]
    return out


def ours(name: str, params: list[Tensor]) -> Optimizer:
    lr = OPTIMIZERS[name]
    if name == "sgd_momentum":
        return SGD(params, lr, momentum=0.9)
    return Adam(params, lr, decay=0.01 if name == "adamw" else 0.0)


def theirs(name: str, params: list[torch.Tensor]) -> torch.optim.Optimizer:
    lr = OPTIMIZERS[name]
    if name == "sgd_momentum":
        return torch.optim.SGD(params, lr, momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(params, lr)
    return torch.optim.AdamW(params, lr, weight_decay=0.01)


def train_numpy(name: str, weights: list[Array], x: Array, y: np.ndarray, seed: int) -> Run:
    params = [Tensor(w.copy()) for w in weights]
    opt = ours(name, params)
    losses = []
    for b in batches(len(x), seed):
        opt.zero_grad()
        loss = forward(params, Tensor(x[b])).cross_entropy(y[b])
        loss.backward()
        opt.step()
        losses.append(float(loss.data))
    return losses, [p.data for p in params]


def torch_forward(params: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    for i in range(0, len(params), 2):
        x = x @ params[i] + params[i + 1]
        if i + 2 < len(params):
            x = torch.relu(x)
    return x


def train_torch(name: str, weights: list[Array], x: Array, y: np.ndarray, seed: int) -> Run:
    params = [torch.tensor(w, requires_grad=True) for w in weights]  # float64, like ours
    opt = theirs(name, params)
    tx, ty = torch.from_numpy(x), torch.from_numpy(y)
    losses = []
    for b in batches(len(x), seed):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(torch_forward(params, tx[b]), ty[b])
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, [p.detach().numpy() for p in params]


def main() -> None:
    torch.set_num_threads(2)
    result = {}
    for name in OPTIMIZERS:
        acc, gaps, seconds = [], [], {"numpy": 0.0, "torch": 0.0}
        for seed in SEEDS:
            x_train, x_test, y_train, y_test = data(seed)
            weights = init_weights(SIZES, seed)
            start = time.perf_counter()
            a, wa = train_numpy(name, weights, x_train, y_train, seed)
            middle = time.perf_counter()
            b, _ = train_torch(name, weights, x_train, y_train, seed)
            seconds["numpy"] += middle - start
            seconds["torch"] += time.perf_counter() - middle
            gaps.append(float(np.max(np.abs(np.array(a) - np.array(b)))))
            predicted = forward([Tensor(w) for w in wa], Tensor(x_test)).data.argmax(axis=1)
            acc.append(float((predicted == y_test).mean()))
        result[name] = {
            "test_accuracy_mean": float(np.mean(acc)),
            "test_accuracy_sd": float(np.std(acc, ddof=1)),
            "max_loss_difference_from_torch": max(gaps),
            "seconds_per_run": {k: v / len(SEEDS) for k, v in seconds.items()},
        }
        print(name, result[name])
    record(
        "p3",
        {
            "sizes": SIZES,
            "epochs": EPOCHS,
            "batch": BATCH,
            "seeds": SEEDS,
            "lr": OPTIMIZERS,
            "data": "sklearn load_digits",
        },
        result,
    )


if __name__ == "__main__":
    main()
