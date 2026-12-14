"""Recommenders, a topic graph net, tabular nets, federated training, export and integrity."""

import io
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

Array = NDArray[np.float64]

# Which topic each algebra topic builds on: a small knowledge graph of the syllabus.
TOPICS = ("expressions", "one_side", "both_sides", "inequalities", "graphs", "systems")
BUILDS_ON = (
    ("one_side", "expressions"),
    ("both_sides", "one_side"),
    ("inequalities", "both_sides"),
    ("graphs", "one_side"),
    ("systems", "both_sides"),
    ("systems", "graphs"),
)


def factorise(
    ratings: Array,
    seen: NDArray[np.bool_],
    rank: int,
    steps: int = 30,
    ridge: float = 1.0,
    seed: int = 0,
) -> Array:
    """Matrix factorisation by alternating least squares over the observed cells only."""
    rng = np.random.default_rng(seed)
    items = rng.normal(0, 0.1, (ratings.shape[1], rank))
    users = np.zeros((ratings.shape[0], rank))
    mean = float(ratings[seen].mean())
    r = ratings - mean
    for _ in range(steps):
        for out, other, values, mask in ((users, items, r, seen), (items, users, r.T, seen.T)):
            for i in range(len(out)):
                a = other[mask[i]]
                out[i] = np.linalg.solve(a.T @ a + ridge * np.eye(rank), a.T @ values[i, mask[i]])
    return np.asarray(users @ items.T + mean)


def adjacency() -> Tensor:
    a = torch.eye(len(TOPICS))
    for child, parent in BUILDS_ON:
        i, j = TOPICS.index(child), TOPICS.index(parent)
        a[i, j] = a[j, i] = 1
    scale = a.sum(1).rsqrt()
    return scale[:, None] * a * scale[None, :]


class GraphNet(nn.Module):
    """Two graph convolutions: a topic's estimate borrows from its neighbours."""

    def __init__(self, width: int = 16, graph: Tensor | None = None) -> None:
        super().__init__()
        self.graph = adjacency() if graph is None else graph
        self.topic = nn.Parameter(torch.randn(len(TOPICS), width) * 0.1)
        self.first, self.second = nn.Linear(width + 2, width), nn.Linear(width, 1)

    def forward(self, observed: Tensor) -> Tensor:
        """observed: (students, topics, 2) holding share right and whether seen at all."""
        x = torch.cat([observed, self.topic.expand(len(observed), -1, -1)], dim=2)
        h = torch.relu(self.graph @ self.first(x))
        scores: Tensor = self.second(self.graph @ h).squeeze(-1)
        return scores


def graph_experiment(students: int, steps: int, seed: int = 0) -> dict[str, float]:
    """Predict mastery of a hidden topic from the others, with and without the graph."""
    rng = np.random.default_rng(seed)
    skill = np.zeros((students, len(TOPICS)))
    skill[:, 0] = rng.normal(0, 1, students)
    for i, name in enumerate(TOPICS[1:], start=1):
        parents = [TOPICS.index(p) for c, p in BUILDS_ON if c == name]
        skill[:, i] = skill[:, parents].mean(1) + rng.normal(0, 0.5, students)
    truth = torch.tensor(1 / (1 + np.exp(-skill)), dtype=torch.float32)
    share = torch.tensor(rng.binomial(8, truth.numpy()) / 8, dtype=torch.float32)
    observed = torch.stack([share, torch.ones_like(share)], 2)
    cut, out = students * 3 // 4, {}
    for name, graph in (("topic_graph", None), ("no_links", torch.eye(len(TOPICS)))):
        torch.manual_seed(seed)
        model = GraphNet(graph=graph)
        opt = torch.optim.Adam(model.parameters(), 1e-2)
        for _ in range(steps):
            hidden = torch.randint(len(TOPICS), (cut,))
            x = observed[:cut].clone()
            x[torch.arange(cut), hidden] = 0
            guess = torch.sigmoid(model(x))[torch.arange(cut), hidden]
            opt.zero_grad()
            ((guess - truth[:cut][torch.arange(cut), hidden]) ** 2).mean().backward()
            opt.step()
        errors = []
        for h in range(len(TOPICS)):
            x = observed[cut:].clone()
            x[:, h] = 0
            with torch.no_grad():
                errors.append(float(((torch.sigmoid(model(x))[:, h] - truth[cut:, h]) ** 2).mean()))
        out[name] = float(np.sqrt(np.mean(errors)))
    return out


def tabular_net(x: Tensor, y: Tensor, epochs: int, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-2)
    for _ in range(epochs):
        for rows in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(model(x[rows])[:, 0], y[rows]).backward()
            opt.step()
    return model.eval()


def federated(
    parts: list[tuple[Array, Array]], rounds: int, lr: float = 0.5, local_steps: int = 5
) -> Array:
    """FedAvg for logistic regression: schools send weights, never rows."""
    if not parts:
        raise ValueError("need at least one school")
    weights = np.zeros(parts[0][0].shape[1] + 1)
    sizes = [len(y) for _, y in parts]
    for _ in range(rounds):
        updates = []
        for x, y in parts:
            w = weights.copy()
            design = np.c_[x, np.ones(len(x))]
            for _ in range(local_steps):
                p = 1 / (1 + np.exp(-design @ w))
                w -= lr * design.T @ (p - y) / len(y)
            updates.append(w)
        weights = np.average(updates, axis=0, weights=sizes)
    return weights


def export_for_device(model: nn.Module, example: Tensor) -> tuple[bytes, Any]:
    """A self-contained program file (torch.export) that runs without the Python class."""
    program = torch.export.export(model.eval(), (example,))
    buffer = io.BytesIO()
    torch.export.save(program, buffer)
    loaded = torch.export.load(io.BytesIO(buffer.getvalue())).module()
    return buffer.getvalue(), loaded


def shared_wrong_answers(answers: list[list[int]], key: list[int]) -> list[tuple[int, int, int]]:
    """Exam integrity: pairs of students by how many identical *wrong* answers they share.

    A high count is a reason for a teacher to look, never proof of copying.
    """
    wrong = [
        {(i, a) for i, (a, k) in enumerate(zip(row, key, strict=True)) if a != k} for row in answers
    ]
    pairs = [
        (len(wrong[i] & wrong[j]), i, j)
        for i in range(len(answers))
        for j in range(i + 1, len(answers))
    ]
    return [(i, j, n) for n, i, j in sorted(pairs, reverse=True) if n]
