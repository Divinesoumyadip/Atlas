"""Canary and shadow routing, and drift detection."""

import hashlib

import numpy as np
from numpy.typing import ArrayLike


def in_canary(user: str, percent: int, feature: str = "model") -> bool:
    """A stable slice of users: the same person always gets the same answer."""
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    digest = hashlib.sha256(f"{feature}:{user}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 100 < percent


def population_stability(expected: ArrayLike, actual: ArrayLike, bins: int = 10) -> float:
    """PSI between two samples. A common rule of thumb calls above 0.2 a real shift."""
    a, b = np.asarray(expected, float), np.asarray(actual, float)
    if a.size == 0 or b.size == 0:
        raise ValueError("both samples need data")
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))[1:-1]
    share = [
        np.clip(np.bincount(np.searchsorted(edges, x), minlength=len(edges) + 1) / x.size, 1e-4, 1)
        for x in (a, b)
    ]
    return float(((share[1] - share[0]) * np.log(share[1] / share[0])).sum())
