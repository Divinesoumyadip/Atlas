"""Learning one batch at a time, and choosing which examples are worth labelling."""

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression, SGDClassifier

Array = NDArray[np.float64]
Labels = NDArray[np.int64]


def online(x: Array, y: Labels, batch: int, seed: int = 0) -> tuple[SGDClassifier, list[float]]:
    """Test-then-train: each batch is scored before the model learns from it."""
    model = SGDClassifier(loss="log_loss", alpha=1e-3, random_state=seed)
    model.partial_fit(x[:batch], y[:batch], classes=np.array([0, 1]))
    scores = []
    for start in range(batch, len(x), batch):
        xb, yb = x[start : start + batch], y[start : start + batch]
        scores.append(float((model.predict(xb) == yb).mean()))
        model.partial_fit(xb, yb)
    return model, scores


def active(x: Array, y: Labels, budget: int, pick: str, seed: int = 0) -> LogisticRegression:
    """Label `budget` rows, ten at a time, at random or where the model is least sure."""
    if pick not in ("random", "uncertain"):
        raise ValueError("pick 'random' or 'uncertain'")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    known = list(order[:20])
    while True:
        model = LogisticRegression(max_iter=2000).fit(x[known], y[known])
        if len(known) >= budget:
            return model
        rest = np.setdiff1d(order, known, assume_unique=True)
        if pick == "uncertain":
            margin = np.abs(model.predict_proba(x[rest])[:, 1] - 0.5)
            known.extend(rest[np.argsort(margin)[:10]])
        else:
            known.extend(rest[:10])
