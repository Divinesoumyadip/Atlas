"""Knowledge tracing as a graphical model, uplift from a randomised hint, and learning bounds."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Bkt:
    """A hidden Markov model: a skill is known or not, and can only go from not to known."""

    prior: float
    learn: float
    guess: float
    slip: float

    def step(self, known: float, correct: int) -> tuple[float, float]:
        """Predict this answer, then update belief. Returns (chance correct, new belief)."""
        p = known * (1 - self.slip) + (1 - known) * self.guess
        seen = known * (1 - self.slip if correct else self.slip) / (p if correct else 1 - p)
        return p, seen + (1 - seen) * self.learn

    def predict(self, answers: list[int]) -> list[float]:
        known, out = self.prior, []
        for answer in answers:
            p, known = self.step(known, answer)
            out.append(p)
        return out


def bkt_loss(model: Bkt, sequences: list[list[int]]) -> float:
    total = count = 0.0
    for answers in sequences:
        for p, y in zip(model.predict(answers), answers, strict=True):
            total -= np.log(p if y else 1 - p)
            count += 1
    return float(total / count)


def fit_bkt(sequences: list[list[int]]) -> Bkt:
    """Grid search. Guess and slip are capped below 0.4 so 'known' keeps its meaning."""
    grid = product((0.2, 0.4, 0.6), (0.02, 0.08, 0.2), (0.15, 0.25, 0.35), (0.05, 0.15, 0.25))
    return min((Bkt(*g) for g in grid), key=lambda m: bkt_loss(m, sequences))


def hint_trial(n: int, seed: int) -> tuple[Array, Array, Array, Array]:
    """Randomised: a hint helps weak students and slightly hinders strong ones."""
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 1, n)
    treated = rng.integers(0, 2, n).astype(float)
    base = 1 / (1 + np.exp(-ability))
    effect = 0.25 / (1 + np.exp(2 * ability)) - 0.05
    y = (rng.random(n) < np.clip(base + treated * effect, 0, 1)).astype(float)
    return ability[:, None], treated, y, effect


def t_learner(x: Array, treated: Array, y: Array, new: Array) -> Array:
    """Uplift: fit one model per arm and subtract their predictions."""
    arms = [LogisticRegression().fit(x[treated == t], y[treated == t]) for t in (0, 1)]
    return np.asarray(arms[1].predict_proba(new)[:, 1] - arms[0].predict_proba(new)[:, 1])


def shatters_intervals(points: list[float]) -> bool:
    """Can 'inside [a, b]' produce every labelling of these points? True up to two points."""
    ordered = sorted(set(points))
    ranges: list[set[float]] = [set()] + [set(ordered[i : j + 1]) for i in range(len(ordered))
                        for j in range(i, len(ordered))]  # fmt: skip
    return len({frozenset(r) for r in ranges}) == int(2 ** len(ordered))


def vc_bound(train_error: float, n: int, vc: int, delta: float = 0.05) -> float:
    """Vapnik's upper bound on true error, holding with probability 1 - delta."""
    if n < 1 or vc < 1 or not 0 < delta < 1:
        raise ValueError("need n >= 1, vc >= 1 and 0 < delta < 1")
    complexity = vc * (np.log(2 * n / vc) + 1) + np.log(4 / delta)
    return float(min(1.0, train_error + np.sqrt(complexity / n)))
