"""Probability, statistics and information measures.

ATLAS uses: Bayes for updating a mastery belief, the binomial for spotting lucky
guessing, Wilson intervals for honest accuracy numbers, and a permutation test for
comparing two tutor variants.
"""

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def _probability(p: float, name: str = "p") -> float:
    if not 0 <= p <= 1:
        raise ValueError(f"{name} must be between 0 and 1, got {p}")
    return p


def bayes(prior: float, likelihood: float, likelihood_if_not: float) -> float:
    """P(H | E) from P(H), P(E | H) and P(E | not H)."""
    _probability(prior, "prior")
    _probability(likelihood, "likelihood")
    _probability(likelihood_if_not, "likelihood_if_not")
    evidence = prior * likelihood + (1 - prior) * likelihood_if_not
    if evidence == 0:
        raise ValueError("the evidence has probability zero under this model")
    return prior * likelihood / evidence


def binomial_pmf(k: int, n: int, p: float) -> float:
    """Chance of exactly k successes in n independent tries."""
    _probability(p)
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def poisson_pmf(k: int, rate: float) -> float:
    """Chance of k events when `rate` are expected. Computed in logs to avoid overflow."""
    if k < 0 or rate <= 0:
        raise ValueError("need k >= 0 and rate > 0")
    return math.exp(k * math.log(rate) - rate - math.lgamma(k + 1))


def normal_pdf(x: float, mean: float = 0.0, sd: float = 1.0) -> float:
    if sd <= 0:
        raise ValueError("sd must be positive")
    z = (x - mean) / sd
    return math.exp(-z * z / 2) / (sd * math.sqrt(2 * math.pi))


def covariance(x: ArrayLike, y: ArrayLike) -> float:
    """Sample covariance (divides by n - 1). covariance(x, x) is the variance."""
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.size < 2:
        raise ValueError("need two 1-D samples of equal length, at least 2")
    return float((a - a.mean()) @ (b - b.mean()) / (a.size - 1))


def beta_map(successes: int, trials: int, alpha: float = 1.0, beta: float = 1.0) -> float:
    """MAP success rate under a Beta(alpha, beta) prior. Beta(1, 1) gives the MLE."""
    if not 0 <= successes <= trials or alpha < 1 or beta < 1:
        raise ValueError("need 0 <= successes <= trials and alpha, beta >= 1")
    denominator = trials + alpha + beta - 2
    if denominator == 0:
        raise ValueError("no data and a flat prior: the estimate is undefined")
    return (successes + alpha - 1) / denominator


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Confidence interval for a proportion that behaves well for small classes."""
    if trials <= 0 or not 0 <= successes <= trials or not 0 < confidence < 1:
        raise ValueError("need 0 <= successes <= trials, trials > 0, 0 < confidence < 1")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / trials
    centre = (p + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2)) / (1 + z * z / trials)
    return max(0.0, centre - half), min(1.0, centre + half)


def permutation_test(
    a: Sequence[float], b: Sequence[float], seed: int, rounds: int = 10_000
) -> float:
    """Two-sided p-value for a difference in means, by shuffling group labels."""
    if not a or not b or rounds < 1:
        raise ValueError("both groups need data and rounds must be positive")
    pooled = np.array([*a, *b], dtype=np.float64)
    observed = abs(np.mean(a) - np.mean(b))
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(rounds):
        shuffled = rng.permutation(pooled)
        difference = abs(shuffled[: len(a)].mean() - shuffled[len(a) :].mean())
        hits += int(difference >= observed - 1e-12)
    return float((hits + 1) / (rounds + 1))


def _distribution(p: ArrayLike) -> Array:
    a = np.asarray(p, dtype=np.float64)
    if a.ndim != 1 or (a < 0).any() or not math.isclose(a.sum(), 1.0, abs_tol=1e-9):
        raise ValueError("a distribution must be non-negative and sum to 1")
    return a


def entropy(p: ArrayLike) -> float:
    """Shannon entropy in bits."""
    a = _distribution(p)
    a = a[a > 0]
    return float(-(a * np.log2(a)).sum())


def kl_divergence(p: ArrayLike, q: ArrayLike) -> float:
    """KL(p || q) in bits. Infinite when q rules out something p allows."""
    a, b = _distribution(p), _distribution(q)
    if a.shape != b.shape:
        raise ValueError("p and q must have the same length")
    seen = a > 0
    if (b[seen] == 0).any():
        return math.inf
    return float((a[seen] * np.log2(a[seen] / b[seen])).sum())
