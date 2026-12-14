"""A/B testing: does a new hint raise the share of students who get the next question right?"""

from statistics import NormalDist

import numpy as np

NORMAL = NormalDist()


def two_proportions(right_a: int, n_a: int, right_b: int, n_b: int) -> tuple[float, float]:
    """Difference B minus A and its two-sided p-value (pooled z-test)."""
    if min(n_a, n_b) < 1 or not (0 <= right_a <= n_a and 0 <= right_b <= n_b):
        raise ValueError("counts must fit their group sizes")
    difference = right_b / n_b - right_a / n_a
    pooled = (right_a + right_b) / (n_a + n_b)
    se = (pooled * (1 - pooled) * (1 / n_a + 1 / n_b)) ** 0.5
    return difference, 2 * NORMAL.cdf(-abs(difference) / se) if se else 1.0


def sample_size(base: float, lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Students needed in each group to detect `lift` over `base`."""
    other = base + lift
    if not (0 < base < 1 and 0 < other < 1 and lift):
        raise ValueError("rates must lie between 0 and 1 and differ")
    z = NORMAL.inv_cdf(1 - alpha / 2) + NORMAL.inv_cdf(power)
    return int(np.ceil(z**2 * (base * (1 - base) + other * (1 - other)) / lift**2))


def rejection_rate(base: float, lift: float, n: int, runs: int, seed: int) -> float:
    """Share of simulated experiments that call a difference significant at 5%."""
    rng = np.random.default_rng(seed)
    a, b = rng.binomial(n, base, runs), rng.binomial(n, base + lift, runs)
    return float(
        np.mean(
            [two_proportions(int(x), n, int(y), n)[1] < 0.05 for x, y in zip(a, b, strict=True)]
        )
    )
