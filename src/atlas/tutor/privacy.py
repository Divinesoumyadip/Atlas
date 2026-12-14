"""Publishing class counts without revealing one student: Laplace noise."""

import numpy as np


def noisy_count(true_count: int, epsilon: float, rng: np.random.Generator) -> float:
    """Epsilon-differentially private count, when one student changes it by at most 1.

    Each release spends privacy budget, so do not call it again and again on the same data.
    """
    if epsilon <= 0 or true_count < 0:
        raise ValueError("need a positive epsilon and a non-negative count")
    return float(true_count + rng.laplace(0, 1 / epsilon))
