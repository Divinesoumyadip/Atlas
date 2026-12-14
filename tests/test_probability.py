import math
from collections.abc import Callable

import numpy as np
import pytest

from atlas.maths import probability as p
from atlas.maths.calculus import simpson


def test_one_right_answer_raises_belief_in_mastery() -> None:
    # Prior 0.4, a student who knows it answers right 90% of the time, a guesser 20%.
    assert p.bayes(0.4, 0.9, 0.2) == pytest.approx(0.75)


def test_distributions_sum_to_one() -> None:
    assert sum(p.binomial_pmf(k, 10, 0.3) for k in range(11)) == pytest.approx(1)
    assert sum(p.poisson_pmf(k, 4.0) for k in range(60)) == pytest.approx(1)
    assert simpson(p.normal_pdf, -8, 8, 400) == pytest.approx(1)


def test_covariance_matches_numpy() -> None:
    x, y = [1.0, 2.0, 4.0, 7.0], [2.0, 1.0, 5.0, 8.0]
    assert p.covariance(x, y) == pytest.approx(np.cov(x, y)[0, 1])


def test_mle_and_map() -> None:
    assert p.beta_map(3, 3) == 1.0  # MLE: three from three looks like certainty
    assert p.beta_map(3, 3, 2, 2) == pytest.approx(0.8)  # a prior is more careful


def test_wilson_interval_stays_in_range_for_small_samples() -> None:
    low, high = p.wilson_interval(3, 3)
    assert 0.4 < low < 0.5
    assert high == 1.0


def test_permutation_test() -> None:
    assert p.permutation_test([9, 10, 11, 12, 13], [1, 2, 3, 4, 5], seed=0) < 0.02
    assert p.permutation_test([1, 2, 3], [1, 2, 3], seed=0) == 1.0


def test_entropy_and_kl() -> None:
    assert p.entropy([0.5, 0.5]) == 1.0
    assert p.entropy([1.0, 0.0]) == 0.0
    assert p.kl_divergence([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert p.kl_divergence([0.5, 0.5], [1.0, 0.0]) == math.inf


@pytest.mark.parametrize(
    "call",
    [
        lambda: p.bayes(1.2, 0.5, 0.5),
        lambda: p.bayes(0.0, 0.5, 0.0),
        lambda: p.binomial_pmf(3, 2, 0.5),
        lambda: p.poisson_pmf(1, 0),
        lambda: p.normal_pdf(0, sd=0),
        lambda: p.covariance([1], [1]),
        lambda: p.beta_map(2, 1),
        lambda: p.beta_map(0, 0),
        lambda: p.wilson_interval(1, 0),
        lambda: p.permutation_test([], [1], seed=0),
        lambda: p.entropy([0.2, 0.2]),
        lambda: p.kl_divergence([1.0], [0.5, 0.5]),
    ],
)
def test_bad_input_is_rejected(call: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        call()
