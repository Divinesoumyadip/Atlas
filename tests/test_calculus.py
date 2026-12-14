import math

import numpy as np
import pytest

from atlas.maths.calculus import (
    Array,
    gradient,
    gradient_check,
    gradient_descent,
    hessian,
    jacobian,
    simpson,
)


def bowl(x: Array) -> float:
    return float((x[0] - 3) ** 2 + 2 * (x[1] + 1) ** 2 + x[0] * x[1])


def bowl_grad(x: Array) -> Array:
    return np.array([2 * (x[0] - 3) + x[1], 4 * (x[1] + 1) + x[0]])


def test_chain_rule_gradient_passes_the_check() -> None:
    # d/dx sin(x^2) = cos(x^2) * 2x
    f = lambda x: float(np.sin(x @ x))  # noqa: E731
    assert gradient_check(f, lambda x: np.cos(x @ x) * 2 * x, [0.3, -0.7]) < 1e-8


def test_wrong_gradient_fails_the_check() -> None:
    assert gradient_check(bowl, lambda x: -bowl_grad(x), [1.0, 1.0]) > 0.5


def test_jacobian_and_hessian() -> None:
    j = jacobian(lambda x: np.array([x[0] * x[1], x[0] + x[1]]), [2.0, 5.0])
    np.testing.assert_allclose(j, [[5, 2], [1, 1]], atol=1e-8)
    np.testing.assert_allclose(hessian(bowl, [0.0, 0.0]), [[2, 1], [1, 4]], atol=1e-4)
    with pytest.raises(ValueError):
        gradient(bowl, [[1.0]])


def test_gradient_descent_finds_the_minimum() -> None:
    x, steps = gradient_descent(bowl_grad, [0.0, 0.0], rate=0.2)
    np.testing.assert_allclose(x, np.linalg.solve([[2, 1], [1, 4]], [6, -4]), atol=1e-7)
    assert steps > 0


@pytest.mark.parametrize(("rate", "max_steps"), [(1.0, 10_000), (1e-6, 10)])
def test_gradient_descent_fails_loudly(rate: float, max_steps: int) -> None:
    with pytest.raises(RuntimeError):
        gradient_descent(bowl_grad, [0.0, 0.0], rate=rate, max_steps=max_steps)


def test_simpson() -> None:
    assert simpson(math.sin, 0, math.pi) == pytest.approx(2, abs=1e-7)
    with pytest.raises(ValueError):
        simpson(math.sin, 0, 1, intervals=3)
