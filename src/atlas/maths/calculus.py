"""Numerical calculus and plain gradient descent.

gradient_check is the tool P3 will use to prove the hand-written autograd is right.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]
Scalar = Callable[[Array], float]
Vector = Callable[[Array], Array]

_EPS = float(np.finfo(np.float64).eps)


def jacobian(f: Vector, x: ArrayLike, step: float = _EPS ** (1 / 3)) -> Array:
    """Jacobian by central differences. Row i, column j is df_i / dx_j."""
    point = np.array(x, dtype=np.float64)
    if point.ndim != 1 or step <= 0:
        raise ValueError("x must be 1-D and step must be positive")
    columns = []
    for j in range(point.size):
        h = step * max(1.0, abs(point[j]))
        up, down = point.copy(), point.copy()
        up[j] += h
        down[j] -= h
        columns.append((np.asarray(f(up)) - np.asarray(f(down))) / (up[j] - down[j]))
    return np.asarray(np.stack(columns, axis=-1), dtype=np.float64)


def gradient(f: Scalar, x: ArrayLike, step: float = _EPS ** (1 / 3)) -> Array:
    """Gradient of a scalar function."""
    row: Array = jacobian(lambda p: np.array([f(p)]), x, step)[0]
    return row


def hessian(f: Scalar, x: ArrayLike) -> Array:
    """Matrix of second derivatives, symmetrised to cancel rounding noise."""
    h = jacobian(lambda p: gradient(f, p, _EPS**0.25), x, _EPS**0.25)
    return np.asarray((h + h.T) / 2, dtype=np.float64)


def gradient_check(f: Scalar, grad: Vector, x: ArrayLike) -> float:
    """Relative difference between an analytic gradient and the numerical one."""
    point = np.array(x, dtype=np.float64)
    analytic, numeric = grad(point), gradient(f, point)
    scale = max(float(np.linalg.norm(analytic) + np.linalg.norm(numeric)), _EPS)
    return float(np.linalg.norm(analytic - numeric)) / scale


def simpson(f: Callable[[float], float], a: float, b: float, intervals: int = 100) -> float:
    """Definite integral by Simpson's rule. intervals must be even."""
    if intervals < 2 or intervals % 2:
        raise ValueError("intervals must be an even number, at least 2")
    h = (b - a) / intervals
    total = f(a) + f(b)
    total += sum((4 if i % 2 else 2) * f(a + i * h) for i in range(1, intervals))
    return total * h / 3


def gradient_descent(
    grad: Vector, start: ArrayLike, rate: float, tolerance: float = 1e-8, max_steps: int = 10_000
) -> tuple[Array, int]:
    """Minimise by stepping against the gradient. Returns (point, steps taken).

    Raises instead of returning a bad answer when it diverges or runs out of steps.
    """
    x = np.array(start, dtype=np.float64)
    for taken in range(max_steps):
        g = grad(x)
        norm = float(np.linalg.norm(g))
        if not np.isfinite(norm) or norm > 1e12:
            raise RuntimeError(f"diverged after {taken} steps; lower the rate")
        if norm <= tolerance:
            return x, taken
        x = x - rate * g
    raise RuntimeError(f"no convergence in {max_steps} steps")
