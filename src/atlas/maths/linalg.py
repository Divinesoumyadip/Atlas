"""Linear algebra: solving, least squares, SVD and PCA."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def _finite(x: ArrayLike, ndim: int, name: str) -> Array:
    a = np.array(x, dtype=np.float64)  # always a copy, so callers' data is never changed
    if a.ndim != ndim or a.size == 0:
        raise ValueError(f"{name} must be a non-empty {ndim}-D array, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return a


def cosine_similarity(u: ArrayLike, v: ArrayLike) -> float:
    """Cosine of the angle between two vectors: dot(u, v) / (|u| |v|). O(n)."""
    a, b = _finite(u, 1, "u"), _finite(v, 1, "v")
    if a.shape != b.shape:
        raise ValueError("u and v must have the same length")
    scale = float(np.sqrt(a @ a) * np.sqrt(b @ b))
    if scale == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return float(np.clip(a @ b / scale, -1.0, 1.0))


def solve(matrix: ArrayLike, rhs: ArrayLike) -> Array:
    """Solve Ax = b by Gaussian elimination with partial pivoting. O(n^3).

    A small residual does not mean a small error: on ill-conditioned matrices the
    answer can be badly wrong (see scripts/measure_p0.py).
    """
    a, b = _finite(matrix, 2, "matrix"), _finite(rhs, 1, "rhs")
    n = a.shape[0]
    if a.shape != (n, n) or b.shape != (n,):
        raise ValueError("matrix must be square and match the length of rhs")
    tiny = n * np.finfo(np.float64).eps * np.abs(a).max()
    for col in range(n):
        pivot = col + int(np.argmax(np.abs(a[col:, col])))
        if abs(a[pivot, col]) <= tiny:
            raise ValueError("matrix is singular to working precision")
        a[[col, pivot]], b[[col, pivot]] = a[[pivot, col]], b[[pivot, col]]
        factors = a[col + 1 :, col] / a[col, col]
        a[col + 1 :] -= np.outer(factors, a[col])
        b[col + 1 :] -= factors * b[col]
    x = np.zeros(n)
    for row in range(n - 1, -1, -1):
        x[row] = (b[row] - a[row, row + 1 :] @ x[row + 1 :]) / a[row, row]
    return x


def svd(matrix: ArrayLike, max_sweeps: int = 60) -> tuple[Array, Array, Array]:
    """Thin SVD (U, s, Vt) by one-sided Jacobi rotations. Needs rows >= columns.

    Chosen over eigen-decomposing A^T A, which squares the condition number.
    Columns of U that belong to a zero singular value are left as zeros.
    """
    u = _finite(matrix, 2, "matrix")
    m, n = u.shape
    if m < n:
        raise ValueError("svd needs at least as many rows as columns")
    v = np.eye(n)
    eps = np.finfo(np.float64).eps
    # Columns smaller than this are rounding noise and are not worth rotating.
    floor = (eps * np.linalg.norm(u)) ** 2
    for _ in range(max_sweeps):
        rotated = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                alpha, beta = u[:, i] @ u[:, i], u[:, j] @ u[:, j]
                gamma = u[:, i] @ u[:, j]
                if min(alpha, beta) <= floor or abs(gamma) <= m * eps * np.sqrt(alpha * beta):
                    continue
                rotated = True
                zeta = (beta - alpha) / (2 * gamma)
                t = np.copysign(1.0, zeta) / (abs(zeta) + np.hypot(1.0, zeta))
                c = 1 / np.hypot(1.0, t)
                s = c * t
                rotation = np.array([[c, s], [-s, c]])
                u[:, [i, j]] = u[:, [i, j]] @ rotation
                v[:, [i, j]] = v[:, [i, j]] @ rotation
        if not rotated:
            break
    else:
        raise RuntimeError("svd did not converge")
    sigma = np.sqrt((u * u).sum(axis=0))
    order = np.argsort(sigma)[::-1]
    u, sigma, v = u[:, order], sigma[order], v[:, order]
    keep = sigma > eps * max(m, n) * sigma[0]
    u = np.where(keep, u / np.where(keep, sigma, 1.0), 0.0)
    return u, np.where(keep, sigma, 0.0), v.T


def least_squares(matrix: ArrayLike, rhs: ArrayLike) -> Array:
    """Minimum-norm x that minimises |Ax - b|, using the SVD."""
    b = _finite(rhs, 1, "rhs")
    u, s, vt = svd(matrix)
    if b.shape != (u.shape[0],):
        raise ValueError("rhs must have one value per row of matrix")
    inverse = np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)
    return np.asarray(vt.T @ (inverse * (u.T @ b)), dtype=np.float64)


def pca(data: ArrayLike, k: int) -> tuple[Array, Array]:
    """Top-k principal directions (rows) and the variance each one explains."""
    x = _finite(data, 2, "data")
    if x.shape[0] < 2 or not 1 <= k <= x.shape[1]:
        raise ValueError("need at least 2 rows and 1 <= k <= number of columns")
    _, s, vt = svd(x - x.mean(axis=0))
    return vt[:k], s[:k] ** 2 / (x.shape[0] - 1)
