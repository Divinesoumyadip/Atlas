"""Seeing structure: 2-D maps of students, odd sessions, and kernel methods from scratch."""

import warnings

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE, trustworthiness

Array = NDArray[np.float64]


def maps(x: Array, seed: int = 0) -> dict[str, float]:
    """How well each 2-D picture keeps neighbours (1 is perfect)."""
    with warnings.catch_warnings():
        # umap warns that its optional TensorFlow part is missing; we do not use that part.
        warnings.simplefilter("ignore", ImportWarning)
        from umap.umap_ import UMAP  # slow to import, so only when used

    drawn = {
        "pca": PCA(2).fit_transform(x),
        "tsne": TSNE(2, random_state=seed, perplexity=20).fit_transform(x),
        "umap": UMAP(
            n_components=2, random_state=seed, n_jobs=1, compatibility_layout=True
        ).fit_transform(x),
    }
    return {name: float(trustworthiness(x, y, n_neighbors=10)) for name, y in drawn.items()}


def sessions(n: int, odd: int, seed: int) -> tuple[Array, NDArray[np.bool_]]:
    """(seconds per answer, share correct) per session; the odd ones are fast and perfect."""
    rng = np.random.default_rng(seed)
    normal = np.c_[rng.lognormal(np.log(40), 0.3, n - odd), rng.beta(6, 4, n - odd)]
    copied = np.c_[rng.lognormal(np.log(5), 0.3, odd), rng.beta(30, 1, odd)]
    truth = np.r_[np.zeros(n - odd, bool), np.ones(odd, bool)]
    return np.log(np.vstack([normal, copied]) + np.array([0, 0.01])), truth


def unusual(x: Array, share: float, seed: int = 0) -> NDArray[np.bool_]:
    model = IsolationForest(contamination=share, random_state=seed).fit(x)
    return np.asarray(model.predict(x) == -1)


def rbf(a: Array, b: Array, length: float) -> Array:
    if length <= 0:
        raise ValueError("length must be positive")
    squared = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return np.asarray(np.exp(-squared / (2 * length**2)))


class GaussianProcess:
    """GP regression with an RBF kernel: kernel ridge that also says how unsure it is."""

    def __init__(self, x: Array, y: Array, length: float, noise: float) -> None:
        self.x, self.length, self.mean = x, length, float(y.mean())
        k = rbf(x, x, length) + noise**2 * np.eye(len(x))
        self.chol = np.linalg.cholesky(k)
        self.alpha = np.linalg.solve(self.chol.T, np.linalg.solve(self.chol, y - self.mean))

    def predict(self, x: Array) -> tuple[Array, Array]:
        k = rbf(x, self.x, self.length)
        v = np.linalg.solve(self.chol, k.T)
        variance = np.maximum(1 - (v**2).sum(axis=0), 0)
        return self.mean + k @ self.alpha, np.sqrt(variance)
