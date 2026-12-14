"""A multi-layer perceptron built on the autograd engine."""

from itertools import pairwise

import numpy as np

from atlas.nn.autograd import Array, Tensor


def init_weights(sizes: list[int], seed: int) -> list[Array]:
    """He initialisation: [W1, b1, W2, b2, ...]."""
    if len(sizes) < 2 or min(sizes) < 1:
        raise ValueError("need at least an input and an output size")
    rng = np.random.default_rng(seed)
    out: list[Array] = []
    for n_in, n_out in pairwise(sizes):
        out += [rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out)), np.zeros(n_out)]
    return out


def forward(params: list[Tensor], x: Tensor) -> Tensor:
    for i in range(0, len(params), 2):
        x = x @ params[i] + params[i + 1]
        if i + 2 < len(params):
            x = x.relu()
    return x
