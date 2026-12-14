"""Digit images for the vision experiments."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def load_mnist(folder: Path, seed: int = 0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Images in [0, 1] shaped (n, 1, side, side); four fifths train, one fifth test."""
    images, labels = [], []
    for digit in range(10):
        flat = np.array(json.loads((folder / f"{digit}.json").read_text())["data"], np.float32)
        side = 28
        found = flat.reshape(-1, side, side)
        images.append(found)
        labels.append(np.full(len(found), digit))
    x, y = np.concatenate(images), np.concatenate(labels)
    order = np.random.default_rng(seed).permutation(len(x))
    x, y, cut = x[order], y[order], len(x) * 4 // 5
    tx, ty = torch.from_numpy(x[:, None]), torch.from_numpy(y)
    return tx[:cut], ty[:cut], tx[cut:], ty[cut:]


def shift(x: Tensor, pixels: int, seed: int) -> Tensor:
    """Augmentation: move each image a few pixels, filling with background."""
    rng = np.random.default_rng(seed)
    padded = torch.nn.functional.pad(x, (pixels,) * 4)
    h, w = x.shape[-2:]
    moves = rng.integers(0, 2 * pixels + 1, (len(x), 2))
    return torch.stack(
        [img[:, a : a + h, b : b + w] for img, (a, b) in zip(padded, moves, strict=True)]
    )
