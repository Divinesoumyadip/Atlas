"""Probability metrics, including calibration."""

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

Array = NDArray[np.float64]


def expected_calibration_error(y: NDArray[np.int64], p: Array, bins: int = 10) -> float:
    """Average gap between predicted and observed success, weighted by bin size."""
    if len(y) != len(p) or len(y) == 0 or bins < 1:
        raise ValueError("need equal, non-empty y and p, and at least one bin")
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(
        sum(
            abs(p[which == b].mean() - y[which == b].mean()) * (which == b).mean()
            for b in np.unique(which)
        )
    )


def metrics(y: NDArray[np.int64], p: Array) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "log_loss": float(log_loss(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)),
        "ece": expected_calibration_error(y, p),
    }
