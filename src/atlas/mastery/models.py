"""The two P2 models, with settings chosen on validation students only."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from atlas.mastery.features import Table

Array = NDArray[np.float64]
Predict = Callable[[Array], Array]
Mask = NDArray[np.bool_]


def _best(table: Table, train: Mask, valid: Mask, candidates: list[object]) -> Predict:
    scored = []
    for i, model in enumerate(candidates):
        model.fit(table.x[train], table.y[train])  # type: ignore[attr-defined]
        p = model.predict_proba(table.x[valid])[:, 1]  # type: ignore[attr-defined]
        scored.append((log_loss(table.y[valid], p), i))
    model = candidates[min(scored)[1]]
    return lambda x: np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)  # type: ignore[attr-defined]


def fit_logistic(table: Table, train: Mask, valid: Mask) -> Predict:
    return _best(
        table,
        train,
        valid,
        [
            make_pipeline(StandardScaler(), LogisticRegression(alpha=a, max_iter=2000))
            for a in (100.0, 10.0, 1.0)
        ],
    )


def fit_boosting(table: Table, train: Mask, valid: Mask, seed: int) -> Predict:
    return _best(
        table,
        train,
        valid,
        [
            HistGradientBoostingClassifier(
                max_depth=depth,
                learning_rate=0.05,
                max_iter=200,
                early_stopping=False,
                random_state=seed,
            )
            for depth in (2, 3, 5)
        ],
    )


def calibrate(predict: Predict, table: Table, valid: Mask) -> Predict:
    """Isotonic regression fitted on validation students."""
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    iso.fit(predict(table.x[valid]), table.y[valid])
    return lambda x: np.asarray(iso.predict(predict(x)), dtype=np.float64)
