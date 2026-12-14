"""Boosting libraries, imbalance, feature selection, explanations and a small AutoML."""

from typing import Any

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from lime.lime_tabular import LimeTabularExplainer
from numpy.typing import NDArray
from shap import LinearExplainer, TreeExplainer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import HalvingRandomSearchCV
from xgboost import XGBClassifier

Array = NDArray[np.float64]
Labels = NDArray[np.int64]


def boosting_models(seed: int = 0) -> dict[str, Any]:
    shared: dict[str, Any] = {"n_estimators": 200, "learning_rate": 0.05}
    return {
        "xgboost": XGBClassifier(**shared, max_depth=4, random_state=seed, n_jobs=1),
        "lightgbm": LGBMClassifier(**shared, num_leaves=15, random_state=seed, n_jobs=1,
                                   verbose=-1),
        "catboost": CatBoostClassifier(iterations=200, learning_rate=0.05, depth=4,
                                       random_seed=seed, thread_count=1, verbose=False,
                                       allow_writing_files=False),
    }  # fmt: skip


def threshold_for_recall(y: Labels, p: Array, recall: float) -> float:
    """The highest cut-off that still finds this share of positives (choose on validation)."""
    _, found, cuts = precision_recall_curve(y, p)
    good = np.flatnonzero(found[:-1] >= recall)
    return float(cuts[good[-1]])


def rare_event(x: Array, y: Labels, x_test: Array, y_test: Labels) -> dict[str, dict[str, float]]:
    """Three ways to handle a rare class, judged by what they find on untouched data."""
    half = len(x) // 2
    out = {}
    for name, weight in (("plain_at_0.5", None), ("class_weights", "balanced")):
        model = LogisticRegression(class_weight=weight, max_iter=2000).fit(x, y)
        label = model.predict(x_test)
        out[name] = {
            "recall": float(recall_score(y_test, label, zero_division=0)),
            "precision": float(precision_score(y_test, label, zero_division=0)),
        }
    model = LogisticRegression(max_iter=2000).fit(x[:half], y[:half])
    cut = threshold_for_recall(y[half:], model.predict_proba(x[half:])[:, 1], 0.7)
    label = model.predict_proba(x_test)[:, 1] >= cut
    out["chosen_threshold"] = {
        "recall": float(recall_score(y_test, label)),
        "precision": float(precision_score(y_test, label, zero_division=0)),
    }
    return out


def select_features(x: Array, y: Labels, keep: int, seed: int = 0) -> dict[str, list[int]]:
    info = mutual_info_classif(x, y, random_state=seed)
    lasso = LogisticRegression(l1_ratio=1, solver="newton-cd", alpha=100).fit(x, y)
    forest = RandomForestClassifier(50, min_samples_leaf=20, random_state=seed).fit(x, y)
    scores = {
        "mutual_information": info,
        "l1": np.abs(lasso.coef_[0]),
        "forest": forest.feature_importances_,
    }
    return {
        name: [int(i) for i in np.argsort(-s, kind="stable")[:keep]] for name, s in scores.items()
    }


def explain(
    model: LogisticRegression, background: Array, row: Array, seed: int = 0
) -> dict[str, Array]:
    """Per-feature contributions to one prediction, by SHAP and by LIME."""
    shap_values = LinearExplainer(model, background).shap_values(row[None])[0]
    lime = LimeTabularExplainer(background, discretize_continuous=False, random_state=seed)
    found = lime.explain_instance(row, model.predict_proba, num_features=len(row))
    weights = np.zeros(len(row))
    for index, weight in found.as_map()[1]:
        weights[index] = weight
    return {"shap": np.asarray(shap_values), "lime": weights}


def tree_explanation_error(model: XGBClassifier, rows: Array) -> float:
    """SHAP values plus the base value must add up to the model's raw output."""
    explainer = TreeExplainer(model)
    total = explainer.shap_values(rows).sum(axis=1) + explainer.expected_value
    return float(np.abs(total - model.predict(rows, output_margin=True)).max())


def auto_search(x: Array, y: Labels, seed: int = 0) -> dict[str, object]:
    """Successive halving: many settings on little data, the best ones on more."""
    search = HalvingRandomSearchCV(
        HistGradientBoostingClassifier(random_state=seed),
        {"learning_rate": [0.02, 0.05, 0.1, 0.3], "max_leaf_nodes": [7, 15, 31, 63],
         "max_iter": [50, 100, 200], "l2_regularization": [0.0, 1.0, 10.0]},
        n_candidates=24, factor=3, scoring="neg_log_loss", cv=3, random_state=seed,
        min_resources="exhaust",
    )  # fmt: skip
    search.fit(x, y)
    default = HistGradientBoostingClassifier(random_state=seed).fit(x, y)
    return {
        "best": search.best_params_,
        "search": search,
        "default_loss": lambda xt, yt: float(log_loss(yt, default.predict_proba(xt))),
    }
