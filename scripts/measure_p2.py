"""P2: mastery models on students never seen in training, over five simulated cohorts."""

import json
from functools import partial
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    f1_score,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from atlas.mastery.evaluate import metrics
from atlas.mastery.features import NAMES, Table, build_table, split_by_student
from atlas.mastery.models import calibrate, fit_boosting, fit_logistic
from atlas.mastery.simulate import simulate
from record import record

SEEDS = [0, 1, 2, 3, 4]
STUDENTS = 1000


def one_cohort(seed: int) -> dict[str, dict[str, float]]:
    t = build_table(simulate(STUDENTS, seed))
    train, valid, test = split_by_student(t, seed)
    logistic, boosting = fit_logistic(t, train, valid), fit_boosting(t, train, valid, seed)
    models = {
        "base_rate": lambda x: np.full(len(x), t.y[train].mean()),
        "logistic": logistic,
        "boosting": boosting,
        "logistic_isotonic": calibrate(logistic, t, valid),
        "boosting_isotonic": calibrate(boosting, t, valid),
    }
    out = {name: metrics(t.y[test], f(t.x[test])) for name, f in models.items()}
    out["oracle_true_probability"] = metrics(t.y[test], t.true_p[test])
    cold = test & (t.position < 5)
    out["logistic_first_5_attempts"] = metrics(t.y[cold], logistic(t.x[cold]))
    return out


def scores(model: Any, data: np.ndarray) -> np.ndarray:
    for method in ("predict_proba", "decision_function"):
        if hasattr(model, method):
            out = getattr(model, method)(data)
            return np.asarray(out[:, 1] if out.ndim == 2 else out)
    return np.asarray(model.predict(data))


def model_zoo(t: Table, seed: int) -> dict[str, object]:
    """One cohort, validation students only: a wide look, not a model selection."""
    train, valid, _ = split_by_student(t, seed)
    x, y = t.x[train], t.y[train]
    xv, yv = t.x[valid], t.y[valid]
    few = np.random.default_rng(seed).choice(len(x), 3000, replace=False)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    models = {
        "linear_regression": LinearRegression(),
        "lasso_logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=100, l1_ratio=1, solver="saga", max_iter=3000),
        ),
        "ridge_logistic": logistic,
        "knn_50": make_pipeline(StandardScaler(), KNeighborsClassifier(50)),
        "naive_bayes": GaussianNB(),
        "tree_depth_4": DecisionTreeClassifier(max_depth=4, random_state=seed),
        "tree_unlimited": DecisionTreeClassifier(random_state=seed),
        "random_forest": RandomForestClassifier(100, min_samples_leaf=20, random_state=seed),
        "svm_3000_rows": make_pipeline(StandardScaler(), SVC()),
        "stacking": StackingClassifier(
            [("nb", GaussianNB()), ("tree", DecisionTreeClassifier(max_depth=4))],
            final_estimator=LogisticRegression(),
        ),
    }
    table = {}
    for name, model in models.items():
        rows = few if name.startswith("svm") else slice(None)
        model.fit(x[rows], y[rows])
        score = partial(scores, model)
        s = score(xv)
        threshold = 0.0 if name.startswith("svm") else 0.5
        label = (s > threshold).astype(int)
        table[name] = {
            "train_accuracy": float(accuracy_score(y, score(x) > threshold)),
            "accuracy": float(accuracy_score(yv, label)),
            "precision": float(precision_score(yv, label)),
            "recall": float(recall_score(yv, label)),
            "f1": float(f1_score(yv, label)),
            "pr_auc": float(average_precision_score(yv, s)),
        }
        if name == "linear_regression":
            table[name]["mse"] = float(mean_squared_error(yv, s))
    folds = cross_val_score(
        logistic, x, y, groups=t.student[train], cv=GroupKFold(5), scoring="neg_log_loss"
    )
    logistic.fit(x, y)
    importance = permutation_importance(
        logistic, xv, yv, n_repeats=5, random_state=seed, scoring="neg_log_loss"
    )
    top = np.argsort(importance.importances_mean)[::-1][:5]

    # Unsupervised: do students group by how they do on each skill?
    ids = np.unique(t.student)
    profile = np.array(
        [
            [
                (t.y[(t.student == s) & (t.x[:, k] == 1)].sum() + 1)
                / ((t.x[t.student == s, k] == 1).sum() + 2)
                for k in range(6)
            ]
            for s in ids
        ]
    )
    pca = PCA(2).fit(profile)
    kmeans = KMeans(3, n_init=10, random_state=seed).fit_predict(profile)
    tree = AgglomerativeClustering(3).fit_predict(profile)
    return {
        "validation": table,
        "cv_log_loss_mean": float(-folds.mean()),
        "cv_log_loss_sd": float(folds.std()),
        "top_features": {NAMES[i]: float(importance.importances_mean[i]) for i in top},
        "students_pca_variance_share": pca.explained_variance_ratio_.tolist(),
        "kmeans_vs_hierarchical_agreement_ari": float(adjusted_rand_score(kmeans, tree)),
    }


def main() -> None:
    runs = [one_cohort(seed) for seed in SEEDS]
    summary = {
        model: {
            m: {
                "mean": float(np.mean([r[model][m] for r in runs])),
                "sd": float(np.std([r[model][m] for r in runs], ddof=1)),
            }
            for m in runs[0][model]
        }
        for model in runs[0]
    }
    gaps = [r["logistic"]["log_loss"] - r["boosting"]["log_loss"] for r in runs]
    zoo = model_zoo(build_table(simulate(STUDENTS, 0)), 0)
    record(
        "p2",
        {"seeds": SEEDS, "students": STUDENTS, "data": "synthetic (atlas.mastery.simulate)"},
        {"test": summary, "logistic_minus_boosting_log_loss_by_seed": gaps, "zoo": zoo},
    )
    for model, m in summary.items():
        print(model, {k: f"{v['mean']:.4f}+-{v['sd']:.4f}" for k, v in m.items()})
    print("gaps", gaps)
    print(json.dumps(zoo))


if __name__ == "__main__":
    main()
