"""Section 3, classical machine learning, on simulated data."""

from collections import defaultdict

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from atlas.checker import difficulty
from atlas.classical import forecast, inference, online, structure, tabular
from atlas.mastery.features import NAMES, build_table, split_by_student
from atlas.mastery.simulate import simulate
from record import record


def main() -> None:
    attempts = simulate(1000, 0)
    t = build_table(attempts)
    train, _, test = split_by_student(t, 0)
    scaler = StandardScaler().fit(t.x[train])
    x, y, xt, yt = scaler.transform(t.x[train]), t.y[train], scaler.transform(t.x[test]), t.y[test]
    out: dict[str, object] = {}

    boosting = {}
    for name, model in tabular.boosting_models().items():
        model.fit(x, y)
        boosting[name] = float(log_loss(yt, model.predict_proba(xt)[:, 1]))
        if name == "xgboost":
            out["shap_tree_additivity_error"] = tabular.tree_explanation_error(model, xt[:100])
    out["boosting_log_loss"] = boosting

    rng = np.random.default_rng(0)
    signal = rng.normal(size=(20_000, 3))
    rare = (signal[:, 0] + signal[:, 1] + rng.normal(0, 1, 20_000) > 3.3).astype(np.int64)
    out["imbalance"] = {"positive_share": float(rare.mean())} | tabular.rare_event(
        signal[:10_000], rare[:10_000], signal[10_000:], rare[10_000:]
    )
    out["features_top5"] = {
        k: [NAMES[i] for i in v] for k, v in tabular.select_features(x[:8000], y[:8000], 5).items()
    }
    logistic = LogisticRegression(max_iter=2000).fit(x, y)
    both = tabular.explain(logistic, x[:200], xt[0])
    out["shap_vs_lime_correlation"] = float(np.corrcoef(both["shap"], both["lime"])[0, 1])
    auto = tabular.auto_search(x[:9000], y[:9000])
    search, default_loss = auto["search"], auto["default_loss"]
    out["automl"] = {
        "best": auto["best"],
        "log_loss": float(log_loss(yt, search.predict_proba(xt))),  # type: ignore[attr-defined]
        "default_log_loss": default_loss(xt, yt),  # type: ignore[operator]
    }

    profile: dict[int, np.ndarray] = defaultdict(lambda: np.ones((6, 2)))
    for a in attempts:
        profile[a.student][a.skill] += (a.correct, 1)
    shares = np.array([p[:, 0] / p[:, 1] for p in list(profile.values())[:500]])
    out["map_trustworthiness"] = structure.maps(shares)

    points, odd = structure.sessions(2000, 40, 0)
    found = structure.unusual(points, 0.02)
    out["anomaly"] = {
        "precision": float((found & odd).sum() / found.sum()),
        "recall": float((found & odd).sum() / odd.sum()),
    }

    tries = np.arange(1, 41, dtype=np.float64)[:, None]
    curve = 0.85 - 0.5 * np.exp(-tries[:, 0] / 10) + rng.normal(0, 0.05, 40)
    gp = structure.GaussianProcess(tries[::2], curve[::2], length=8, noise=0.05)
    mean, sd = gp.predict(tries[1::2])
    ridge = KernelRidge(kernel="rbf", gamma=1 / 128, alpha=0.0025).fit(
        tries[::2], curve[::2] - curve[::2].mean()
    )
    out["gaussian_process"] = {
        "rmse": float(np.sqrt(((mean - curve[1::2]) ** 2).mean())),
        "inside_2sd_with_noise": float(
            (np.abs(mean - curve[1::2]) < 2 * np.sqrt(sd**2 + 0.05**2)).mean()
        ),
        "largest_gap_to_sklearn_kernel_ridge": float(
            np.abs(ridge.predict(tries[1::2]) + curve[::2].mean() - mean).max()
        ),
    }

    out["forecast_mae"] = forecast.backtest(forecast.daily_questions(210, 0))

    sequences: dict[tuple[int, int], list[int]] = defaultdict(list)
    for a in attempts:
        sequences[a.student, a.skill].append(a.correct)
    rows = list(sequences.values())
    cut = len(rows) // 2
    model = inference.fit_bkt(rows[:cut:4])
    rate = float(np.mean([v for s in rows[:cut] for v in s]))
    flat = -np.mean([np.log(rate if v else 1 - rate) for s in rows[cut:] for v in s])
    out["bayes_net_tracing"] = {
        "fitted": vars(model),
        "log_loss": inference.bkt_loss(model, rows[cut:]),
        "base_rate_log_loss": float(flat),
    }

    ability, treated, got, effect = inference.hint_trial(20_000, 0)
    new, _, _, true_effect = inference.hint_trial(5000, 1)
    uplift = inference.t_learner(ability, treated, got, new)
    out["uplift"] = {
        "correlation_with_true_effect": float(np.corrcoef(uplift, true_effect)[0, 1]),
        "mean_gain_hint_everyone": float(true_effect.mean()),
        "mean_gain_hint_by_model": float(np.where(uplift > 0, true_effect, 0).mean()),
        "mean_true_effect_in_training": float(effect.mean()),
    }

    online_model, scores = online.online(x, y, 500)
    out["online"] = {
        "first_10_batches": float(np.mean(scores[:10])),
        "last_10_batches": float(np.mean(scores[-10:])),
        "test_accuracy": float(online_model.score(xt, yt)),
    }
    pool = difficulty.simulated_questions(3000, 0)
    held = difficulty.simulated_questions(1000, 1)
    px = np.array([difficulty.features(q) for q, _ in pool], dtype=np.float64)
    hx = np.array([difficulty.features(q) for q, _ in held], dtype=np.float64)
    ps = StandardScaler().fit(px)
    labels, truth = np.array([v for _, v in pool]), np.array([v for _, v in held])
    out["active_learning_accuracy_at_60_labels"] = {
        pick: float(np.mean([
            online.active(ps.transform(px), labels, 60, pick, s).score(ps.transform(hx), truth)
            for s in range(10)
        ]))
        for pick in ("random", "uncertain")
    }  # fmt: skip

    signal = rng.normal(size=(400, 1))
    noisy = ((signal[:, 0] > 0) ^ (rng.random(400) < 0.1)).astype(int)
    stump = LogisticRegression().fit(signal[:200], noisy[:200])
    error = float(1 - stump.score(signal[:200], noisy[:200]))
    out["learning_theory"] = {
        "intervals_shatter_2_points": inference.shatters_intervals([1.0, 2.0]),
        "intervals_shatter_3_points": inference.shatters_intervals([1.0, 2.0, 3.0]),
        "train_error": error,
        "test_error": float(1 - stump.score(signal[200:], noisy[200:])),
        "vc_bound": inference.vc_bound(error, 200, 2),
    }
    record("s3", {"seed": 0, "data": "simulated"}, out)
    print(out)


if __name__ == "__main__":
    main()
