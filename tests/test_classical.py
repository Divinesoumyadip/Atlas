import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from atlas.classical import forecast, inference, online, structure, tabular


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 4))
    return x, (x[:, 0] - x[:, 1] + rng.normal(0, 0.5, 1500) > 0).astype(np.int64)


def test_three_boosting_libraries(data: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = data
    models = tabular.boosting_models()
    for model in models.values():
        assert (model.fit(x[:1000], y[:1000]).predict(x[1000:]) == y[1000:]).mean() > 0.8
    assert tabular.tree_explanation_error(models["xgboost"], x[:20]) < 1e-4


def test_selection_explanations_and_search(data: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = data
    assert all(set(v) == {0, 1} for v in tabular.select_features(x, y, 2).values())
    model = LogisticRegression().fit(x, y)
    both = tabular.explain(model, x[:100], x[0])
    for values in both.values():  # the two informative features stand out in both
        assert set(np.argsort(-np.abs(values))[:2]) == {0, 1}
    found = tabular.auto_search(x, y)
    assert found["default_loss"](x, y) < 0.5  # type: ignore[operator]


def test_rare_events(data: tuple[np.ndarray, np.ndarray]) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(8000, 2))
    y = (x[:, 0] + rng.normal(0, 1, 8000) > 2.8).astype(np.int64)
    out = tabular.rare_event(x[:4000], y[:4000], x[4000:], y[4000:])
    assert out["class_weights"]["recall"] > out["plain_at_0.5"]["recall"]
    assert out["chosen_threshold"]["recall"] > out["plain_at_0.5"]["recall"]


def test_maps_anomalies_and_gaussian_process() -> None:
    rng = np.random.default_rng(0)
    assert min(structure.maps(rng.normal(size=(100, 3))).values()) > 0.6
    points, odd = structure.sessions(500, 10, 0)
    assert (structure.unusual(points, 0.02) & odd).sum() >= 8
    x = np.linspace(0, 5, 20)[:, None]
    gp = structure.GaussianProcess(x, np.sin(x[:, 0]), 1.0, 0.01)
    mean, sd = gp.predict(np.array([[2.5], [50.0]]))
    assert mean[0] == pytest.approx(np.sin(2.5), abs=0.02) and sd[1] == pytest.approx(1, abs=1e-6)
    with pytest.raises(ValueError):
        structure.rbf(x, x, 0)


def test_arima_beats_nothing_worse_than_naive() -> None:
    series = forecast.daily_questions(140, 0)
    assert list(forecast.seasonal_naive(series[:14], 8))[:2] == list(series[7:9])
    errors = forecast.backtest(series, folds=2)
    assert errors["arima"] < errors["seasonal_naive"] * 1.5


def test_tracing_uplift_and_bounds() -> None:
    model = inference.Bkt(0.2, 0.2, 0.2, 0.1)
    up = model.predict([1, 1, 1])
    assert up == sorted(up)
    fitted = inference.fit_bkt([[0, 0, 1, 1, 1]] * 10)
    assert inference.bkt_loss(fitted, [[0, 0, 1, 1, 1]]) < 0.7
    x, treated, y, _ = inference.hint_trial(8000, 0)
    low, high = inference.t_learner(x, treated, y, np.array([[-2.0], [2.0]]))
    assert low > high
    assert inference.shatters_intervals([1, 2]) and not inference.shatters_intervals([1, 2, 3])
    assert inference.vc_bound(0.1, 10_000, 2) < inference.vc_bound(0.1, 100, 2) <= 1
    with pytest.raises(ValueError):
        inference.vc_bound(0.1, 0, 2)


def test_online_and_active(data: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = data
    model, scores = online.online(x, y, 100)
    assert model.score(x, y) > 0.8 and len(scores) == 14
    for pick in ("random", "uncertain"):
        assert online.active(x, y, 60, pick).score(x, y) > 0.8
    with pytest.raises(ValueError):
        online.active(x, y, 30, "best")
