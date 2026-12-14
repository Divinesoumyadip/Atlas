"""Forecasting how many questions arrive each day, so capacity can be planned."""

import numpy as np
from numpy.typing import NDArray
from statsmodels.tsa.arima.model import ARIMA

Array = NDArray[np.float64]


def daily_questions(days: int, seed: int) -> Array:
    """Made-up traffic: growth, quiet weekends and day-to-day noise that carries over."""
    rng = np.random.default_rng(seed)
    noise = np.zeros(days)
    for i in range(1, days):
        noise[i] = 0.6 * noise[i - 1] + rng.normal(0, 8)
    week = np.tile([20, 25, 22, 18, 10, -45, -50], days // 7 + 1)[:days]
    return np.asarray(100 + 0.3 * np.arange(days) + week + noise)


def seasonal_naive(history: Array, ahead: int, season: int = 7) -> Array:
    return np.asarray([history[-season + i % season] for i in range(ahead)])


def arima(history: Array, ahead: int) -> Array:
    model = ARIMA(history, order=(1, 0, 0), seasonal_order=(0, 1, 1, 7), trend="t")
    return np.asarray(model.fit().forecast(ahead))


def backtest(series: Array, folds: int = 6, ahead: int = 7) -> dict[str, float]:
    """Mean absolute error over several forecast origins, never training on the future."""
    errors: dict[str, list[float]] = {"seasonal_naive": [], "arima": []}
    for k in range(folds, 0, -1):
        cut = len(series) - k * ahead
        for name, fn in (("seasonal_naive", seasonal_naive), ("arima", arima)):
            errors[name].append(
                float(np.abs(fn(series[:cut], ahead) - series[cut : cut + ahead]).mean())
            )
    return {name: float(np.mean(e)) for name, e in errors.items()}
