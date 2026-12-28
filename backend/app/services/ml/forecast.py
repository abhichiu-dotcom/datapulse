"""Time-series forecasting, chosen and calibrated by rolling-origin backtests."""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from ...errors import Unprocessable
from ..jsonsafe import clean
from ..profiling import types_of

SEASON = {"D": 7, "W": 52, "MS": 12}
YEAR = {"D": 365.25, "W": 52.18, "MS": 12}
LABEL = {
    "seasonal_naive": "Seasonal naive",
    "holt_winters": "Holt-Winters",
    "lag_regression": "Lag regression",
}


def build_series(
    df: pd.DataFrame, date: str, value: str, freq: str | None, agg: str
) -> tuple[pd.Series, str, int]:
    types = types_of(df)
    if types.get(date) != "datetime":
        raise Unprocessable("Forecasting needs a date column.")
    if types.get(value) != "numeric":
        raise Unprocessable("Forecasting needs a numeric column to predict.")
    d = df[[date, value]].dropna()
    if not freq:
        gap = d[date].drop_duplicates().sort_values().diff().median()
        freq = (
            "D"
            if pd.isna(gap) or gap <= pd.Timedelta(days=2)
            else "W"
            if gap <= pd.Timedelta(days=10)
            else "MS"
        )
    if freq not in SEASON:
        raise Unprocessable("Pick daily, weekly or monthly.")
    g = d.set_index(date)[value].astype(float).resample(freq)
    s = g.sum(min_count=1) if agg == "sum" else g.mean()
    if freq != "D" and len(s) > 3:
        s = s.iloc[1:-1]  # edge periods are usually partial
    gaps = int(s.isna().sum())
    if gaps > 0.3 * len(s):
        raise Unprocessable(
            "More than 30% of periods have no data, so a forecast wouldn't mean much. Try a coarser frequency."
        )
    return s.interpolate("time"), freq, gaps


def seasonal_naive(y: np.ndarray, h: int, m: int, year: float) -> np.ndarray:
    return np.tile(y[-m:], h // m + 1)[:h] if len(y) >= m else np.repeat(y[-1], h)


def holt_winters(y: np.ndarray, h: int, m: int, year: float) -> np.ndarray:
    seasonal = len(y) >= 2 * m + 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            y,
            trend="add",
            damped_trend=True,
            seasonal="add" if seasonal else None,
            seasonal_periods=m if seasonal else None,
            initialization_method="estimated",
        ).fit()
    return np.asarray(fit.forecast(h))


def lag_regression(y: np.ndarray, h: int, m: int, year: float) -> np.ndarray:
    """Ridge on recent lags, trend, position in the season and (with enough history) time of year."""
    lags = [1, 2, m] if len(y) > 3 * m else [1, 2]
    k = max(lags)
    use_year = m != 12 and m != 52 and len(y) > 1.5 * year

    def row(hist: np.ndarray, t: int) -> list[float]:
        r = [hist[t - i] for i in lags] + [float(np.mean(hist[max(0, t - m) : t])), t / len(y)]
        r += [
            np.sin(2 * np.pi * t / m),
            np.cos(2 * np.pi * t / m),
            np.sin(4 * np.pi * t / m),
            np.cos(4 * np.pi * t / m),
        ]
        if use_year:
            r += [np.sin(2 * np.pi * t / year), np.cos(2 * np.pi * t / year)]
        return r

    model = make_pipeline(StandardScaler(), Ridge(1.0)).fit([row(y, t) for t in range(k, len(y))], y[k:])
    hist = np.concatenate([y, np.zeros(h)])
    for t in range(len(y), len(y) + h):
        hist[t] = model.predict([row(hist[:t], t)])[0]
    return hist[len(y) :]


METHODS = {"seasonal_naive": seasonal_naive, "holt_winters": holt_winters, "lag_regression": lag_regression}


def _half_width(errors: np.ndarray, level: float) -> np.ndarray:
    """Interval half-width per step: pooled quantile of nearby steps, never shrinking with distance."""
    h = errors.shape[1]
    w = max(1, h // 4)
    q = [np.quantile(np.abs(errors[:, max(0, j - w) : j + w + 1]), level) for j in range(h)]
    return np.maximum.accumulate(q)


def run(df: pd.DataFrame, cfg: dict[str, Any], progress: Callable[[int, str], None]):
    s, freq, gaps = build_series(df, cfg["date"], cfg["value"], cfg.get("freq"), cfg.get("agg", "mean"))
    h, m, year = int(cfg.get("horizon", 30)), SEASON[freq], YEAR[freq]
    y = s.to_numpy()
    n = len(y)
    if h < 1 or n < max(20, 4 * h):
        raise Unprocessable(f"There are {n} periods. Forecasting {h} ahead needs at least {max(20, 4 * h)}.")
    first = max(n // 2, min(2 * m + 4, n - 3 * h), 12)
    step = max(1, min(h, (n - h - first) // 7 or 1))
    origins = [o for o in range(n - h, first - 1, -step)][:8][::-1]
    if len(origins) < 3:
        raise Unprocessable("There isn't enough history to test this forecast. Shorten the horizon.")
    level = 0.9
    runs = []
    for mi, (name, fn) in enumerate(METHODS.items()):
        errs, scale = [], []
        for oi, o in enumerate(origins):
            progress(
                int(95 * (mi * len(origins) + oi) / (3 * len(origins))),
                f"{LABEL[name]}: test {oi + 1} of {len(origins)}",
            )
            lag = m if o > m else 1
            errs.append(y[o : o + h] - fn(y[:o], h, m, year))
            scale.append(np.mean(np.abs(y[lag:o] - y[: o - lag])) or np.nan)
        E = np.array(errs)
        # Coverage is measured on origins left out of the width calculation.
        cover = np.mean([np.abs(E[i]) <= _half_width(np.delete(E, i, 0), level) for i in range(len(E))])
        actual = np.array([y[o : o + h] for o in origins])
        denom = np.abs(actual) + np.abs(actual - E)
        future = fn(y, h, m, year)
        w = _half_width(E, level)
        idx = pd.date_range(s.index[-1], periods=h + 1, freq=freq)[1:]
        floor = 0.0 if (y >= 0).all() else -np.inf
        last = origins[-1]
        artifacts = {
            "history": [{"t": t, "y": v} for t, v in s.iloc[-min(n, max(5 * h, 120)) :].items()],
            "forecast": [
                {"t": t, "y": max(floor, v), "lo": max(floor, v - b), "hi": max(floor, v + b)}
                for t, v, b in zip(idx, future, w, strict=True)
            ],
            "backtest": [
                {"t": t, "actual": a, "predicted": a - e}
                for t, a, e in zip(s.index[last : last + h], y[last : last + h], E[-1], strict=True)
            ],
            "error_by_step": [{"step": j + 1, "mae": v} for j, v in enumerate(np.abs(E).mean(0))],
        }
        runs.append(
            {
                "model": name,
                "params": {},
                "artifacts": clean(artifacts),
                "bundle": None,
                "metrics": clean(
                    {
                        "mase": np.nanmean(np.abs(E).mean(1) / np.array(scale)),
                        "mae": np.abs(E).mean(),
                        "rmse": np.sqrt((E**2).mean()),
                        "smape": np.mean(
                            np.where(denom > 0, 2 * np.abs(E) / np.where(denom > 0, denom, 1), 0)
                        )
                        * 100,
                        "coverage": cover,
                    }
                ),
            }
        )
    best = min(runs, key=lambda r: r["metrics"]["mase"])
    notes = [
        "MASE compares error with repeating last season one step at a time. Below 1 is better than that."
    ]
    if best["model"] == "seasonal_naive":
        notes.append("Repeating the last season won. A fancier model isn't earning its keep here.")
    if gaps:
        notes.append(f"{gaps} empty periods were filled by interpolation.")
    summary = {
        "kind": "forecast",
        "primary": "mase",
        "higher_is_better": False,
        "best": best["model"],
        "freq": freq,
        "horizon": h,
        "origins": len(origins),
        "level": level,
        "n_train": n,
        "warnings": notes,
    }
    return runs, clean(summary)
