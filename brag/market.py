"""Causal features, market-specific trading calendars and inclusive date splits."""

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INDICATORS = (
    "macd",
    "boll_ub",
    "boll_lb",
    "rsi_30",
    "cci_30",
    "dx_30",
    "close_30_sma",
    "close_60_sma",
)


@dataclass(frozen=True)
class Market:
    """Date-major arrays with one fixed ticker order across all feature blocks."""

    tickers: tuple
    dates: np.ndarray
    prices: np.ndarray
    tradable: np.ndarray
    features: np.ndarray
    lower_returns: np.ndarray
    signals: np.ndarray

    def take(self, rows):
        return Market(self.tickers, *(getattr(self, f.name)[rows] for f in fields(self)[1:]))

    def period(self, start, end):
        part = self.take((self.dates >= start) & (self.dates <= end))
        if len(part.dates) < 2:
            raise ValueError(f"Insufficient observations in {start} to {end}")
        return part


def _features(close, high, low):
    # Recompute indicators using only the same security's available price history.
    def ema(x, span):
        return x.ewm(span=span, adjust=False).mean()

    def sma(n):
        return close.rolling(n, min_periods=1).mean()

    ma20 = sma(20)
    sd = close.rolling(20, min_periods=1).std(ddof=0)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 30, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 30, adjust=False).mean()
    rsi = (100 * gain / (gain + loss)).fillna(50)
    tp = (close + high + low) / 3
    window = tp.rolling(30, min_periods=1)
    mad = window.apply(lambda a: np.mean(np.abs(a - a.mean())), raw=True)
    cci = ((tp - window.mean()) / (0.015 * mad.where(mad > 1e-12))).fillna(0)
    up, down = high.diff(), -low.diff()
    plus = up.where((up > down) & (up > 0), 0).ewm(alpha=1 / 30, adjust=False).mean()
    minus = down.where((down > up) & (down > 0), 0).ewm(alpha=1 / 30, adjust=False).mean()
    dx = (100 * (plus - minus).abs() / (plus + minus)).fillna(0)
    blocks = [
        ema(close, 12) - ema(close, 26),
        ma20 + 2 * sd,
        ma20 - 2 * sd,
        rsi,
        cci,
        dx,
        sma(30),
        sma(60),
    ]
    return np.concatenate(blocks, axis=1)


def _signals(px):
    # Appendix B. Momentum ends at t-1. Signals are long/short intentions,
    # with sells limited to existing inventory by the execution model.
    momentum = px.shift(1) / px.shift(61) - 1
    ranks = momentum.rank(axis=1, method="average")
    k = max(1, int(0.30 * px.shape[1]))
    cross = (ranks > px.shape[1] - k).astype(int) - (ranks <= k).astype(int)
    trend = np.sign(momentum.fillna(0))
    diff = px.rolling(20).mean() - px.rolling(60).mean()
    ma = np.where(diff.isna(), 0, np.where(diff > 0, 1, -1))
    mean, std = px.rolling(20).mean(), px.rolling(20).std(ddof=0)
    bands = (px < mean - 2 * std).astype(int) - (px > mean + 2 * std).astype(int)
    return np.stack([bands, cross, ma, trend], axis=1).astype(np.int8)


def prepare(frame, window=20, kappa=1.0):
    """Build causal marks, quote masks, eight features per asset and four expert signals."""
    if window < 1 or kappa <= 0:
        raise ValueError("Invalid risk settings")
    if frame.duplicated(["date", "tic"]).any():
        raise ValueError("Duplicate date and security")
    cols = sorted(frame.tic.unique())

    def wide(name):
        return frame.pivot(index="date", columns="tic", values=name).sort_index()[cols]

    raw = wide("close")
    live = (raw > 0) & np.isfinite(raw)
    close = raw.where(live).ffill()
    if close.isna().any().any():
        raise ValueError("A starting price is missing. Cannot value it from future data.")
    hi, lo = wide("high"), wide("low")
    hi = hi.where(live & (hi > 0) & np.isfinite(hi), close)
    lo = lo.where(live & (lo > 0) & np.isfinite(lo), close)
    # Return indexed by its ending date. The final observation in the
    # information set for predicting at t is the return ending on t-1.
    history = close.pct_change(fill_method=None).shift(1).rolling(window, min_periods=1)
    lb = (history.mean() - kappa * history.std(ddof=0)).fillna(0)
    features = _features(close, hi, lo)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite technical features")
    return Market(
        tuple(cols),
        raw.index.to_numpy(dtype=str),
        close.to_numpy(),
        live.to_numpy(),
        features,
        lb.to_numpy(),
        _signals(close),
    )


def load_data(path, tickers=None, *, include_test=False, window=20, kappa=1.0):
    """Infer training symbols before the holdout. At evaluation, enforce checkpoint order."""
    df = pd.read_csv(
        path,
        usecols=["date", "tic", "close", "high", "low"],
        dtype={"tic": str},
        keep_default_na=False,
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise").dt.strftime(
        "%Y-%m-%d"
    )
    end = "2025-09-29" if include_test else "2023-12-31"
    df = df.loc[df.date.between("2010-01-01", end)]
    if df.empty or df.tic.str.strip().eq("").any():
        raise ValueError("Expected dated prices with a ticker for each row")
    for field in ("close", "high", "low"):
        df[field] = pd.to_numeric(df[field], errors="coerce")
    symbols = sorted(df.tic.unique())
    if tickers is not None and symbols != list(tickers):
        raise ValueError(
            "CSV tickers must match the checkpoint. Train a new policy for this basket."
        )
    if include_test:
        test = df.loc[df.date >= "2024-01-01"]
        if test.date.nunique() < 2:
            raise ValueError("Provide at least two trading dates in the test period")
        valid = test.loc[np.isfinite(test.close) & (test.close > 0), "tic"]
        if set(valid) != set(symbols):
            raise ValueError("At least one test ticker has no valid prices")
    return prepare(df, window, kappa)


def split(market):
    # Chronological model selection. Test is never passed to a training function.
    years = {
        "gail": (2010, 2019),
        "expert_validation": (2020, 2020),
        "fine": (2021, 2022),
        "validation": (2023, 2023),
    }
    parts = {name: market.period(f"{a}-01-01", f"{b}-12-31") for name, (a, b) in years.items()}
    if sum(len(x.dates) for x in parts.values()) != len(
        set(np.concatenate([x.dates for x in parts.values()]))
    ):
        raise ValueError("Overlapping selection periods")
    return parts
