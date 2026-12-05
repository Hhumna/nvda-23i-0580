"""Leakage-safe features and labels.

Every feature in row t is computed from bars[0..t] only (rolling windows look
backwards). Only scale-free quantities (returns, ratios) are used, so the model
does not depend on the absolute price level or share-count basis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "r1", "r2", "r3", "r5", "r10", "r20",   # log returns over past k sessions
    "vol5", "vol20",                        # realised volatility of daily log returns
    "rng", "gap", "clpos",                  # intraday range, overnight gap, close position in range
    "dvol20",                               # log volume relative to its 20-session mean
    "ma10", "ma20",                         # distance of close from moving averages
]
MIN_ROWS = 21  # rows needed before the first row with every feature defined


class InsufficientHistory(ValueError):
    pass


def feature_frame(bars) -> pd.DataFrame:
    """Features for every row of a validated, date-sorted snapshot (NaN while warming up)."""
    df = pd.DataFrame(bars)
    o, h, lo, c, v = (df[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    lc = np.log(c)
    f = pd.DataFrame(index=range(len(df)))
    for k in (1, 2, 3, 5, 10, 20):
        f[f"r{k}"] = lc.diff(k)
    r1 = lc.diff(1)
    f["vol5"] = r1.rolling(5).std()
    f["vol20"] = r1.rolling(20).std()
    f["rng"] = (h - lo) / c
    f["gap"] = np.log(o / c.shift(1))
    span = h - lo
    f["clpos"] = ((c - lo) / span).where(span > 0, 0.5)
    f["dvol20"] = np.log1p(v) - np.log1p(v.rolling(20).mean())
    f["ma10"] = c / c.rolling(10).mean() - 1.0
    f["ma20"] = c / c.rolling(20).mean() - 1.0
    f = f[FEATURES]
    f.index = df["date"].to_numpy()
    return f


def make_labels(closes) -> np.ndarray:
    """y_t = 1 if close_{t+1} > close_t else 0 (ties are DOWN). Length n-1: the last row has no label."""
    c = np.asarray(closes, dtype=float)
    return (c[1:] > c[:-1]).astype(int)


def build_labeled(bars):
    """Return X, y, dates for every row that has all features AND a known next-session label."""
    ff = feature_frame(bars)
    y_all = make_labels([b["close"] for b in bars])
    X = ff.iloc[:-1]
    keep = X.notna().all(axis=1).to_numpy()
    return X.to_numpy(dtype=float)[keep], y_all[keep], list(X.index[keep])


def latest_features(bars):
    """Feature vector (1 x n_features) for the final row, plus its date (the as_of session)."""
    ff = feature_frame(bars)
    row = ff.iloc[-1]
    if row.isna().any():
        raise InsufficientHistory(f"need at least {MIN_ROWS} valid bars, got {len(bars)}")
    return row.to_numpy(dtype=float).reshape(1, -1), ff.index[-1]
