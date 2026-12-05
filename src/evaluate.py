"""Chronological (walk-forward) evaluation and the instructor's baseline."""
from __future__ import annotations

import math

import numpy as np

BASE_WINDOW = 60
BASE_CLIP = (0.05, 0.95)


def baseline_probs(y, idx) -> np.ndarray:
    """Spec baseline: UP fraction over up to the last 60 labels known at row i (y[:i]), clipped."""
    y = np.asarray(y)
    out = []
    for i in idx:
        w = y[max(0, i - BASE_WINDOW):i]
        p = float(w.mean()) if len(w) else 0.5
        out.append(min(max(p, BASE_CLIP[0]), BASE_CLIP[1]))
    return np.asarray(out)


def walk_forward(X, y, make_model, min_train: int, step: int, start: int | None = None, end: int | None = None):
    """Expanding-window evaluation. Block [s, s+step) is predicted by a model fit on rows [0, s) only."""
    n = len(y)
    start = min_train if start is None else start
    end = n if end is None else end
    if start < min_train or end > n or start >= end:
        raise ValueError("invalid walk-forward range")
    p = np.full(n, np.nan)
    for s in range(start, end, step):
        e = min(s + step, end)
        m = make_model().fit(X[:s], y[:s])
        p[s:e] = m.predict_proba_up(X[s:e])
    idx = np.arange(start, end)
    return idx, p[start:end]


def metrics(y_true, p, p_base) -> dict:
    y_true, p, p_base = (np.asarray(a, dtype=float) for a in (y_true, p, p_base))
    brier = float(np.mean((p - y_true) ** 2))
    base_brier = float(np.mean((p_base - y_true) ** 2))
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    logloss = float(-np.mean(y_true * np.log(pc) + (1 - y_true) * np.log(1 - pc)))
    pred = (p > 0.5).astype(int)
    acc = float(np.mean(pred == y_true))
    pos, neg = y_true == 1, y_true == 0
    bal = float((np.mean(pred[pos] == 1) + np.mean(pred[neg] == 0)) / 2) if pos.any() and neg.any() else float("nan")
    skill = 0.0 if base_brier == 0 else 1.0 - brier / base_brier
    return {
        "n": len(y_true), "brier": brier, "baseline_brier": base_brier,
        "brier_skill": float(skill), "logloss": logloss, "accuracy": acc,
        "balanced_accuracy": bal, "up_rate": float(y_true.mean()),
        "const_half_brier": float(np.mean((0.5 - y_true) ** 2)),
    }


def select_params(X, y, grid, min_train: int, step: int, dev_end: int):
    """Pick (C, shrink) by walk-forward Brier on the development segment [min_train, dev_end) ONLY."""
    from src.model import DirectionModel

    results = []
    for C, shrink in grid:
        idx, p = walk_forward(X, y, lambda C=C, s=shrink: DirectionModel(C=C, shrink=s), min_train, step, end=dev_end)
        m = metrics(y[idx], p, baseline_probs(y, idx))
        results.append({"C": C, "shrink": shrink, **m})
    best = min(results, key=lambda r: (r["brier"], r["C"]))
    if not math.isfinite(best["brier"]):
        raise RuntimeError("no finite Brier in grid search")
    return best, results
