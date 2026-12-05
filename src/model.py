"""Regularised logistic direction model with probability shrinkage toward the base rate."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

P_MIN, P_MAX = 0.05, 0.95  # never emit extreme probabilities (Brier safety)


class DirectionModel:
    def __init__(self, C: float = 0.05, shrink: float = 1.0):
        self.C = C
        self.shrink = shrink
        self.pipe = None
        self.base_rate = 0.5

    def fit(self, X, y):
        y = np.asarray(y)
        self.base_rate = float(y.mean()) if len(y) else 0.5
        if len(set(y.tolist())) < 2:
            self.pipe = None  # single class: constant predictor
            return self
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=1000))
        self.pipe.fit(X, y)
        return self

    def predict_proba_up(self, X) -> np.ndarray:
        n = len(X)
        if self.pipe is None:
            raw = np.full(n, self.base_rate)
        else:
            raw = self.pipe.predict_proba(X)[:, 1]
        p = self.base_rate + self.shrink * (raw - self.base_rate)
        return np.clip(p, P_MIN, P_MAX)
