"""Feature and prediction drift detection for market bars and agent predictions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.features import FEATURES, MIN_ROWS, feature_frame


@dataclass
class DriftReport:
    detected: bool
    score: float
    drifted_features: list[str] = field(default_factory=list)
    reason: str = "no_drift"
    details: dict[str, Any] = field(default_factory=dict)

def compute_baseline_stats(bars: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Compute per-feature mean and std over historical bars."""
    if len(bars) < MIN_ROWS:
        return {}
    ff = feature_frame(bars)[FEATURES].dropna()
    if ff.empty:
        return {}
    stats: dict[str, dict[str, float]] = {}
    for col in FEATURES:
        s = ff[col].astype(float)
        mean_val = float(s.mean())
        std_val = float(s.std(ddof=0))
        stats[col] = {
            "mean": mean_val,
            "std": std_val if np.isfinite(std_val) and std_val > 1e-6 else 1e-3,
        }
    return stats

def detect_drift(
    recent_bars: list[dict[str, Any]],
    baseline_stats: dict[str, dict[str, float]] | None = None,
    recent_predictions: list[dict[str, Any]] | None = None,
    z_threshold: float = 2.5,
    feature_fraction_threshold: float = 0.25,
    abstention_rate_threshold: float = 0.80,
) -> DriftReport:
    """Detect feature distribution shift and/or excessive abstention drift."""
    drifted_features: list[str] = []
    z_scores: dict[str, float] = {}

    if baseline_stats and len(recent_bars) >= MIN_ROWS:
        ff = feature_frame(recent_bars)[FEATURES].dropna()
        window_df = ff.tail(min(len(ff), 20))
        if not window_df.empty:
            for col in FEATURES:
                ref = baseline_stats.get(col)
                if not ref:
                    continue
                cur_mean = float(window_df[col].astype(float).mean())
                z = abs(cur_mean - ref["mean"]) / max(ref["std"], 1e-6)
                z_scores[col] = round(float(z), 4)
                if np.isfinite(z) and z >= z_threshold:
                    drifted_features.append(col)

    frac = len(drifted_features) / max(len(FEATURES), 1)
    max_z = max(z_scores.values(), default=0.0)
    feature_drift = len(drifted_features) > 0 and frac >= feature_fraction_threshold

    preds = recent_predictions or []
    abstain_rate = 0.0
    if len(preds) >= 5:
        abstained = sum(1 for p in preds[-20:] if str(p.get("status") or "").upper() == "ABSTAINED")
        abstain_rate = abstained / len(preds[-20:])
    prediction_drift = len(preds) >= 5 and abstain_rate >= abstention_rate_threshold

    detected = bool(feature_drift or prediction_drift)
    score = round(max(float(max_z), round(abstain_rate * 5.0, 4)), 4)

    reasons: list[str] = []
    if feature_drift:
        reasons.append(f"feature_shift:{','.join(drifted_features)}")
    if prediction_drift:
        reasons.append(f"high_abstention_rate:{abstain_rate:.2f}")

    return DriftReport(
        detected=detected,
        score=score,
        drifted_features=drifted_features,
        reason=";".join(reasons) if reasons else "within_bounds",
        details={
            "drifted_fraction": round(frac, 4),
            "max_z_score": round(float(max_z), 4),
            "z_scores": z_scores,
            "abstention_rate": round(abstain_rate, 4),
        },
    )
