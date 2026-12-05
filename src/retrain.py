"""Candidate model training, MLflow logging, quality gate, and atomic promotion."""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import tempfile
import time
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np

from src.evaluate import baseline_probs, metrics, walk_forward
from src.features import build_labeled
from src.model import DirectionModel
from src.provenance import data_sha256, file_sha256
from src.train import DEV_FRAC, GRID, MIN_TRAIN, STEP
from src.validation import load_csv_rows, normalize_bars, validate_bars


@dataclass
class RetrainOutcome:
    status: str  # "PROMOTED" | "REJECTED" | "SKIPPED"
    reason: str
    candidate_version: str | None = None
    active_version: str | None = None
    candidate_metrics: dict[str, Any] | None = None
    champion_metrics: dict[str, Any] | None = None

def _log_mlflow_candidate(
    version: str,
    params: dict[str, Any],
    cand_metrics: dict[str, Any],
    promoted: bool,
    model_path: pathlib.Path,
) -> None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return
    with contextlib.suppress(Exception):
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("nvda-market-agent")
        with mlflow.start_run(run_name=f"retrain-{version}"):
            mlflow.log_params(
                {
                    "model_version": version,
                    "C": float(params.get("C", 0.003)),
                    "shrink": float(params.get("shrink", 0.25)),
                    "promoted": promoted,
                }
            )
            for k, v in cand_metrics.items():
                if isinstance(v, (int, float)) and np.isfinite(v):
                    mlflow.log_metric(f"val_{k}", float(v))
            if model_path.exists():
                mlflow.log_artifact(str(model_path), artifact_path="model")

def evaluate_bars_for_gate(bars: list[dict[str, Any]], C: float = 0.003, shrink: float = 0.25) -> dict[str, float]:
    """Fit and evaluate a model chronologically on bars."""
    X, y, _dates = build_labeled(bars)
    n = len(y)
    if n < 30:
        raise ValueError(f"insufficient labeled rows for evaluation: {n}")
    split = max(15, int(n * DEV_FRAC))
    split = min(n - 5, split)
    if split < 15 or n - split < 5:
        raise ValueError("insufficient train/validation rows after split")

    wf_min_train = min(MIN_TRAIN, max(10, split // 2))
    wf_step = max(1, min(STEP, max(1, (n - split) // 2)))
    if split >= wf_min_train + wf_step:
        idx, p = walk_forward(
            X,
            y,
            lambda: DirectionModel(C=C, shrink=shrink),
            wf_min_train,
            wf_step,
            start=split,
            end=n,
        )
        m = metrics(y[idx], p, baseline_probs(y, idx))
    else:
        model = DirectionModel(C=C, shrink=shrink).fit(X[:split], y[:split])
        p = model.predict_proba_up(X[split:])
        idx = np.arange(split, n)
        m = metrics(y[idx], p, baseline_probs(y, idx))
    return {k: float(v) for k, v in m.items() if isinstance(v, (int, float))}

def run_retrain_with_gate(
    *,
    bars: list[dict[str, Any]] | None = None,
    data_path: str = "data/nvda.csv",
    manifest_path: str = "models/nvda-v2/manifest.json",
    models_root: str = "models",
    max_brier: float = 0.26,
    max_brier_regression: float = 0.005,
    min_accuracy: float = 0.48,
    candidate_params: dict[str, Any] | None = None,
) -> RetrainOutcome:
    """Train candidate model, enforce quality gate against champion, and promote atomically if valid."""
    manifest_file = pathlib.Path(manifest_path)
    champion_manifest: dict[str, Any] = {}
    if manifest_file.exists():
        champion_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    active_version = str(champion_manifest.get("model_version") or "nvda-v2")
    champ_metrics = (
        champion_manifest.get("holdout_metrics")
        or champion_manifest.get("dev_metrics")
        or {}
    )

    if bars is None:
        raw_rows = load_csv_rows(data_path)
        val = validate_bars(raw_rows)
        if not val.valid:
            return RetrainOutcome(
                status="REJECTED",
                reason=f"invalid_training_data:{','.join(val.errors[:2])}",
                active_version=active_version,
                champion_metrics=champ_metrics,
            )
        bars = normalize_bars(raw_rows)
    else:
        val = validate_bars(bars)
        if not val.valid:
            return RetrainOutcome(
                status="REJECTED",
                reason=f"invalid_training_bars:{','.join(val.errors[:2])}",
                active_version=active_version,
                champion_metrics=champ_metrics,
            )
        bars = normalize_bars(bars)

    params = dict(candidate_params or {})
    C_val = float(params.get("C", GRID[0][0]))
    shrink_val = float(params.get("shrink", GRID[0][1]))

    try:
        cand_metrics = evaluate_bars_for_gate(bars, C=C_val, shrink=shrink_val)
    except ValueError as exc:
        return RetrainOutcome(
            status="REJECTED",
            reason=f"insufficient_data:{exc}",
            active_version=active_version,
            champion_metrics=champ_metrics,
        )

    cand_brier = float(cand_metrics.get("brier", 1.0))
    cand_acc = float(cand_metrics.get("accuracy", 0.0))
    champ_brier = champ_metrics.get("brier")

    if not np.isfinite(cand_brier) or cand_brier > max_brier:
        return RetrainOutcome(
            status="REJECTED",
            reason=f"brier_above_cap:{cand_brier:.5f}>{max_brier:.5f}",
            active_version=active_version,
            candidate_metrics=cand_metrics,
            champion_metrics=champ_metrics,
        )

    if cand_acc < min_accuracy:
        return RetrainOutcome(
            status="REJECTED",
            reason=f"accuracy_below_min:{cand_acc:.4f}<{min_accuracy:.4f}",
            active_version=active_version,
            candidate_metrics=cand_metrics,
            champion_metrics=champ_metrics,
        )

    if (
        isinstance(champ_brier, (int, float))
        and np.isfinite(champ_brier)
        and cand_brier > float(champ_brier) + max_brier_regression
    ):
        return RetrainOutcome(
            status="REJECTED",
            reason=f"brier_regressed:{cand_brier:.5f}>{float(champ_brier) + max_brier_regression:.5f}",
            active_version=active_version,
            candidate_metrics=cand_metrics,
            champion_metrics=champ_metrics,
        )

    X, y, _dates = build_labeled(bars)
    cand_model = DirectionModel(C=C_val, shrink=shrink_val).fit(X, y)
    stamp = int(time.time())
    cand_version = f"nvda-cand-{stamp}"
    cand_dir = pathlib.Path(models_root) / cand_version
    cand_dir.mkdir(parents=True, exist_ok=True)
    cand_model_path = cand_dir / "model.joblib"
    joblib.dump(cand_model, cand_model_path)
    cand_sha = file_sha256(cand_model_path)
    d_sha = data_sha256(bars)

    new_manifest = {
        **champion_manifest,
        "model_version": cand_version,
        "model_path": str(cand_model_path),
        "model_sha256": cand_sha,
        "data_sha256": d_sha,
        "trained_through": bars[-1]["date"],
        "n_train_rows": len(y),
        "params": {"C": C_val, "shrink": shrink_val},
        "holdout_metrics": {**champ_metrics, **cand_metrics},
        "promoted_from": active_version,
    }
    cand_manifest_path = cand_dir / "manifest.json"
    cand_manifest_path.write_text(json.dumps(new_manifest, indent=2, sort_keys=True), encoding="utf-8")

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=manifest_file.parent, delete=False) as tmp:
        json.dump(new_manifest, tmp, indent=2, sort_keys=True)
        tmp_path = pathlib.Path(tmp.name)
    os.replace(tmp_path, manifest_file)

    _log_mlflow_candidate(cand_version, {"C": C_val, "shrink": shrink_val}, cand_metrics, True, cand_model_path)

    return RetrainOutcome(
        status="PROMOTED",
        reason="passed_quality_gate",
        candidate_version=cand_version,
        active_version=cand_version,
        candidate_metrics=cand_metrics,
        champion_metrics=champ_metrics,
    )
