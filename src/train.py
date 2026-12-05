"""Offline training: validate -> features -> walk-forward selection -> holdout report -> save -> MLflow.

Usage: python -m src.train --data data/nvda.csv [--no-mlflow]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pathlib
import re
import subprocess

import joblib

from src.evaluate import baseline_probs, metrics, select_params, walk_forward
from src.features import FEATURES, build_labeled
from src.model import DirectionModel
from src.provenance import data_sha256, file_sha256
from src.validation import load_csv_rows, normalize_bars, validate_bars

# FROZEN search space and protocol (justified in DECISIONS.md)
GRID = [(C, s) for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0) for s in (0.25, 0.5, 1.0)]
MIN_TRAIN = 250
STEP = 21
DEV_FRAC = 0.7


def _git(*args) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def dvc_md5(data_path: str) -> str | None:
    p = pathlib.Path(data_path + ".dvc")
    if not p.exists():
        return None
    m = re.search(r"md5:\s*([0-9a-f]{32})", p.read_text())
    return m.group(1) if m else None


def run_training(data_path, out_dir, version=None, use_mlflow=True, run_name=None):
    rows = load_csv_rows(data_path)
    res = validate_bars(rows)
    if not res.valid:
        raise SystemExit(f"refusing to train on invalid data: {res.errors[:3]}")
    bars = normalize_bars(rows)
    X, y, _dates = build_labeled(bars)
    n = len(y)
    dev_end = int(n * DEV_FRAC)
    if dev_end <= MIN_TRAIN + STEP:
        raise SystemExit(f"not enough labeled rows ({n}) for the walk-forward protocol")

    best, grid_results = select_params(X, y, GRID, MIN_TRAIN, STEP, dev_end)

    make = lambda: DirectionModel(C=best["C"], shrink=best["shrink"])
    idx, p = walk_forward(X, y, make, MIN_TRAIN, STEP, start=dev_end, end=n)
    holdout = metrics(y[idx], p, baseline_probs(y, idx))
    # Reference: expanding-window base rate only (no features). Tells us how much of the skill
    # over the 60-day baseline comes from the features rather than from a less noisy base rate.
    _, p_ref = walk_forward(X, y, lambda: DirectionModel(C=1.0, shrink=0.0), MIN_TRAIN, STEP, start=dev_end, end=n)
    ref_brier = float(((p_ref - y[idx]) ** 2).mean())
    holdout["base_rate_only_brier"] = ref_brier
    holdout["skill_vs_base_rate_only"] = 1.0 - holdout["brier"] / ref_brier

    final = make().fit(X, y)
    trained_through = bars[-1]["date"]  # last label uses the final close
    md5 = dvc_md5(data_path)
    dsha = data_sha256(bars)
    version = version or f"nvda-lr-{(md5 or dsha)[:8]}"

    out = pathlib.Path(out_dir) / version
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.joblib"
    joblib.dump(final, model_path)
    msha = file_sha256(model_path)

    manifest = {
        "model_version": version, "model_path": str(model_path), "model_sha256": msha,
        "trained_through": trained_through, "n_train_rows": n, "features": FEATURES,
        "params": {"C": best["C"], "shrink": best["shrink"]},
        "dev_metrics": {k: best[k] for k in ("n", "brier", "baseline_brier", "brier_skill", "accuracy", "logloss")},
        "holdout_metrics": holdout,
        "data_path": str(data_path), "dvc_md5": md5, "data_sha256": dsha,
        "git_commit": _git("rev-parse", "HEAD"), "mlflow_run_id": None,
    }

    ctx = contextlib.nullcontext()
    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        name = "nvda-direction"
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name, artifact_location=pathlib.Path("mlartifacts").absolute().as_uri())
        mlflow.set_experiment(name)
        ctx = mlflow.start_run(run_name=run_name or version)

    with ctx as run:
        if run is not None:
            manifest["mlflow_run_id"] = run.info.run_id
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        (out / "grid_results.json").write_text(json.dumps(grid_results, indent=2))
        if run is not None:
            import mlflow

            mlflow.log_params({"C": best["C"], "shrink": best["shrink"], "n_rows": n, "min_train": MIN_TRAIN,
                               "step": STEP, "dev_frac": DEV_FRAC, "trained_through": trained_through,
                               "dvc_md5": md5 or "none", "data_sha256": dsha, "features": ",".join(FEATURES)})
            mlflow.log_metrics({f"dev_{k}": v for k, v in manifest["dev_metrics"].items() if k != "n"})
            mlflow.log_metrics({f"holdout_{k}": v for k, v in holdout.items() if isinstance(v, (int, float)) and math.isfinite(float(v))})
            mlflow.set_tags({"model_version": version, "model_sha256": msha,
                             "git_commit": manifest["git_commit"] or "none"})
            for f in (model_path, out / "manifest.json", out / "grid_results.json"):
                mlflow.log_artifact(str(f))
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.getenv("DATASET_PATH", "data/nvda.csv"))
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--version")
    ap.add_argument("--run-name")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    m = run_training(a.data, a.out_dir, a.version, not a.no_mlflow, a.run_name)
    print(json.dumps({k: m[k] for k in ("model_version", "model_sha256", "trained_through", "params",
                                         "dev_metrics", "holdout_metrics", "mlflow_run_id")}, indent=2))


if __name__ == "__main__":
    main()
