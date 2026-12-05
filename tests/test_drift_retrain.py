from __future__ import annotations

import json
import pathlib

import numpy as np

import src.agent as agent_module
from src.agent import AgentConfig, MarketAgent
from src.drift import DriftReport, compute_baseline_stats, detect_drift
from src.retrain import RetrainOutcome, run_retrain_with_gate
from src.validation import load_csv_rows, normalize_bars


def _shifted_bars(base_bars: list[dict], multiplier_drift: float = 1.08) -> list[dict]:
    shifted = []
    for idx, b in enumerate(base_bars):
        scale = multiplier_drift if idx >= len(base_bars) - 25 else 1.0
        shifted.append(
            {
                **b,
                "close": round(float(b["close"]) * (scale ** ((idx % 5) - 2)), 4),
                "high": round(float(b["high"]) * (scale ** 2), 4),
                "low": round(float(b["low"]) / scale, 4),
                "volume": int(max(1000, float(b["volume"]) * (10.0 if idx >= len(base_bars) - 25 else 1.0))),
            }
        )
    return shifted

def test_drift_detection_triggers_on_feature_shift():
    bars = normalize_bars(load_csv_rows("data/nvda.csv"))
    baseline = compute_baseline_stats(bars[:-25])
    assert baseline

    normal_report = detect_drift(bars[-30:], baseline_stats=baseline)
    assert normal_report.detected is False

    drifted_bars = _shifted_bars(bars)
    drifted_report = detect_drift(drifted_bars, baseline_stats=baseline, z_threshold=1.5, feature_fraction_threshold=0.1)
    assert drifted_report.detected is True
    assert len(drifted_report.drifted_features) > 0

def test_retrain_promotes_good_candidate_and_rejects_regressed_candidate(tmp_path: pathlib.Path):
    bars = normalize_bars(load_csv_rows("data/nvda.csv"))
    models_dir = tmp_path / "models"
    champ_dir = models_dir / "nvda-v2"
    champ_dir.mkdir(parents=True, exist_ok=True)
    src_manifest = json.loads(pathlib.Path("models/nvda-v2/manifest.json").read_text(encoding="utf-8"))
    manifest_file = champ_dir / "manifest.json"
    manifest_file.write_text(json.dumps(src_manifest), encoding="utf-8")

    promoted = run_retrain_with_gate(
        bars=bars,
        manifest_path=str(manifest_file),
        models_root=str(models_dir),
        max_brier=0.30,
        max_brier_regression=0.05,
        min_accuracy=0.40,
    )
    assert promoted.status == "PROMOTED"
    assert promoted.candidate_version is not None
    assert promoted.active_version == promoted.candidate_version
    updated_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert updated_manifest["model_version"] == promoted.candidate_version

    # Force rejection via impossible accuracy requirement while keeping active model intact
    rejected = run_retrain_with_gate(
        bars=bars,
        manifest_path=str(manifest_file),
        models_root=str(models_dir),
        max_brier=0.30,
        max_brier_regression=0.05,
        min_accuracy=0.99,
    )
    assert rejected.status == "REJECTED"
    assert "accuracy_below_min" in rejected.reason
    still_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert still_manifest["model_version"] == promoted.candidate_version

def test_abstention_drift_detection():
    bars = normalize_bars(load_csv_rows("data/nvda.csv"))
    preds = [{"status": "ABSTAINED", "reason_code": "LOW_CONFIDENCE"} for _ in range(10)]
    report = detect_drift(bars[-30:], baseline_stats={}, recent_predictions=preds, abstention_rate_threshold=0.75)
    assert report.detected is True
    assert np.isclose(report.details["abstention_rate"], 1.0)


def _make_agent(tmp_path: pathlib.Path, *, auto_retrain: bool = True) -> MarketAgent:
    return MarketAgent(
        AgentConfig(
            roll_no="23I-0580",
            dataset_path="data/nvda.csv",
            evidence_path=str(tmp_path / "evidence"),
            model_manifest_path="models/nvda-v2/manifest.json",
            auto_retrain=auto_retrain,
            drift_persistence_windows=2,
            retrain_cooldown_seconds=3600,
        )
    )


def test_agent_starts_retrain_after_persistent_drift_and_respects_cooldown(
    monkeypatch, tmp_path: pathlib.Path
):
    bars = normalize_bars(load_csv_rows("data/nvda.csv"))
    agent = _make_agent(tmp_path)
    calls = []

    monkeypatch.setattr(
        agent_module,
        "detect_drift",
        lambda **_: DriftReport(detected=True, score=3.0, reason="test_shift"),
    )

    def rejected_retrain(**kwargs):
        calls.append(kwargs)
        return RetrainOutcome(status="REJECTED", reason="quality_gate")

    monkeypatch.setattr(agent_module, "run_retrain_with_gate", rejected_retrain)

    agent._check_drift(session_id="test", event_id="event-1", bars=bars)
    assert agent.drift_streak == 1
    assert agent._retrain_thread is None

    agent._check_drift(session_id="test", event_id="event-2", bars=bars)
    assert agent._retrain_thread is not None
    agent._retrain_thread.join(timeout=5)
    assert not agent._retrain_thread.is_alive()
    agent._consume_retrain_result("test")
    assert len(calls) == 1
    assert agent.state["retrain_status"] == "REJECTED"

    agent._check_drift(session_id="test", event_id="event-3", bars=bars)
    assert len(calls) == 1
    assert agent.model_version == "nvda-v2"


def test_failed_promoted_model_reload_restores_manifest_and_keeps_champion(tmp_path: pathlib.Path):
    manifest_path = tmp_path / "models" / "nvda-v2" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    original_manifest = json.loads(
        pathlib.Path("models/nvda-v2/manifest.json").read_text(encoding="utf-8")
    )
    manifest_path.write_text(json.dumps(original_manifest), encoding="utf-8")
    agent = MarketAgent(
        AgentConfig(
            roll_no="23I-0580",
            evidence_path=str(tmp_path / "evidence"),
            model_manifest_path=str(manifest_path),
        )
    )
    champion_model = agent.model
    champion_version = agent.model_version
    manifest_snapshot = manifest_path.read_bytes()

    promoted_manifest = {**original_manifest, "model_path": str(tmp_path / "missing.joblib")}
    manifest_path.write_text(json.dumps(promoted_manifest), encoding="utf-8")
    agent._pending_retrain_result = {
        "outcome": RetrainOutcome(status="PROMOTED", reason="passed_quality_gate"),
        "manifest_snapshot": manifest_snapshot,
    }

    agent._consume_retrain_result("test")

    assert agent.model is champion_model
    assert agent.model_version == champion_version
    assert manifest_path.read_bytes() == manifest_snapshot
    assert agent.state["retrain_status"] == "RELOAD_FAILED"


def test_promoted_model_is_hot_reloaded(tmp_path: pathlib.Path):
    manifest_path = tmp_path / "models" / "nvda-v2" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    promoted_manifest = json.loads(
        pathlib.Path("models/nvda-v2/manifest.json").read_text(encoding="utf-8")
    )
    manifest_path.write_text(json.dumps(promoted_manifest), encoding="utf-8")
    agent = MarketAgent(
        AgentConfig(
            roll_no="23I-0580",
            evidence_path=str(tmp_path / "evidence"),
            model_manifest_path=str(manifest_path),
        )
    )
    champion_model = agent.model
    manifest_snapshot = manifest_path.read_bytes()

    promoted_manifest["model_version"] = "nvda-candidate-test"
    manifest_path.write_text(json.dumps(promoted_manifest), encoding="utf-8")
    agent._pending_retrain_result = {
        "outcome": RetrainOutcome(status="PROMOTED", reason="passed_quality_gate"),
        "manifest_snapshot": manifest_snapshot,
    }

    agent._consume_retrain_result("test")

    assert agent.model is not champion_model
    assert agent.model_version == "nvda-candidate-test"
    assert agent.state["retrain_status"] == "PROMOTED"
