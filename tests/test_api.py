from __future__ import annotations

import importlib
import pathlib

from fastapi.testclient import TestClient


def _load_api(
    monkeypatch,
    tmp_path: pathlib.Path,
    manifest_path: str = "models/nvda-v2/manifest.json",
    startup_offline: bool = True,
    cors_origins: str = "*",
):
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ROLL_NO", "23I-0580")
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv("DATASET_PATH", "data/nvda.csv")
    monkeypatch.setenv("EVIDENCE_PATH", str(evidence_dir))
    monkeypatch.setenv("MODEL_MANIFEST_PATH", manifest_path)
    monkeypatch.setenv("RUN_AGENT_LOOP", "false")
    monkeypatch.setenv("RUN_STARTUP_OFFLINE", str(startup_offline).lower())
    monkeypatch.setenv("CORS_ORIGINS", cors_origins)

    import src.api as api_module

    return importlib.reload(api_module)


def test_health_ready_latest_status_and_metrics(monkeypatch, tmp_path: pathlib.Path):
    api_module = _load_api(monkeypatch, tmp_path)
    with TestClient(api_module.app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "roll_no": "23I-0580"}

        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["ready"] is True
        assert response.json()["model_version"] == "nvda-v2"

        response = client.get("/prediction/latest")
        assert response.status_code == 200
        prediction = response.json()
        assert prediction["roll_no"] == "23I-0580"
        assert prediction["status"] in {"PREDICTED", "ABSTAINED"}

        response = client.get("/agent/status")
        assert response.status_code == 200
        status = response.json()
        assert status["roll_no"] == "23I-0580"
        assert status["model_version"] == "nvda-v2"
        assert "drift_detected" in status

        response = client.get("/metrics")
        assert response.status_code == 200
        for metric in (
            "nvda_predictions_total",
            "nvda_abstentions_total",
            "nvda_drift_detected",
            "nvda_agent_up",
            "nvda_last_poll_timestamp_seconds",
            "nvda_request_latency_seconds",
            "nvda_model_version_info",
        ):
            assert metric in response.text


def test_dashboard_page_and_configurable_cors(monkeypatch, tmp_path: pathlib.Path):
    api_module = _load_api(
        monkeypatch,
        tmp_path,
        cors_origins="https://dashboard.example",
    )
    with TestClient(api_module.app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert 'id="connect-dialog"' in response.text
        assert "prediction/latest" in response.text
        assert "agent/status" in response.text

        response = client.options(
            "/prediction/latest",
            headers={
                "Origin": "https://dashboard.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == "https://dashboard.example"

        response = client.options(
            "/prediction/latest",
            headers={
                "Origin": "https://unlisted.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.status_code == 400
        assert "access-control-allow-origin" not in response.headers


def test_latest_404_before_attempt_and_ready_503_when_model_missing(monkeypatch, tmp_path: pathlib.Path):
    manifest_path = str(tmp_path / "missing-manifest.json")
    api_module = _load_api(
        monkeypatch,
        tmp_path,
        manifest_path=manifest_path,
        startup_offline=False,
    )
    with TestClient(api_module.app) as client:
        response = client.get("/prediction/latest")
        assert response.status_code == 404

        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["ready"] is False


def test_auto_retrain_configuration_is_loaded_from_environment(monkeypatch, tmp_path: pathlib.Path):
    monkeypatch.setenv("AUTO_RETRAIN", "true")
    monkeypatch.setenv("DRIFT_PERSISTENCE_WINDOWS", "3")
    monkeypatch.setenv("RETRAIN_COOLDOWN_SECONDS", "120")
    api_module = _load_api(monkeypatch, tmp_path)

    cfg = api_module._build_config()

    assert cfg.auto_retrain is True
    assert cfg.drift_persistence_windows == 3
    assert cfg.retrain_cooldown_seconds == 120
