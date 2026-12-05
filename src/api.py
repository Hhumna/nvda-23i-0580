"""FastAPI service exposing agent status, predictions, and NVDA metrics."""
from __future__ import annotations

import logging
import os
import pathlib
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import requests
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Info,
    generate_latest,
)

from src.agent import AgentConfig, MarketAgent

logger = logging.getLogger(__name__)

ROLL_NO = os.getenv("ROLL_NO", "23I-0580")
DATA_MODE = os.getenv("DATA_MODE", "offline")
DATASET_PATH = os.getenv("DATASET_PATH", "data/nvda.csv")
MARKET_API_URL = os.getenv("MARKET_API_URL", "")
MARKET_API_TOKEN = os.getenv("MARKET_API_TOKEN", "")
SESSION_ID = os.getenv("SESSION_ID", "")
POLL_SECONDS = float(os.getenv("POLL_SECONDS", "5.0"))
BARS_LIMIT = int(os.getenv("BARS_LIMIT", "750"))
EVIDENCE_PATH = os.getenv("EVIDENCE_PATH", "evidence")
MODEL_MANIFEST_PATH = os.getenv("MODEL_MANIFEST_PATH", "models/nvda-v2/manifest.json")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "10.0"))
RUN_AGENT_LOOP = os.getenv("RUN_AGENT_LOOP", "false").lower() in ("1", "true", "yes")
RUN_STARTUP_OFFLINE = os.getenv("RUN_STARTUP_OFFLINE", "true").lower() in ("1", "true", "yes")
AUTO_RETRAIN = os.getenv("AUTO_RETRAIN", "false").lower() in ("1", "true", "yes")
DRIFT_PERSISTENCE_WINDOWS = int(os.getenv("DRIFT_PERSISTENCE_WINDOWS", "2"))
RETRAIN_COOLDOWN_SECONDS = float(os.getenv("RETRAIN_COOLDOWN_SECONDS", "86400"))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]

_METRICS_REGISTRY = CollectorRegistry()

NVDA_PREDICTIONS_TOTAL = Counter(
    "nvda_predictions_total",
    "Total NVDA predictions produced or submitted.",
    ["roll_no", "status", "direction"],
    registry=_METRICS_REGISTRY,
)
NVDA_ABSTENTIONS_TOTAL = Counter(
    "nvda_abstentions_total",
    "Total NVDA abstentions grouped by reason code.",
    ["roll_no", "reason_code"],
    registry=_METRICS_REGISTRY,
)
NVDA_DRIFT_DETECTED = Gauge(
    "nvda_drift_detected",
    "Whether drift is currently flagged (1) or not (0).",
    ["roll_no"],
    registry=_METRICS_REGISTRY,
)
NVDA_AGENT_UP = Gauge(
    "nvda_agent_up",
    "Whether the agent/API runtime is healthy and operating (1) or degraded (0).",
    ["roll_no", "mode"],
    registry=_METRICS_REGISTRY,
)
NVDA_LAST_POLL_TIMESTAMP_SECONDS = Gauge(
    "nvda_last_poll_timestamp_seconds",
    "Unix epoch timestamp of the most recent poll or step.",
    ["roll_no"],
    registry=_METRICS_REGISTRY,
)
NVDA_REQUEST_LATENCY_SECONDS = Histogram(
    "nvda_request_latency_seconds",
    "HTTP request latency for FastAPI endpoints.",
    ["method", "endpoint", "status_code"],
    registry=_METRICS_REGISTRY,
)
NVDA_MODEL_VERSION_INFO = Info(
    "nvda_model_version",
    "Active model version and provenance metadata.",
    registry=_METRICS_REGISTRY,
)

_LOCK = threading.Lock()
_ENVELOPE_LOCK = threading.Lock()
_AGENT: MarketAgent | None = None
_STOP_EVENT = threading.Event()
_BG_THREAD: threading.Thread | None = None
_RECENT_ENVELOPES: list[dict[str, Any]] = []
_MAX_RECENT_ENVELOPES = 200


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    global _BG_THREAD
    try:
        agent = _get_or_init_agent()
        if agent.cfg.data_mode == "offline" and RUN_STARTUP_OFFLINE:
            with _LOCK:
                agent.step_once()
                prediction = agent.state.get("last_prediction")
                if isinstance(prediction, dict):
                    _record_prediction_metrics(prediction)
        with _LOCK:
            _sync_agent_gauges(agent)
        if RUN_AGENT_LOOP and agent.cfg.data_mode == "replay" and _BG_THREAD is None:
            _STOP_EVENT.clear()
            _BG_THREAD = threading.Thread(target=_background_worker, name="nvda-agent-worker", daemon=True)
            _BG_THREAD.start()
        yield
    finally:
        _STOP_EVENT.set()
        if _BG_THREAD is not None:
            _BG_THREAD.join(timeout=5.0)
            if not _BG_THREAD.is_alive():
                _BG_THREAD = None


app = FastAPI(title="NVDA Market Intelligence API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET"],
)


@app.middleware("http")
async def record_latency(request: Request, call_next):
    start = time.perf_counter()
    status_code = "500"
    try:
        response = await call_next(request)
        status_code = str(response.status_code)
        return response
    finally:
        NVDA_REQUEST_LATENCY_SECONDS.labels(
            method=request.method,
            endpoint=request.url.path,
            status_code=status_code,
        ).observe(time.perf_counter() - start)


def _record_prediction_metrics(payload: dict[str, Any] | None) -> None:
    if not isinstance(payload, dict):
        return
    status = str(payload.get("status") or "UNKNOWN")
    direction = str(payload.get("direction") or "NONE")
    NVDA_PREDICTIONS_TOTAL.labels(roll_no=ROLL_NO, status=status, direction=direction).inc()
    if status == "ABSTAINED":
        reason = str(payload.get("reason_code") or "UNKNOWN")
        NVDA_ABSTENTIONS_TOTAL.labels(roll_no=ROLL_NO, reason_code=reason).inc()
    with _ENVELOPE_LOCK:
        _RECENT_ENVELOPES.append(payload)
        if len(_RECENT_ENVELOPES) > _MAX_RECENT_ENVELOPES:
            del _RECENT_ENVELOPES[:-_MAX_RECENT_ENVELOPES]


def _sync_agent_gauges(agent: MarketAgent | None) -> None:
    if agent is None:
        NVDA_AGENT_UP.labels(roll_no=ROLL_NO, mode=DATA_MODE).set(0)
        NVDA_DRIFT_DETECTED.labels(roll_no=ROLL_NO).set(0)
        return
    up_val = 1 if agent.state_label != "ERROR_RECOVERING" else 0
    NVDA_AGENT_UP.labels(roll_no=agent.cfg.roll_no, mode=agent.cfg.data_mode).set(up_val)
    NVDA_DRIFT_DETECTED.labels(roll_no=agent.cfg.roll_no).set(1 if agent.drift_detected else 0)
    NVDA_LAST_POLL_TIMESTAMP_SECONDS.labels(roll_no=agent.cfg.roll_no).set(time.time())
    NVDA_MODEL_VERSION_INFO.info(
        {
            "roll_no": agent.cfg.roll_no,
            "model_version": agent.model_version or "none",
            "model_sha256": agent.model_sha256 or "none",
            "trained_through": agent.trained_through or "none",
            "data_mode": agent.cfg.data_mode,
        }
    )


def _build_config() -> AgentConfig:
    return AgentConfig(
        roll_no=ROLL_NO,
        data_mode=DATA_MODE,
        dataset_path=DATASET_PATH,
        market_api_url=MARKET_API_URL,
        market_api_token=MARKET_API_TOKEN,
        session_id=SESSION_ID,
        poll_seconds=POLL_SECONDS,
        bars_limit=BARS_LIMIT,
        evidence_path=EVIDENCE_PATH,
        model_manifest_path=MODEL_MANIFEST_PATH,
        request_timeout=REQUEST_TIMEOUT,
        auto_retrain=AUTO_RETRAIN,
        drift_persistence_windows=DRIFT_PERSISTENCE_WINDOWS,
        retrain_cooldown_seconds=RETRAIN_COOLDOWN_SECONDS,
    )


def _get_or_init_agent() -> MarketAgent:
    global _AGENT
    with _LOCK:
        if _AGENT is None:
            _AGENT = MarketAgent(_build_config())
        return _AGENT


def _background_worker() -> None:
    while not _STOP_EVENT.is_set():
        sleep_s = POLL_SECONDS
        try:
            agent = _get_or_init_agent()
            with _LOCK:
                previous_prediction = agent.state.get("last_prediction")
                result = agent.step_once()
                prediction = agent.state.get("last_prediction")
                if isinstance(prediction, dict) and prediction != previous_prediction:
                    _record_prediction_metrics(prediction)
                _sync_agent_gauges(agent)
                session = result.get("session") if isinstance(result, dict) else None
                if (
                    isinstance(session, dict)
                    and isinstance(session.get("poll_seconds"), (int, float))
                    and session["poll_seconds"] > 0
                ):
                    sleep_s = float(session["poll_seconds"])
        except (requests.RequestException, ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            logger.exception("Background agent step failed")
            try:
                with _LOCK:
                    agent = _AGENT
                    if agent is not None:
                        agent._emit_agent_event(
                            session_id=agent.cfg.session_id or "unknown",
                            event_id=agent.last_event_id,
                            action="ERROR",
                            outcome="POLL_EXCEPTION",
                            details={"error": str(exc)},
                            send_remote=(agent.cfg.data_mode == "replay"),
                        )
                        agent._set_status(
                            state_label="ERROR_RECOVERING",
                            action="ERROR",
                            event_id=agent.last_event_id,
                        )
                        _sync_agent_gauges(agent)
            except (OSError, ValueError, TypeError):
                logger.exception("Could not persist background agent error")
        _STOP_EVENT.wait(timeout=max(0.1, sleep_s))


@app.get("/health")
def health() -> dict[str, str]:
    with _LOCK:
        _sync_agent_gauges(_AGENT)
    return {"status": "ok", "roll_no": ROLL_NO}


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(pathlib.Path(__file__).with_name("dashboard.html"), media_type="text/html")


@app.get("/ready")
def ready() -> JSONResponse:
    agent = _get_or_init_agent()
    with _LOCK:
        if agent.model is None or not agent.model_version or not agent.model_sha256:
            try:
                agent._load_model_from_manifest(agent.cfg.model_manifest_path)
            except (OSError, ValueError, KeyError, TypeError):
                logger.exception("Could not load serving model")
        _sync_agent_gauges(agent)
        is_ready = bool(
            agent.model is not None
            and agent.model_version
            and agent.model_sha256
            and pathlib.Path(agent.cfg.evidence_path).exists()
        )
        model_version = agent.model_version
    return JSONResponse(
        status_code=200 if is_ready else 503,
        content={"ready": is_ready, "model_version": model_version},
    )


@app.get("/prediction/latest")
def prediction_latest() -> dict[str, Any]:
    agent = _get_or_init_agent()
    with _LOCK:
        prediction = agent.state.get("last_prediction")
        if not isinstance(prediction, dict) or not prediction:
            raise HTTPException(status_code=404, detail="no prediction attempt recorded yet")
        return dict(prediction)


@app.get("/agent/status")
def agent_status() -> dict[str, Any]:
    agent = _get_or_init_agent()
    with _LOCK:
        _sync_agent_gauges(agent)
        return {
            "roll_no": agent.cfg.roll_no,
            "last_event_id": agent.last_event_id,
            "state": agent.state_label,
            "last_action": agent.last_action,
            "model_version": agent.model_version,
            "drift_detected": bool(agent.drift_detected),
            "drift_streak": agent.drift_streak,
            "retrain_status": agent.state.get("retrain_status", "IDLE"),
            "last_receipt_id": agent.last_receipt_id,
        }


@app.get("/metrics")
def metrics() -> Response:
    agent = _get_or_init_agent()
    with _LOCK:
        _sync_agent_gauges(agent)
    return Response(content=generate_latest(_METRICS_REGISTRY), media_type=CONTENT_TYPE_LATEST)
