"""Durable local evidence, pending-payload store, and receipt persistence."""
from __future__ import annotations

import datetime
import json
import pathlib
import tempfile
import uuid
from typing import Any


def utc_now_rfc3339() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_evidence_id(prefix: str = "ev") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"[:128]


def _atomic_write_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(path.parent))
    try:
        with open(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            f.flush()
        pathlib.Path(tmp_name).replace(path)
    except Exception:
        pathlib.Path(tmp_name).unlink(missing_ok=True)
        raise


def _append_jsonl(path: pathlib.Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)


class EvidenceStore:
    """Persists predictions, agent events, receipts, and crash-safe event state."""

    def __init__(self, base_dir: str | pathlib.Path):
        self.root = pathlib.Path(base_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir = self.root / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "event_state.json"
        self.predictions_log = self.root / "predictions.jsonl"
        self.events_log = self.root / "agent_events.jsonl"
        self.receipts_log = self.root / "agent_receipts.jsonl"

    def load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"events": {}, "last_prediction": None, "last_agent_status": {}}
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def save_state(self, state: dict[str, Any]) -> None:
        _atomic_write_json(self.state_path, state)

    def event_key(self, session_id: str, roll_no: str, event_id: str) -> str:
        return f"{session_id}::{roll_no}::{event_id}"

    def archive_snapshot(self, label: str, bars_payload: dict[str, Any]) -> str:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in label)[:80]
        p = self.snapshots_dir / f"{safe}_{uuid.uuid4().hex[:8]}.json"
        _atomic_write_json(p, bars_payload)
        return str(p)

    def log_prediction_attempt(
        self,
        *,
        roll_no: str,
        session_id: str,
        event_id: str,
        attempt_no: int,
        payload: dict[str, Any],
        http_status: int | None,
        receipt: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        rec = {
            "timestamp_utc": utc_now_rfc3339(),
            "roll_no": roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "attempt_no": attempt_no,
            "payload": payload,
            "http_status": http_status,
            "receipt": receipt,
            "error": error,
        }
        _append_jsonl(self.predictions_log, rec)

    def log_agent_event(
        self,
        *,
        roll_no: str,
        session_id: str,
        event_id: str | None,
        action: str,
        outcome: str,
        model_version: str | None,
        details: dict[str, Any],
        evidence_id: str | None = None,
    ) -> dict[str, Any]:
        ev_id = evidence_id or make_evidence_id(action.lower())
        rec = {
            "timestamp_utc": utc_now_rfc3339(),
            "roll_no": roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "evidence_id": ev_id,
            "action": action,
            "outcome": outcome,
            "model_version": model_version,
            "details": details,
        }
        _append_jsonl(self.events_log, rec)
        return rec

    def log_central_evidence_receipt(
        self,
        *,
        payload: dict[str, Any],
        http_status: int | None,
        receipt: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        rec = {
            "timestamp_utc": utc_now_rfc3339(),
            "payload": payload,
            "http_status": http_status,
            "receipt": receipt,
            "error": error,
        }
        _append_jsonl(self.receipts_log, rec)
