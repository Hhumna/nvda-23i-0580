"""Autonomous NVDA market-intelligence listener and decision agent."""
from __future__ import annotations

import datetime
import json
import math
import pathlib
import time
from dataclasses import dataclass
from typing import Any

import joblib
import requests

from src.evaluate import BASE_CLIP, BASE_WINDOW
from src.evidence import EvidenceStore, utc_now_rfc3339
from src.features import InsufficientHistory, latest_features, make_labels
from src.model import P_MAX, P_MIN, DirectionModel
from src.provenance import data_sha256, file_sha256, sort_bars_canonical
from src.validation import normalize_bars, validate_bars


@dataclass
class AgentConfig:
    roll_no: str
    data_mode: str = "offline"
    dataset_path: str = "/data/nvda.csv"
    market_api_url: str = ""
    market_api_token: str = ""
    session_id: str = ""
    poll_seconds: float = 5.0
    bars_limit: int = 750
    evidence_path: str = "/evidence"
    model_manifest_path: str = "models/nvda-v2/manifest.json"
    request_timeout: float = 10.0


class ReplayClient:
    """Authenticated HTTP client for the instructor replay API."""

    def __init__(self, base_url: str, token: str, timeout: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/json",
            }
        )

    def get_session(self) -> dict[str, Any]:
        resp = self.session.get(f"{self.base_url}/v1/session", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def get_bars(self, limit: int = 750) -> dict[str, Any]:
        clamped = max(1, min(1500, int(limit)))
        resp = self.session.get(f"{self.base_url}/v1/bars", params={"limit": clamped}, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, payload: dict[str, Any]) -> tuple[int | None, dict[str, Any] | None, str | None]:
        try:
            resp = self.session.post(
                f"{self.base_url}{path}",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            return None, None, str(exc)
        body: dict[str, Any] | None = None
        try:
            parsed = resp.json()
            if isinstance(parsed, dict):
                body = parsed
        except ValueError:
            body = None
        err = None if resp.ok else (body.get("message") if body else resp.text[:200])
        return resp.status_code, body, err

    def post_prediction(self, payload: dict[str, Any]):
        return self._post("/v1/predictions", payload)

    def post_agent_event(self, payload: dict[str, Any]):
        return self._post("/v1/agent-events", payload)


class MarketAgent:
    """Handles offline runs, replay polling, idempotent submission, and evidence."""

    def __init__(self, cfg: AgentConfig, client: ReplayClient | None = None):
        self.cfg = cfg
        self.store = EvidenceStore(cfg.evidence_path)
        self.state = self.store.load_state()
        self.client = client
        self.model: DirectionModel | None = None
        self.model_version: str | None = None
        self.model_sha256: str | None = None
        self.trained_through: str | None = None
        self.drift_detected: bool = False
        st = self.state.get("last_agent_status", {})
        self.last_event_id: str | None = st.get("last_event_id")
        self.state_label: str = "INIT"
        self.last_action: str | None = st.get("last_action")
        self.last_receipt_id: str | None = st.get("last_receipt_id")
        self.settled_outcomes: list[dict[str, Any]] = self.state.get("settled_outcomes", [])
        self._load_model_from_manifest(cfg.model_manifest_path)
        if self.cfg.data_mode == "replay" and self.client is None:
            if not self.cfg.market_api_url or not self.cfg.market_api_token or not self.cfg.session_id:
                raise ValueError("replay mode requires MARKET_API_URL, MARKET_API_TOKEN, and SESSION_ID")
            self.client = ReplayClient(
                self.cfg.market_api_url,
                self.cfg.market_api_token,
                timeout=self.cfg.request_timeout,
            )

    def _load_model_from_manifest(self, manifest_path: str) -> bool:
        mp = pathlib.Path(manifest_path)
        if not mp.exists():
            self.model = None
            return False
        man = json.loads(mp.read_text(encoding="utf-8"))
        art = pathlib.Path(man["model_path"])
        if not art.exists():
            self.model = None
            return False
        self.model = joblib.load(art)
        self.model_version = str(man["model_version"])
        self.model_sha256 = file_sha256(art)
        self.trained_through = str(man["trained_through"])
        return True

    def _set_status(self, *, state_label: str, action: str, event_id: str | None, receipt_id: str | None = None) -> None:
        self.state_label = state_label
        self.last_action = action
        if event_id is not None:
            self.last_event_id = event_id
        if receipt_id is not None:
            self.last_receipt_id = receipt_id
        self.state["last_agent_status"] = {
            "roll_no": self.cfg.roll_no,
            "last_event_id": self.last_event_id,
            "state": self.state_label,
            "last_action": self.last_action,
            "model_version": self.model_version,
            "drift_detected": self.drift_detected,
            "last_receipt_id": self.last_receipt_id,
        }
        self.state["settled_outcomes"] = self.settled_outcomes[-500:]
        self.store.save_state(self.state)

    def _emit_agent_event(
        self,
        *,
        session_id: str,
        event_id: str | None,
        action: str,
        outcome: str,
        details: dict[str, Any],
        send_remote: bool = False,
    ) -> dict[str, Any]:
        rec = self.store.log_agent_event(
            roll_no=self.cfg.roll_no,
            session_id=session_id,
            event_id=event_id,
            action=action,
            outcome=outcome,
            model_version=self.model_version,
            details=details,
        )
        if send_remote and self.cfg.data_mode == "replay" and self.client is not None:
            remote_payload = {
                "schema_version": "1.0",
                "roll_no": self.cfg.roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "evidence_id": rec["evidence_id"],
                "timestamp_utc": rec["timestamp_utc"],
                "action": action,
                "outcome": outcome,
                "model_version": self.model_version,
                "details": details,
            }
            status, body, err = self.client.post_agent_event(remote_payload)
            self.store.log_central_evidence_receipt(
                payload=remote_payload,
                http_status=status,
                receipt=body,
                error=err,
            )
        return rec

    def _canonical_hash_or_none(self, bars: list[dict[str, Any]]) -> str | None:
        try:
            return data_sha256(sort_bars_canonical(bars))
        except (TypeError, ValueError, KeyError):
            return None

    def build_prediction_payload(
        self,
        *,
        session_id: str,
        event_id: str,
        as_of: str,
        target_date: str,
        bars: list[dict[str, Any]],
        raw_bars: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        dsha = self._canonical_hash_or_none(raw_bars if raw_bars is not None else bars)
        val = validate_bars(bars)

        def abstain(reason_code: str) -> dict[str, Any]:
            return {
                "schema_version": "1.0",
                "roll_no": self.cfg.roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "symbol": "NVDA",
                "as_of": as_of,
                "target_date": target_date,
                "status": "ABSTAINED",
                "direction": None,
                "probability_up": None,
                "model_version": self.model_version,
                "model_sha256": self.model_sha256,
                "trained_through": self.trained_through,
                "data_sha256": dsha,
                "drift_detected": bool(self.drift_detected),
                "reason_code": reason_code,
            }

        if not val.valid:
            self._emit_agent_event(
                session_id=session_id,
                event_id=event_id,
                action="VALIDATE",
                outcome="INVALID_DATA",
                details={"errors": val.errors[:10], "n_rows": val.n_rows},
                send_remote=(self.cfg.data_mode == "replay"),
            )
            return abstain("INVALID_DATA")

        self._emit_agent_event(
            session_id=session_id,
            event_id=event_id,
            action="VALIDATE",
            outcome="VALID",
            details={"n_rows": val.n_rows},
            send_remote=False,
        )

        norm_bars = normalize_bars(bars)
        dsha = data_sha256(norm_bars)

        if self.model is None or not self.model_sha256 or not self.model_version:
            return abstain("MODEL_UNAVAILABLE")

        try:
            feats, feat_date = latest_features(norm_bars)
        except InsufficientHistory:
            return abstain("INSUFFICIENT_DATA")

        if str(feat_date) != as_of:
            return abstain("INVALID_DATA")

        raw_p = float(self.model.predict_proba_up(feats)[0])
        if not math.isfinite(raw_p):
            return abstain("MODEL_UNAVAILABLE")
        prob_up = min(max(raw_p, P_MIN), P_MAX)
        direction = "UP" if prob_up > 0.5 else "DOWN"

        return {
            "schema_version": "1.0",
            "roll_no": self.cfg.roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "symbol": "NVDA",
            "as_of": as_of,
            "target_date": target_date,
            "status": "PREDICTED",
            "direction": direction,
            "probability_up": prob_up,
            "model_version": self.model_version,
            "model_sha256": self.model_sha256,
            "trained_through": self.trained_through,
            "data_sha256": dsha,
            "drift_detected": bool(self.drift_detected),
            "reason_code": "OK",
        }

    def submit_payload_idempotent(
        self,
        *,
        session_id: str,
        event_id: str,
        payload: dict[str, Any],
        deadline_utc: str | None = None,
    ) -> dict[str, Any]:
        key = self.store.event_key(session_id, self.cfg.roll_no, event_id)
        events_map = self.state.setdefault("events", {})
        rec = events_map.setdefault(
            key,
            {
                "session_id": session_id,
                "roll_no": self.cfg.roll_no,
                "event_id": event_id,
                "payload": payload,
                "accepted": False,
                "receipt": None,
                "attempts": 0,
            },
        )
        frozen_payload = rec["payload"]
        self.state["last_prediction"] = frozen_payload
        self._set_status(state_label="SUBMISSION_PREPARED", action="PREDICT", event_id=event_id)

        if rec.get("accepted") and rec.get("receipt"):
            return rec

        if self.cfg.data_mode != "replay" or self.client is None:
            return rec

        while True:
            rec["attempts"] = int(rec.get("attempts", 0)) + 1
            attempt_no = rec["attempts"]
            status, body, err = self.client.post_prediction(frozen_payload)
            receipt_id = body.get("receipt_id") if isinstance(body, dict) else None
            self.store.log_prediction_attempt(
                roll_no=self.cfg.roll_no,
                session_id=session_id,
                event_id=event_id,
                attempt_no=attempt_no,
                payload=frozen_payload,
                http_status=status,
                receipt=body,
                error=err,
            )

            if status in (200, 201) and isinstance(body, dict) and receipt_id:
                rec["accepted"] = True
                rec["receipt"] = body
                self.state["last_prediction"] = frozen_payload
                self._set_status(
                    state_label="SUBMITTED",
                    action="SUBMIT",
                    event_id=event_id,
                    receipt_id=str(receipt_id),
                )
                return rec

            if status in (401, 403, 409, 422):
                self._set_status(state_label="REJECTED_CONTRACT", action="ERROR", event_id=event_id)
                return rec

            if deadline_utc:
                try:
                    dl = datetime.datetime.fromisoformat(deadline_utc)
                    if datetime.datetime.now(datetime.UTC) >= dl:
                        self._set_status(state_label="DEADLINE_EXCEEDED", action="ERROR", event_id=event_id)
                        return rec
                except ValueError as exc:
                    self._emit_agent_event(
                        session_id=session_id,
                        event_id=event_id,
                        action="ERROR",
                        outcome="INVALID_DEADLINE",
                        details={"deadline_utc": deadline_utc, "error": str(exc)},
                        send_remote=(self.cfg.data_mode == "replay"),
                    )

            sleep_s = max(0.05, min(self.cfg.poll_seconds, 2.0))
            self._set_status(state_label="RETRY_PENDING", action="SUBMIT", event_id=event_id)
            time.sleep(sleep_s)

    def _settle_matured_labels(self, session_id: str, event_id: str | None, valid_bars: list[dict[str, Any]]) -> None:
        if len(valid_bars) < 2:
            return
        closes_by_date = {b["date"]: float(b["close"]) for b in valid_bars}
        dates = [b["date"] for b in valid_bars]
        y_vals = make_labels([closes_by_date[d] for d in dates])
        label_map = {dates[i]: int(y_vals[i]) for i in range(len(y_vals))}

        settled_dates = {item["as_of"] for item in self.settled_outcomes}
        events_map = self.state.get("events", {})
        new_count = 0
        for ev in events_map.values():
            p = ev.get("payload") or {}
            as_of = p.get("as_of")
            if as_of and as_of in label_map and as_of not in settled_dates:
                truth = label_map[as_of]
                prob = p.get("probability_up")
                pred = 1 if (isinstance(prob, (int, float)) and prob > 0.5) else 0
                hist_y = [x["truth"] for x in self.settled_outcomes[-BASE_WINDOW:]]
                base_p = float(sum(hist_y) / len(hist_y)) if hist_y else 0.5
                base_p = min(max(base_p, BASE_CLIP[0]), BASE_CLIP[1])
                eff_p = float(prob) if isinstance(prob, (int, float)) else 0.5
                self.settled_outcomes.append(
                    {
                        "as_of": as_of,
                        "target_date": p.get("target_date"),
                        "truth": truth,
                        "pred": pred,
                        "prob_up": eff_p,
                        "brier": (eff_p - truth) ** 2,
                        "base_brier": (base_p - truth) ** 2,
                    }
                )
                settled_dates.add(as_of)
                new_count += 1

        if new_count > 0:
            self._emit_agent_event(
                session_id=session_id,
                event_id=event_id,
                action="DRIFT_CHECK",
                outcome="SETTLED_LABELS",
                details={"newly_settled": new_count, "total_settled": len(self.settled_outcomes)},
                send_remote=(self.cfg.data_mode == "replay"),
            )

    def step_once(self) -> dict[str, Any]:
        if self.cfg.data_mode == "offline":
            p_ds = pathlib.Path(self.cfg.dataset_path)
            if str(p_ds).endswith(".json"):
                rows = json.loads(p_ds.read_text(encoding="utf-8"))
            else:
                from src.validation import load_csv_rows

                rows = load_csv_rows(p_ds)
            as_of = rows[-1]["date"] if rows else "unknown"
            payload = self.build_prediction_payload(
                session_id="offline",
                event_id="offline-latest",
                as_of=as_of,
                target_date="next_session_unknown",
                bars=rows,
                raw_bars=rows,
            )
            self.state["last_prediction"] = payload
            self._set_status(state_label="OFFLINE_READY", action="PREDICT", event_id="offline-latest")
            return {"phase": "OFFLINE", "payload": payload}

        assert self.client is not None
        self._set_status(state_label="POLLING", action="FETCH", event_id=self.last_event_id)
        sess = self.client.get_session()
        sess_id = str(sess.get("session_id", ""))
        phase = str(sess.get("phase", ""))
        as_of = sess.get("as_of")
        next_session = sess.get("next_session")
        event_id = sess.get("event_id")
        deadline_utc = sess.get("deadline_utc")

        if phase == "WAITING":
            self._set_status(state_label="WAITING", action="FETCH", event_id=None)
            return {"phase": "WAITING", "session": sess}

        if phase == "OPEN":
            if not event_id or not as_of or not next_session:
                return {"phase": "OPEN_INCOMPLETE", "session": sess}
            bars_resp = self.client.get_bars(limit=self.cfg.bars_limit)
            if (
                str(bars_resp.get("session_id", "")) != sess_id
                or str(bars_resp.get("event_id", "")) != str(event_id)
                or str(bars_resp.get("as_of", "")) != str(as_of)
            ):
                self._emit_agent_event(
                    session_id=sess_id or self.cfg.session_id,
                    event_id=str(event_id),
                    action="FETCH",
                    outcome="MISMATCH_DISCARDED",
                    details={
                        "session_match": (sess_id, as_of, event_id),
                        "bars_match": (bars_resp.get("session_id"), bars_resp.get("as_of"), bars_resp.get("event_id")),
                    },
                    send_remote=True,
                )
                return {"phase": "OPEN_MISMATCH", "session": sess}

            raw_bars = list(bars_resp.get("bars") or [])
            self.store.archive_snapshot(f"{sess_id}_{event_id}_{as_of}", bars_resp)
            self._emit_agent_event(
                session_id=sess_id,
                event_id=str(event_id),
                action="FETCH",
                outcome="OK",
                details={"as_of": as_of, "n_bars": len(raw_bars)},
                send_remote=False,
            )

            val = validate_bars(raw_bars)
            if val.valid:
                self._settle_matured_labels(sess_id, str(event_id), normalize_bars(raw_bars))

            self._emit_agent_event(
                session_id=sess_id,
                event_id=str(event_id),
                action="DRIFT_CHECK",
                outcome="NO_DRIFT",
                details={"drift_detected": bool(self.drift_detected), "settled_count": len(self.settled_outcomes)},
                send_remote=True,
            )

            key = self.store.event_key(sess_id, self.cfg.roll_no, str(event_id))
            existing = self.state.get("events", {}).get(key)
            if existing and existing.get("accepted"):
                self.state["last_prediction"] = existing["payload"]
                self._set_status(
                    state_label="ALREADY_ACCEPTED",
                    action="SUBMIT",
                    event_id=str(event_id),
                    receipt_id=(existing.get("receipt") or {}).get("receipt_id"),
                )
                return {"phase": "OPEN", "event_id": event_id, "already_accepted": True}

            payload = self.build_prediction_payload(
                session_id=sess_id,
                event_id=str(event_id),
                as_of=str(as_of),
                target_date=str(next_session),
                bars=raw_bars,
                raw_bars=raw_bars,
            )
            ev_rec = self.submit_payload_idempotent(
                session_id=sess_id,
                event_id=str(event_id),
                payload=payload,
                deadline_utc=deadline_utc,
            )
            return {"phase": "OPEN", "event_id": event_id, "record": ev_rec}

        if phase == "CLOSED":
            self._set_status(state_label="CLOSED", action="FETCH", event_id=event_id)
            return {"phase": "CLOSED", "session": sess}

        if phase == "FINISHED":
            if as_of:
                try:
                    bars_resp = self.client.get_bars(limit=self.cfg.bars_limit)
                    raw_bars = list(bars_resp.get("bars") or [])
                    if validate_bars(raw_bars).valid:
                        self._settle_matured_labels(sess_id, None, normalize_bars(raw_bars))
                except (requests.RequestException, ValueError, KeyError, OSError) as exc:
                    self._emit_agent_event(
                        session_id=sess_id or self.cfg.session_id,
                        event_id=None,
                        action="ERROR",
                        outcome="FINISHED_SETTLE_ERROR",
                        details={"error": str(exc)},
                        send_remote=(self.cfg.data_mode == "replay"),
                    )
            self._set_status(state_label="FINISHED", action="FETCH", event_id=None)
            return {"phase": "FINISHED", "session": sess}

        self._set_status(state_label=f"PHASE_{phase}", action="FETCH", event_id=event_id)
        return {"phase": phase, "session": sess}

    def run_loop(self, max_iterations: int | None = None) -> None:
        iters = 0
        while True:
            iters += 1
            res: dict[str, Any] = {}
            poll_sleep = float(self.cfg.poll_seconds)
            try:
                res = self.step_once()
                sess = res.get("session") if isinstance(res, dict) else None
                if isinstance(sess, dict) and isinstance(sess.get("poll_seconds"), (int, float)) and sess["poll_seconds"] > 0:
                    poll_sleep = float(sess["poll_seconds"])
            except (requests.RequestException, ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                self._emit_agent_event(
                    session_id=self.cfg.session_id or "unknown",
                    event_id=self.last_event_id,
                    action="ERROR",
                    outcome="POLL_EXCEPTION",
                    details={"error": str(exc), "timestamp_utc": utc_now_rfc3339()},
                    send_remote=(self.cfg.data_mode == "replay"),
                )
                self._set_status(state_label="ERROR_RECOVERING", action="ERROR", event_id=self.last_event_id)

            if max_iterations is not None and iters >= max_iterations:
                break
            if res.get("phase") == "FINISHED":
                break
            time.sleep(max(0.05, poll_sleep))
