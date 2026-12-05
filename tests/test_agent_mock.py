from __future__ import annotations

import pathlib
from typing import Any

from src.agent import AgentConfig, MarketAgent
from src.validation import load_csv_rows


class FakeReplayServer:
    """In-memory mock of the instructor replay endpoints."""

    def __init__(self, bars_history: list[dict[str, Any]], session_id: str = "sess-mock-1"):
        self.bars_history = bars_history
        self.session_id = session_id
        self.phase = "WAITING"
        self.event_idx = 0
        self.current_event_id = "evt-0000"
        self.current_next_session = "2013-05-01"
        self.mismatch_next_bars = False
        self.fail_next_predictions = 0
        self.accepted_predictions: dict[str, dict[str, Any]] = {}
        self.received_agent_events: list[dict[str, Any]] = []

    def open_event(self, event_idx: int, event_id: str, next_session: str) -> None:
        self.phase = "OPEN"
        self.event_idx = event_idx
        self.current_event_id = event_id
        self.current_next_session = next_session

    def get_session(self) -> dict[str, Any]:
        if self.phase == "WAITING":
            return {
                "session_id": self.session_id,
                "symbol": "NVDA",
                "mode": "REPLAY",
                "phase": "WAITING",
                "as_of": None,
                "next_session": None,
                "event_id": None,
                "deadline_utc": None,
                "poll_seconds": 0.05,
            }
        if self.phase == "FINISHED":
            return {
                "session_id": self.session_id,
                "symbol": "NVDA",
                "mode": "REPLAY",
                "phase": "FINISHED",
                "as_of": self.bars_history[-1]["date"],
                "next_session": None,
                "event_id": None,
                "deadline_utc": None,
                "poll_seconds": 0.05,
            }
        as_of = self.bars_history[self.event_idx]["date"]
        return {
            "session_id": self.session_id,
            "symbol": "NVDA",
            "mode": "REPLAY",
            "phase": self.phase,
            "as_of": as_of,
            "next_session": self.current_next_session,
            "event_id": self.current_event_id,
            "deadline_utc": "2099-01-01T00:00:00Z",
            "poll_seconds": 0.05,
        }

    def get_bars(self, limit: int = 750) -> dict[str, Any]:
        if self.phase == "WAITING":
            return {"session_id": self.session_id, "event_id": None, "as_of": None, "bars": self.bars_history[:50]}
        end = len(self.bars_history) if self.phase == "FINISHED" else self.event_idx + 1
        snap = self.bars_history[:end][-limit:]
        ev_id = "final" if self.phase == "FINISHED" else self.current_event_id
        as_of = self.bars_history[-1]["date"] if self.phase == "FINISHED" else self.bars_history[self.event_idx]["date"]
        if self.mismatch_next_bars:
            self.mismatch_next_bars = False
            ev_id = "evt-wrong-mismatch"
        return {"session_id": self.session_id, "event_id": ev_id, "as_of": as_of, "bars": snap}

    def post_prediction(self, payload: dict[str, Any]) -> tuple[int | None, dict[str, Any] | None, str | None]:
        if self.fail_next_predictions > 0:
            self.fail_next_predictions -= 1
            return 503, {"error_code": "UNAVAILABLE", "message": "transient mock 503"}, "transient mock 503"
        key = f"{payload['session_id']}::{payload['roll_no']}::{payload['event_id']}"
        if key in self.accepted_predictions:
            if self.accepted_predictions[key]["payload"] == payload:
                return 200, self.accepted_predictions[key]["receipt"], None
            return 409, {"error_code": "CONFLICT", "message": "conflicting payload"}, "conflicting payload"
        receipt = {
            "receipt_id": f"rcpt-{payload['event_id']}",
            "accepted_at": "2026-12-05T10:00:00Z",
            "status": "ACCEPTED",
        }
        self.accepted_predictions[key] = {"payload": payload, "receipt": receipt}
        return 201, receipt, None

    def post_agent_event(self, payload: dict[str, Any]) -> tuple[int | None, dict[str, Any] | None, str | None]:
        self.received_agent_events.append(payload)
        return 201, {"receipt_id": f"ev-{payload['evidence_id']}", "accepted_at": "2026-12-05T10:00:01Z", "status": "ACCEPTED"}, None


class MockHttpAdapter:
    def __init__(self, server: FakeReplayServer):
        self.server = server

    def get_session(self):
        return self.server.get_session()

    def get_bars(self, limit: int = 750):
        return self.server.get_bars(limit=limit)

    def post_prediction(self, payload):
        return self.server.post_prediction(payload)

    def post_agent_event(self, payload):
        return self.server.post_agent_event(payload)


def test_20_events_mismatch_invalid_data_retry_and_restart_survival(tmp_path: pathlib.Path):
    all_rows = load_csv_rows("data/nvda.csv")
    srv = FakeReplayServer(all_rows[:120], session_id="replay-demo-01")
    ev_dir = tmp_path / "evidence"

    cfg = AgentConfig(
        roll_no="23I-0580",
        data_mode="replay",
        market_api_url="http://mock.local",
        market_api_token="test-token",
        session_id="replay-demo-01",
        poll_seconds=0.05,
        evidence_path=str(ev_dir),
        model_manifest_path="models/nvda-v2/manifest.json",
    )
    agent = MarketAgent(cfg, client=MockHttpAdapter(srv))  # type: ignore[arg-type]

    assert agent.step_once()["phase"] == "WAITING"
    assert len(srv.accepted_predictions) == 0

    start_idx = 50
    for step_i in range(20):
        b_idx = start_idx + step_i
        ev_id = f"evt-{step_i + 1:04d}"
        next_sess = all_rows[b_idx + 1]["date"]
        srv.open_event(b_idx, ev_id, next_sess)

        if step_i == 2:
            srv.mismatch_next_bars = True
            assert agent.step_once()["phase"] == "OPEN_MISMATCH"
            r_ok = agent.step_once()
            assert r_ok["record"]["accepted"] is True
        elif step_i == 5:
            srv.fail_next_predictions = 1
            r_ret = agent.step_once()
            assert r_ret["record"]["accepted"] is True
            assert r_ret["record"]["attempts"] >= 2
        elif step_i == 10:
            orig_bar = dict(srv.bars_history[b_idx])
            bad_bar = dict(orig_bar)
            bad_bar["volume"] = -99
            srv.bars_history[b_idx] = bad_bar
            r_bad = agent.step_once()
            assert r_bad["record"]["accepted"] is True
            assert r_bad["record"]["payload"]["status"] == "ABSTAINED"
            assert r_bad["record"]["payload"]["reason_code"] == "INVALID_DATA"
            srv.bars_history[b_idx] = orig_bar
        else:
            r_ev = agent.step_once()
            assert r_ev["record"]["accepted"] is True
            assert r_ev["record"]["payload"]["status"] == "PREDICTED"
            assert r_ev["record"]["payload"]["target_date"] == next_sess

        assert agent.step_once().get("already_accepted") is True

        if step_i % 5 == 0:
            agent = MarketAgent(cfg, client=MockHttpAdapter(srv))  # type: ignore[arg-type]

    assert len(srv.accepted_predictions) == 20
    assert (ev_dir / "predictions.jsonl").exists()
    assert (ev_dir / "agent_events.jsonl").exists()
    assert (ev_dir / "agent_receipts.jsonl").exists()

    srv.phase = "CLOSED"
    assert agent.step_once()["phase"] == "CLOSED"

    srv.phase = "FINISHED"
    assert agent.step_once()["phase"] == "FINISHED"
    assert len(agent.settled_outcomes) > 0
    drift_events = [e for e in srv.received_agent_events if e["action"] == "DRIFT_CHECK"]
    assert len(drift_events) >= 20
