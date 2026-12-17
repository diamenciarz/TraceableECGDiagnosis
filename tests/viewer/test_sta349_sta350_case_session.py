"""STA-349 / STA-350: case-session reasoning agent choice and cost limit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage

from app import ui_preferences
from app.case_session import start_case_session
from app.main import app
from app.reasoning_service import (
    CASE_SESSION_REASONING_AGENT_DEFAULT,
    _execute_run,
    _run_dir_for_id,
    resolve_case_session_reasoning_agent,
    start_click_time_reasoning_run,
)
from reasoning.case_builder import MATH_STATUS_PRESENT
from reasoning.harness import ScriptedChatModel, beats_window_fixture
from reasoning.paths import REPORT_JSON_FILENAME
from reasoning.run_state import REPORT_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.report_fallback import report_is_submitted
from tests.reasoning.test_api_dry_run import _inputs_from_fixture, _patch_window
from tests.reasoning.test_sta309_cost_limit import (
    BEATS_WINDOW_SIGNAL_ID,
    CALL_USD,
    _inspect_script,
    _paid_call_count,
)


client = TestClient(app)


def _with_cost(messages: list[BaseMessage], usd: float) -> list[AIMessage]:
    out: list[AIMessage] = []
    for message in messages:
        meta = dict(getattr(message, "response_metadata", None) or {})
        usage = dict(meta.get("token_usage") or {})
        usage["prompt_tokens"] = int(usage.get("prompt_tokens") or 1)
        usage["completion_tokens"] = int(usage.get("completion_tokens") or 1)
        usage["cost"] = float(usd)
        out.append(message.model_copy(update={"response_metadata": {**meta, "token_usage": usage}}))
    return out


def _meta(_session) -> dict:
    return {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]}


def _evaluate(_session) -> dict:
    return {
        "candidates": [
            {
                "id": "acute_myocardial_infarction",
                "math_status": MATH_STATUS_PRESENT,
            }
        ]
    }


def _patch_runs(monkeypatch, tmp_path: Path) -> Path:
    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    return root


def _start_session(tmp_path: Path, **kwargs):
    defaults = dict(
        patient_id="p1",
        signal_id=BEATS_WINDOW_SIGNAL_ID,
        graph_path="demo/beats_window.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        synchronous=True,
    )
    defaults.update(kwargs)

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    defaults.setdefault("delineate_fn", delineate_fn)
    return start_case_session(**defaults)


@pytest.fixture(autouse=True)
def _clear_live_runs():
    from app import reasoning_service

    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()
    yield
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()


def test_resolve_case_session_reasoning_agent_defaults_to_v5(tmp_path, monkeypatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)
    assert resolve_case_session_reasoning_agent(None) == CASE_SESSION_REASONING_AGENT_DEFAULT
    ui_preferences.save_ui_preferences({"case_session_reasoning_agent": "V8"})
    assert resolve_case_session_reasoning_agent(None) == CASE_SESSION_REASONING_AGENT_DEFAULT
    ui_preferences.save_ui_preferences({
        "case_session_reasoning_agent": "V8",
        "case_session_reasoning_agent_chosen": True,
    })
    assert resolve_case_session_reasoning_agent(None) == "V8"
    assert resolve_case_session_reasoning_agent("V8") == "V8"
    with pytest.raises(Exception) as exc:
        resolve_case_session_reasoning_agent("not_an_agent")
    assert exc.value.status_code == 400


def test_case_session_run_v8_run_id_ends_with_v8(tmp_path, monkeypatch):
    _patch_runs(monkeypatch, tmp_path)
    monkeypatch.setattr("app.reasoning_service._install_click_case", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("app.reasoning_service._spawn_run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("app.reasoning_service._record_run_inputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("app.reasoning_service._stamp_run_kb_hash", lambda *_args, **_kwargs: None)
    result = start_click_time_reasoning_run(
        graph_path="demo/Graph.graphml",
        signal_id="uploaded:demo:rec",
        case={},
        scope={},
        agent="V8",
        session_key="sess1",
    )
    assert result["agent"] == "V8"
    assert str(result["id"]).endswith("/V8")
    session = _start_session(tmp_path)
    monkeypatch.setattr(
        "app.reasoning_service.start_click_time_reasoning_run",
        lambda **_kwargs: result,
    )
    session.request_run(agent="V8")
    assert str(session.reasoning_run_id).endswith("/V8")


def test_case_session_run_passes_agent_to_click_time_start(tmp_path, monkeypatch):
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "app.reasoning_service.start_click_time_reasoning_run",
        lambda **kwargs: calls.append(kwargs) or {"id": "run-x", "agent": kwargs.get("agent"), "status": "running"},
    )
    session = _start_session(tmp_path)
    session.request_run(agent="V8")
    assert calls
    assert calls[-1]["agent"] == "V8"


def test_http_case_session_run_accepts_agent_body(tmp_path, monkeypatch):
    captured: list[str] = []

    def fake_request_run(self, *, agent: str | None = None, cost_limit_usd: float | None = None):
        captured.append(str(agent or ""))
        return self.public_state()

    monkeypatch.setattr("app.case_session.CaseSession.request_run", fake_request_run)
    session = _start_session(tmp_path)
    ok = client.post(f"/api/case-sessions/{session.id}/run", json={"agent": "V8"})
    assert ok.status_code == 200
    assert captured == ["V8"]


@pytest.mark.parametrize("agent_name", ["V8"])
def test_case_session_reasoning_run_stops_at_cost_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_name: str,
):
    fixture = beats_window_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=list(fixture.beats or [])))
    reasoning_root = _patch_runs(monkeypatch, tmp_path)
    lead = ScriptedChatModel(responses=_with_cost(_inspect_script(20), CALL_USD))
    monkeypatch.setattr("app.reasoning_service.LLM_FACTORY", lambda: lead)
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)

    session = _start_session(tmp_path)
    session.request_run(agent=agent_name, cost_limit_usd=0.25)
    run_id = session.reasoning_run_id
    assert run_id
    run_dir = _run_dir_for_id(str(run_id))
    paid_calls, paid_usd = _paid_call_count(run_dir)
    assert paid_calls <= 3
    assert paid_usd < 0.25 + CALL_USD + 1e-9

    state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        report = state.read().payload(REPORT_STORE)
        assert report.get("incomplete") is True
        assert report.get("fallback_reason") == "cost limit reached"
        assert report_is_submitted(report) is False
        assert (run_dir / REPORT_JSON_FILENAME).is_file()
    finally:
        discard_reasoning_run_state(run_dir)

    status = client.get(f"/api/reasoning/runs/{run_id}")
    assert status.status_code == 200
    body = status.json()
    assert body.get("stop_reason") == "cost limit reached"


def test_ui_preferences_case_session_reasoning_agent_round_trip(tmp_path, monkeypatch):
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)
    saved = client.put("/api/ui-preferences", json={"case_session_reasoning_agent": "V8"})
    assert saved.status_code == 200
    assert saved.json()["case_session_reasoning_agent"] == "V8"
    kept = client.put("/api/ui-preferences", json={"builder_left_ratio": 0.2})
    assert kept.json()["case_session_reasoning_agent"] == "V8"
