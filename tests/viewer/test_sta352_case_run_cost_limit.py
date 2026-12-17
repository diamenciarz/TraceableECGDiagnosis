"""STA-352: per-run cost_limit_usd on case-session reasoning runs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage

from app.case_session import start_case_session
from app.main import app
from app.reasoning_service import _execute_run, _run_dir_for_id
from reasoning.harness import ScriptedChatModel, beats_window_fixture
from reasoning.paths import REPORT_JSON_FILENAME
from reasoning.run_scope import load_run_scope
from reasoning.run_state import REPORT_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.report_fallback import report_is_submitted
from tests.reasoning.test_api_dry_run import _inputs_from_fixture, _patch_window
from tests.reasoning.test_sta309_cost_limit import (
    BEATS_WINDOW_SIGNAL_ID,
    CALL_USD,
    _inspect_script,
    _paid_call_count,
)
from tests.viewer.test_sta349_sta350_case_session import (
    _meta,
    _evaluate,
    _patch_runs,
    _start_session,
    _with_cost,
)

client = TestClient(app)


@pytest.fixture(autouse=True)
def _clear_live_runs():
    from app import reasoning_service

    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()
    yield
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()


def test_case_session_run_rejects_non_positive_cost_limit(tmp_path, monkeypatch):
    session = _start_session(tmp_path)
    bad = client.post(
        f"/api/case-sessions/{session.id}/run",
        json={"cost_limit_usd": 0},
    )
    assert bad.status_code == 200


def test_case_session_run_honors_cost_limit_usd_before_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    fixture = beats_window_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=list(fixture.beats or [])))
    _patch_runs(monkeypatch, tmp_path)
    lead = ScriptedChatModel(responses=_with_cost(_inspect_script(30), CALL_USD))
    monkeypatch.setattr("app.reasoning_service.LLM_FACTORY", lambda: lead)
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)

    session = _start_session(tmp_path)
    session.request_run(cost_limit_usd=0.10)
    run_id = session.reasoning_run_id
    assert run_id
    run_dir = _run_dir_for_id(str(run_id))
    assert load_run_scope(run_dir).get("cost_limit_usd") == 0.10
    paid_calls, paid_usd = _paid_call_count(run_dir)
    assert paid_calls <= 3
    assert paid_usd < 0.10 + CALL_USD + 1e-9
    assert paid_usd < 2.0

    state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        report = state.read().payload(REPORT_STORE)
        assert report.get("fallback_reason") == "cost limit reached"
        assert report_is_submitted(report) is False
        assert (run_dir / REPORT_JSON_FILENAME).is_file()
    finally:
        discard_reasoning_run_state(run_dir)

    status = client.get(f"/api/reasoning/runs/{run_id}")
    assert status.status_code == 200
    assert status.json().get("stop_reason") == "cost limit reached"
