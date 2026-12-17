"""STA-352: headless case-session CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.case_session import clear_case_sessions, start_case_session
from app.reasoning_service import _execute_run, _run_dir_for_id
from ecgpipeline import cli
from reasoning.case_builder import MATH_STATUS_PRESENT
from reasoning.harness import ScriptedChatModel, beats_window_fixture
from reasoning.run_scope import load_run_scope
from tests.reasoning.test_api_dry_run import _inputs_from_fixture, _patch_window
from tests.reasoning.test_sta309_cost_limit import CALL_USD, _inspect_script, _paid_call_count
from tests.viewer.test_sta349_sta350_case_session import _patch_runs, _with_cost


@pytest.fixture(autouse=True)
def _clear_sessions_and_runs():
    from app import reasoning_service

    clear_case_sessions()
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()
    yield
    clear_case_sessions()
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()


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


def _start(tmp_path: Path, **kwargs):
    defaults = dict(
        patient_id="p1",
        signal_id="uploaded:demo/beats",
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


def test_case_cli_status_and_review_show(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    session = _start(tmp_path)
    assert cli.main(["case", "status", session.id, "--json"]) == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["id"] == session.id

    review = cli.main(["case", "review", "show", session.id, "--json"])
    assert review == 0
    review_payload = json.loads(capsys.readouterr().out)
    assert isinstance(review_payload, dict)


def test_case_cli_review_accept_calls_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    session = _start(tmp_path)
    calls: list[list[dict[str, object]]] = []

    def fake_accept(self, picks=None):
        calls.append(list(picks or []))
        return self.public_state()

    monkeypatch.setattr("app.case_session.CaseSession.accept_mapping_review", fake_accept)
    picks_file = tmp_path / "picks.json"
    picks_file.write_text('[{"kind": "node", "node_name": "has_diabetes", "value": true}]\n', encoding="utf-8")
    assert cli.main(["case", "review", "accept", session.id, "--picks", str(picks_file), "--json"]) == 0
    assert calls
    capsys.readouterr()


def test_case_cli_run_all_with_cost_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from app.case_session import start_case_session as real_start_case_session

    def patched_start(**kwargs):
        kwargs.setdefault("load_signal_fn", _meta)
        kwargs.setdefault("evaluate_fn", _evaluate)
        kwargs.setdefault("assign_fn", lambda _s: {"assignments": []})

        def delineate_fn(_session):
            yield {"start_sample": 0, "end_sample": 200}

        kwargs.setdefault("delineate_fn", delineate_fn)
        kwargs["graph_root"] = tmp_path
        kwargs["signal_root"] = tmp_path
        kwargs["uploaded_root"] = tmp_path
        return real_start_case_session(**kwargs)

    monkeypatch.setattr("app.case_session.start_case_session", patched_start)

    fixture = beats_window_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=list(fixture.beats or [])))
    _patch_runs(monkeypatch, tmp_path)
    lead = ScriptedChatModel(responses=_with_cost(_inspect_script(30), CALL_USD))
    monkeypatch.setattr("app.reasoning_service.LLM_FACTORY", lambda: lead)
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)

    picks_file = tmp_path / "picks.json"
    picks_file.write_text("[]\n", encoding="utf-8")
    code = cli.main(
        [
            "case",
            "run-all",
            "--patient",
            "p1",
            "--signal",
            "uploaded:demo/beats",
            "--kb",
            "demo/beats_window.graphml",
            "--picks",
            str(picks_file),
            "--agent",
            "V8",
            "--cost-limit",
            "0.10",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    run_id = str(payload.get("reasoning_run_id") or "")
    assert run_id
    run_dir = _run_dir_for_id(run_id)
    assert load_run_scope(run_dir).get("cost_limit_usd") == 0.10
    paid_calls, paid_usd = _paid_call_count(run_dir)
    assert paid_usd < 0.10 + CALL_USD + 1e-9
    assert paid_usd < 2.0
    assert payload.get("stop_reason") == "cost limit reached"
    assert payload.get("report", {}).get("report_path")
