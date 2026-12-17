"""STA-182 / U7: run button enable rules, click-time scope, no auto live runs."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from symptom_detection.analysis_window import ANALYSIS_WINDOW_SECONDS, samples_for_seconds
from app.case_session import CaseSession, events_since, start_case_session
from app.live_session import clear_sessions, set_live_root, start_device_session
from reasoning.run_scope import (
    analysed_end_sample,
    analysed_has_gaps,
    live_run_ready,
    load_run_scope,
    ranges_from_payload,
    recorded_run_ready,
    sample_in_ranges,
    scoped_ranges,
)
from reasoning.run_state import CASE_STORE, discard_reasoning_run_state, peek_reasoning_run_state


def _meta(_session: CaseSession) -> dict:
    return {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]}


def _evaluate(session: CaseSession) -> dict:
    marker = session.patient_values.get("_marker", "first")
    return {
        "candidates": [
            {
                "id": "acute_myocardial_infarction",
                "math_status": "present",
                "marker": marker,
            }
        ]
    }


def _patch_runs(monkeypatch, tmp_path: Path) -> Path:
    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    return root


def _start(tmp_path: Path, **kwargs) -> CaseSession:
    defaults = dict(
        patient_id="p1",
        signal_id="uploaded:demo/case",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        synchronous=True,
    )
    defaults.update(kwargs)
    return start_case_session(**defaults)


def test_recorded_and_live_enable_rules():
    assert recorded_run_ready(delineation_done=True, math_done=True, reasoning_running=False)
    assert not recorded_run_ready(delineation_done=True, math_done=False, reasoning_running=False)
    assert not recorded_run_ready(delineation_done=True, math_done=True, reasoning_running=True)
    fs = 100
    needed = samples_for_seconds(ANALYSIS_WINDOW_SECONDS, fs)
    assert live_run_ready(
        covered_ranges=[(0, needed)],
        sampling_rate=fs,
        last_run_end_sample=None,
        reasoning_running=False,
    )
    assert not live_run_ready(
        covered_ranges=[(0, 40), (70, 100)],
        sampling_rate=fs,
        last_run_end_sample=None,
        reasoning_running=False,
    )
    assert analysed_has_gaps([(0, 40), (70, 100)])
    assert analysed_has_gaps([])
    assert analysed_has_gaps([(5, 40)])
    assert analysed_has_gaps([(0, 0)])
    assert analysed_has_gaps([(1, 40)])
    assert not analysed_has_gaps([(0, 40), (40, 100)])
    assert analysed_end_sample([]) == 0
    assert analysed_end_sample([(0, 10), (4, 25)]) == 25
    assert ranges_from_payload([{"start_sample": 0, "end_sample": 10}, {"start": 8, "end": 20}]) == [(0, 20)]
    assert ranges_from_payload([[0, 5], "skip", {"start_sample": "x", "end_sample": 9}]) == [(0, 5)]
    assert sample_in_ranges(3, [(0, 5)]) is True
    assert sample_in_ranges(0, [(0, 5)]) is True
    assert sample_in_ranges(5, [(0, 5)]) is False
    assert sample_in_ranges(None, [(0, 5)]) is False
    from reasoning.run_scope import union_slot_range

    assert union_slot_range([]) == "0-0"
    assert union_slot_range([(2, 8), (0, 4)]) == "0-8"
    assert not live_run_ready(
        covered_ranges=[(0, needed)],
        sampling_rate=fs,
        last_run_end_sample=needed,
        reasoning_running=False,
    )
    assert live_run_ready(
        covered_ranges=[(0, needed * 2)],
        sampling_rate=fs,
        last_run_end_sample=needed,
        reasoning_running=False,
    )


def test_case_session_run_freezes_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_runs(monkeypatch, tmp_path)

    def delineate_fn(_session):
        yield {"start_sample": 0, "end_sample": 200}

    session = _start(tmp_path, delineate_fn=delineate_fn)
    assert session.stages["reasoning"]["state"] == "queued"
    before = deepcopy(session.case)
    state = session.request_run()
    assert state["run_ready"] is False
    assert session.stages["reasoning"]["state"] == "running"
    events = events_since(session.id, since=0)
    assert any(row["stage"] == "reasoning" and row["state"] == "running" for row in events)
    run_id = session.reasoning_run_id
    assert run_id
    from app.reasoning_service import _run_dir_for_id

    run_dir = _run_dir_for_id(run_id)
    scope = load_run_scope(run_dir)
    assert scope["covered_ranges"] == [{"start_sample": 0, "end_sample": 200}]
    loaded = peek_reasoning_run_state(run_dir)
    if loaded is None:
        from reasoning.run_state import ReasoningRunState

        loaded = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    session.patient_values["_marker"] = "later"
    session._refresh_math()
    assert (session.case or {}).get("candidates")[0]["marker"] == "later"
    run_case = loaded.read().payload(CASE_STORE)
    assert run_case.get("candidates")[0]["marker"] == (before or {}).get("candidates")[0]["marker"]
    assert scoped_ranges(loaded) == [(0, 200)]
    discard_reasoning_run_state(run_dir)

    client = TestClient(__import__("app.main", fromlist=["app"]).app)
    again = client.post(f"/api/case-sessions/{session.id}/run")
    assert again.status_code == 409


def test_live_session_does_not_auto_run(tmp_path, monkeypatch):
    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod
    from symptom_detection.delineation_cache import clear_cache

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "rules")
    clear_cache()
    set_live_root(tmp_path / "live")
    clear_sessions()
    calls: list[dict] = []
    try:
        session = start_device_session(
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": [{"name": "kept"}]},
            reasoning_runner=lambda request: calls.append(request) or {"tokens": 1},
            reasoning_auto=False,
            root=tmp_path / "live",
        )
        session.ingest(np.ones((1, 50), dtype=np.float32))
        assert session.wait_idle()
        assert calls == []
        assert session.public_state()["reasoning_auto"] is False
        session.request_reasoning()
        assert len(calls) == 1
        with pytest.raises(HTTPException) as err:
            session.request_reasoning()
        assert err.value.status_code == 409
    finally:
        clear_sessions()
        set_live_root(None)
