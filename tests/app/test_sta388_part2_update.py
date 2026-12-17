"""STA-388 part 2: two-phase report update through the real session wiring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException

from app.case_session import _SESSIONS
from tests.reasoning.test_sta369_blockers import (
    RaisingModel,
    ReplayModel,
    SpyReplayModel,
    _isolate,
    _ledger_rows,
    _patient_e_artifact,
    _seed_chain,
    _session,
)


def _tree(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    found: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            found[str(path.relative_to(root))] = path.read_bytes()
    return found


def _ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from reasoning.run_scope import save_run_scope

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0})
    session = _session(tmp_path, state, artifact)
    session.save_patient_draft({"age": "71"})
    return session, state


RUN_AGENT = "V10"


def _plant_entry(session, **fields: Any):
    """Save a reasoning-cache entry under the run's agent and the session's strategy."""
    from app.reasoning_cache import (
        get_reasoning_cache,
        reasoning_cache_identity,
        run_key_from_graph_path,
        save_reasoning_cache,
    )

    strategy = reasoning_cache_identity(RUN_AGENT, str(session.strategy or "") or None)[1]
    entry = get_reasoning_cache(session.signal_id, session.graph_path, 0.0, None, strategy, RUN_AGENT)
    for name, value in fields.items():
        setattr(entry, name, value)
    entry.graph_path = session.graph_path
    entry.signal_id = session.signal_id
    save_reasoning_cache(session.signal_id, run_key_from_graph_path(session.graph_path), entry)
    return entry


def _load_entry(session):
    from app.reasoning_cache import load_exact_entry, reasoning_cache_identity

    strategy = reasoning_cache_identity(RUN_AGENT, str(session.strategy or "") or None)[1]
    return load_exact_entry(session.signal_id, session.graph_path, agent_version=RUN_AGENT, strategy=strategy)


def _guarded(session) -> dict[str, Any]:
    case = session.case if isinstance(session.case, dict) else None
    return {
        "patient_values": dict(session.patient_values),
        "value_provenance": dict(session.value_provenance),
        "labs": list(session.labs),
        "value_drafts": dict(session.value_drafts),
        "lab_drafts": list(session.lab_drafts),
        "case": json.dumps(case, sort_keys=True, default=str) if case is not None else None,
        "review_edits": list((case or {}).get("review_edits") or []) if case else [],
        "evaluation": json.dumps(session._last_evaluation, sort_keys=True, default=str),
        "graph": id(session.graph),
        "out_of_date": bool(session.out_of_date),
        "out_of_date_changes": list(session.out_of_date_changes),
        "deferred_items": list(session.deferred_items),
    }


def _touching(session) -> None:
    def evaluate(current):
        case = dict(current.case or {})
        candidates = []
        for item in case.get("candidates") or []:
            row = dict(item)
            if row.get("id") == "type_4b_mi":
                row["active_ordinals"] = [1]
            candidates.append(row)
        case["candidates"] = candidates
        return case

    session.evaluate_fn = evaluate


def test_update_patches_the_report_and_closes_touched_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.signal_service import annotate_reasoning_log
    from app.values_snapshots import REASON_MATH_CHANGED, corrections_switch_state
    from reasoning.run_state import LEDGER_ROWS_KEY, LEDGER_STORE, REPORT_STORE, _REGISTRY

    cache = tmp_path / "cache"
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", cache)
    session, state = _ready(tmp_path, monkeypatch)
    _touching(session)
    pid_before = (state.run_dir / "reasoning.pid").read_bytes()
    before_rows = dict((state.read().payload(LEDGER_STORE) or {}).get(LEDGER_ROWS_KEY) or {})
    untouched = json.dumps(before_rows["type_4a_mi"], sort_keys=True)
    registry = set(_REGISTRY)
    _plant_entry(
        session,
        math_values={"math_run_id": "before", "visualization": [{"id": "type_4b_mi"}]},
        corrected_values={"math_run_id": "before", "visualization": [{"id": "type_4b_mi"}]},
        log={"note": "kept"},
    )
    from dataclasses import asdict

    cache_before = asdict(_load_entry(session))
    try:
        result = session.update_report(ReplayModel())
        report = state.read().payload(REPORT_STORE)
        sections = report.get("sections") or {}
        # Findings is derived from present rows (STA-475); none are present here.
        assert "findings" not in sections
        assert sections["conclusion"]["patched"] is True
        rows = (state.read().payload(LEDGER_STORE) or {}).get(LEDGER_ROWS_KEY) or {}
        touched = rows["type_4b_mi"]
        assert touched["status"] == "undetermined"
        assert touched["reason"] == "values changed; start a new run to re-decide"
        assert touched["previous"]["status"] == "undetermined"
        assert json.dumps(rows["type_4a_mi"], sort_keys=True) == untouched
        overlay = report.get("overlay") or {}
        assert "type_4b_mi" not in (overlay.get("order") or [])
        assert "type_4b_mi" not in (overlay.get("diagnoses") or {})
        markdown = (state.run_dir / "report.md").read_text(encoding="utf-8")
        assert "Values updated after this report" in markdown
        assert len(_ledger_rows(state.run_dir)) == 1
        assert result["patch"]["usage"]["usd"] == pytest.approx(0.01)
        assert (state.run_dir / "reasoning.pid").read_bytes() == pid_before
        assert set(_REGISTRY) == registry
        entry = _load_entry(session)
        assert entry is not None
        after = asdict(entry)
        assert after["math_values"]["math_run_id"] != cache_before["math_values"]["math_run_id"]
        after["math_values"]["math_run_id"] = cache_before["math_values"]["math_run_id"]
        assert after == cache_before
        available, reason = corrections_switch_state(entry)
        assert available is False
        assert reason == REASON_MATH_CHANGED
        shown = annotate_reasoning_log(entry, corrections_available=available, reason=reason)
        assert shown["current"] is False
    finally:
        _SESSIONS.pop(session.id, None)


def test_phase1_refusals_write_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.tree_delete import write_delete_marker
    from reasoning.run_state import REPORT_STORE

    session, state = _ready(tmp_path, monkeypatch)
    SpyReplayModel.invocations = 0
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "kept.json").write_text("same", encoding="utf-8")
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", cache)

    def refused(mutate) -> None:
        before_run = _tree(state.run_dir)
        before_cache = _tree(cache)
        before_session = _guarded(session)
        mutate()
        with pytest.raises(HTTPException) as caught:
            session.update_report(SpyReplayModel())
        assert caught.value.status_code == 409
        assert _tree(state.run_dir) == before_run
        assert _tree(cache) == before_cache
        assert _guarded(session) == before_session
        assert SpyReplayModel.invocations == 0

    refused(lambda: setattr(session, "status", "stopped"))
    session.status = "running"
    refused(lambda: setattr(session, "_update_in_progress", True))
    session._update_in_progress = False
    session.stages["mapping"] = {"state": "running"}
    refused(lambda: None)
    session.stages["mapping"] = {"state": "queued"}
    session._math_lock.acquire()
    try:
        refused(lambda: None)
    finally:
        session._math_lock.release()
    __import__("shutil").rmtree(state.run_dir)
    # STA-428: a run that is gone on positive evidence is not a refusal. The values are applied
    # for free (no model call) and the link is dropped in the same commit.
    before_cache = _tree(cache)
    result = session.update_report(SpyReplayModel())
    assert result["run_deleted"] is True
    assert result["model_calls"] == 0
    assert not state.run_dir.exists()
    assert session.reasoning_run_id is None
    assert session.patient_values.get("age") == 71
    assert _tree(cache) == before_cache
    assert SpyReplayModel.invocations == 0
    _SESSIONS.pop(session.id, None)


def test_marked_running_unsubmitted_and_stale_export_refuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.reasoning_service import _RUNS
    from app.tree_delete import write_delete_marker
    from reasoning.run_state import REPORT_STORE
    from symptom_detection.cache_input_versions import InputSnapshot, bound_job

    session, state = _ready(tmp_path, monkeypatch)
    SpyReplayModel.invocations = 0
    cache = tmp_path / "cache-refusals"
    cache.mkdir()
    (cache / "kept.json").write_text("same", encoding="utf-8")
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", cache)
    before = _tree(state.run_dir)
    before_cache = _tree(cache)
    write_delete_marker(state.run_dir.parent, state.run_dir)
    # A delete marker is positive evidence too: free apply, link dropped, 0 calls (STA-428 D9).
    marked_result = session.update_report(SpyReplayModel())
    assert marked_result["run_deleted"] is True and marked_result["model_calls"] == 0
    assert session.reasoning_run_id is None
    assert _tree(state.run_dir) == before
    assert _tree(cache) == before_cache
    # Put the link back and the draft back so the refusals below still run.
    session._commit_session_change({"reasoning_run_id": str(state.run_dir)}, bump=False)
    session.save_patient_draft({"age": "72"})

    for path in (state.run_dir.parent / ".deleting").glob("*.json"):
        path.unlink()
    original_continuation = (state.run_dir / "continuation.json").read_bytes()
    (state.run_dir / "continuation.json").write_text(
        '{"status": "running", "agent_name": "V10"}\n', encoding="utf-8"
    )
    _RUNS[state.run_dir.name] = {"status": "running"}
    before_running = _tree(state.run_dir)
    before_running_cache = _tree(cache)
    before_running_session = _guarded(session)
    with pytest.raises(HTTPException) as running:
        session.update_report(SpyReplayModel())
    assert running.value.detail == "run is running"
    assert _tree(state.run_dir) == before_running
    assert _tree(cache) == before_running_cache
    assert _guarded(session) == before_running_session
    _RUNS.pop(state.run_dir.name, None)
    (state.run_dir / "continuation.json").write_bytes(original_continuation)

    _RUNS["another-run"] = {"status": "running"}
    try:
        session.update_report(ReplayModel())
    finally:
        _RUNS.pop("another-run", None)
    assert SpyReplayModel.invocations == 0

    report = dict(state.read().payload(REPORT_STORE) or {})
    report["submitted"] = False
    with state.write("unsubmit") as tx:
        tx.replace(REPORT_STORE, report)
    from reasoning.run_scope import save_run_scope

    fresh_artifact = _patient_e_artifact(tmp_path)
    fresh_state = _seed_chain(tmp_path / "second", fresh_artifact)
    save_run_scope(fresh_state.run_dir, {"cost_limit_usd": 2.0})
    fresh = _session(tmp_path, fresh_state, fresh_artifact)
    # Same case as ``session``: the second window starts from the file the first one wrote.
    fresh._restore_typed()
    fresh.save_patient_draft({"age": "71"})
    stored = dict(fresh_state.read().payload(REPORT_STORE) or {})
    stored["submitted"] = False
    with fresh_state.write("unsubmit") as tx:
        tx.replace(REPORT_STORE, stored)
    before_unsubmitted = _tree(fresh_state.run_dir)
    before_unsubmitted_cache = _tree(cache)
    before_unsubmitted_session = _guarded(fresh)
    with pytest.raises(HTTPException) as unsubmitted:
        fresh.update_report(SpyReplayModel())
    assert unsubmitted.value.detail == "report is not submitted"
    assert _tree(fresh_state.run_dir) == before_unsubmitted
    assert _tree(cache) == before_unsubmitted_cache
    assert _guarded(fresh) == before_unsubmitted_session
    _SESSIONS.pop(session.id, None)
    _SESSIONS.pop(fresh.id, None)

    again_state = _seed_chain(tmp_path / "third", fresh_artifact)
    save_run_scope(again_state.run_dir, {"cost_limit_usd": 2.0})
    again = _session(tmp_path, again_state, fresh_artifact)
    again._restore_typed()
    again.save_patient_draft({"age": "71"})
    snapshot = InputSnapshot(
        versions={"kb_hash": "stale-hash"},
        cache_inputs=frozenset({"kb_hash"}),
        patient_id=again.patient_id,
        signal_id=again.signal_id,
        graph_path=again.graph_path,
        kb_generation=0,
        kb_hash="stale-hash",
        kind="case",
        run_id="job",
    )
    before_again = _tree(again_state.run_dir)
    before_again_cache = _tree(cache)
    before_again_session = _guarded(again)
    with bound_job(snapshot):
        with pytest.raises(HTTPException) as stale:
            again.update_report(SpyReplayModel())
    assert stale.value.detail == "export inputs are stale"
    assert _tree(again_state.run_dir) == before_again
    assert _tree(cache) == before_again_cache
    assert _guarded(again) == before_again_session
    assert SpyReplayModel.invocations == 0
    _SESSIONS.pop(again.id, None)


def test_failures_before_the_commit_keep_the_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from reasoning.checks import CheckIssue

    session, state = _ready(tmp_path, monkeypatch)
    before = _tree(state.run_dir)
    drafts = dict(session.value_drafts)
    values = dict(session.patient_values)
    with pytest.raises(RuntimeError):
        session.update_report(RaisingModel())
    assert session.value_drafts == drafts
    assert session.patient_values == values
    assert _tree(state.run_dir) == before

    def blocking(**_kwargs):
        return [CheckIssue("rows", "type_4b_mi is still open", field="ledger")], {}, {}

    monkeypatch.setattr("reasoning.checks.submit_check_issues", blocking)
    with pytest.raises(HTTPException) as failed:
        session.update_report(ReplayModel())
    assert failed.value.status_code == 422
    assert session.value_drafts == drafts

    def delete_during(*_args, **_kwargs):
        __import__("shutil").rmtree(state.run_dir)
        return {
            "slots": {},
            "conclusion": "Conclusion.",
            "next_steps": {},
            "touched": [],
            "usage": {"usd": 0.01},
        }

    monkeypatch.setattr("reasoning.checks.submit_check_issues", lambda **_kwargs: ([], {}, {}))
    monkeypatch.setattr("reasoning.report_patch.draft_report_patch", delete_during)
    gone = session.update_report(ReplayModel())
    # The run was deleted during the paid call: the patch is dropped, the values are applied once.
    assert gone["run_deleted"] is True and gone["model_calls"] == 1 and gone["patch"] == {}
    assert not state.run_dir.exists()
    assert session.reasoning_run_id is None
    assert session.value_drafts == {}
    _SESSIONS.pop(session.id, None)


def test_a_commit_during_the_call_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session, _state = _ready(tmp_path, monkeypatch)

    class During(ReplayModel):
        def invoke(self, messages):
            session._commit_session_change({"patient_values": {"mapped": True}})
            session.save_patient_draft({"age": "80"})
            return super().invoke(messages)

    with pytest.raises(HTTPException) as conflict:
        session.update_report(During())
    assert conflict.value.detail == "changed, retry"
    assert session.patient_values == {"mapped": True}
    assert session.value_drafts.get("age") == 80
    _SESSIONS.pop(session.id, None)


def test_commit_order_is_check_then_run_then_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session, state = _ready(tmp_path, monkeypatch)
    session._commit_trace = []
    session.update_report(ReplayModel())
    assert [item["step"] for item in session._commit_trace] == ["check", "run-write", "session-fields"]
    assert all(item["session_lock"] for item in session._commit_trace)
    values = dict(session.patient_values)

    def boom(*_args, **_kwargs):
        raise RuntimeError("run write failed")

    monkeypatch.setattr("reasoning.live_rerun.close_touched_undetermined", boom)
    session.save_patient_draft({"age": "72"})
    session._commit_trace = []
    with pytest.raises(RuntimeError, match="run write failed"):
        session.update_report(ReplayModel())
    assert session.patient_values == values
    assert [item["step"] for item in session._commit_trace] == ["check"]
    assert state.run_dir.is_dir()
    _SESSIONS.pop(session.id, None)


def test_no_run_is_a_free_edit_and_spend_at_the_limit_blocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.reasoning.test_sta369_blockers import _seed_priced_row

    session, state = _ready(tmp_path, monkeypatch)
    SpyReplayModel.invocations = 0
    session.reasoning_run_id = None
    session.cost_limit_usd = 0
    result = session.update_report(SpyReplayModel())
    assert result["ran"] is True
    assert SpyReplayModel.invocations == 0
    assert session.patient_values.get("age") == 71
    assert _ledger_rows(state.run_dir) == []

    session.reasoning_run_id = str(state.run_dir)
    session.save_patient_draft({"age": "72"})
    _seed_priced_row(state.run_dir, 2.0)
    with pytest.raises(Exception):
        session.update_report(SpyReplayModel())
    assert SpyReplayModel.invocations == 0
    assert session.value_drafts.get("age") == 72
    _SESSIONS.pop(session.id, None)


def test_a_deleted_reasoning_run_is_not_recreated_by_a_cost_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.evaluation_cost import CostLimit, _write_usage, record_budget_manifest

    runs = tmp_path / "reasoning_runs"
    runs.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    folder = runs / "gone"
    folder.mkdir()
    __import__("shutil").rmtree(folder)
    assert _write_usage(usd=0.01, model="fake", run_path=folder) is None
    assert not folder.exists()
    record_budget_manifest(folder, limit=CostLimit(1.0, "recorded"))
    assert not folder.exists()

    job = tmp_path / "jobs" / "one"
    written = _write_usage(usd=0.02, model="fake", run_path=job)
    assert written is not None
    assert (job / "cost.jsonl").is_file()


def test_marker_during_the_call_leaves_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.tree_delete import write_delete_marker

    session, state = _ready(tmp_path, monkeypatch)
    _touching(session)
    before = _tree(state.run_dir)

    class Marked(ReplayModel):
        def invoke(self, messages):
            write_delete_marker(state.run_dir.parent, state.run_dir)
            return super().invoke(messages)

    try:
        result = session.update_report(Marked())
        assert result["run_deleted"] is True
        assert result["model_calls"] == 1
        assert result["patch"] == {}
        after = _tree(state.run_dir)
        changed = sorted(
            key for key in set(before) | set(after)
            if key != "cost.jsonl" and before.get(key) != after.get(key)
        )
        assert not changed, changed
        assert session.reasoning_run_id is None
        assert session.patient_values.get("age") in {"71", 71}
        assert session.value_drafts == {}
    finally:
        _SESSIONS.pop(session.id, None)


def test_continue_during_the_call_leaves_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.reasoning_service import _RUNS, _run_key_from_dir
    from graph_building.continuation import write_continuation

    session, state = _ready(tmp_path, monkeypatch)
    before = _tree(state.run_dir)
    before_session = _guarded(session)

    class Continued(ReplayModel):
        def invoke(self, messages):
            write_continuation(state.run_dir, status="running", agent_name="V9", note="Continued")
            _RUNS[_run_key_from_dir(state.run_dir)] = {"id": _run_key_from_dir(state.run_dir), "status": "running"}
            return super().invoke(messages)

    try:
        with pytest.raises(HTTPException) as caught:
            session.update_report(Continued())
        assert caught.value.status_code == 409
        assert caught.value.detail == "run is running"
        after = _tree(state.run_dir)
        changed = sorted(
            key for key in set(before) | set(after)
            if key not in {"cost.jsonl", "continuation.json"} and before.get(key) != after.get(key)
        )
        assert not changed, changed
        assert _guarded(session) == before_session
        assert session.value_drafts.get("age") == "71" or session.value_drafts.get("age") == 71
    finally:
        _RUNS.pop(_run_key_from_dir(state.run_dir), None)
        _SESSIONS.pop(session.id, None)


def test_skipped_export_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session, state = _ready(tmp_path, monkeypatch)
    before_session = _guarded(session)
    monkeypatch.setattr("reasoning.report_tools.export_report_artifacts", lambda *_args, **_kwargs: False)
    try:
        with pytest.raises(RuntimeError, match="export skipped"):
            session.update_report(ReplayModel())
        assert _guarded(session) == before_session
        assert state.run_dir.is_dir()
    finally:
        _SESSIONS.pop(session.id, None)


def test_ac1_over_http_uses_a_production_run_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    from fastapi.testclient import TestClient

    from app.main import app
    from app.reasoning_service import _run_key_from_dir
    from reasoning.run_state import LEDGER_ROWS_KEY, LEDGER_STORE, REPORT_STORE

    session, state = _ready(tmp_path, monkeypatch)
    session.evaluate_fn = None
    state.persist(label="http")
    import reasoning.paths as rp

    dest = rp.REASONING_RUNS_ROOT / "kb" / "uploaded" / "Demo_patient_E" / "ecg-run-http" / "V9"
    dest.parent.mkdir(parents=True)
    shutil.copytree(state.run_dir, dest)
    from reasoning.run_state import ReasoningRunState

    opened = ReasoningRunState.load(dest, register=True, acquire_lock=False, log_resume=False)
    session.reasoning_run_id = _run_key_from_dir(dest)
    assert session.evaluate_fn is None
    import networkx as nx

    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from tests.viewer.sta414_helpers import _isolate_caches, _write_recording

    _isolate_caches(tmp_path, monkeypatch)
    _write_recording(
        tmp_path,
        dataset="Demo_patient_E",
        name="ecg_2026-11-02_1144",
        fs=100,
        n_samples=400,
    )
    graph = nx.DiGraph()
    graph.add_node("age", type="Patient", datatype="number", subject_key="age")
    graph.add_node("age_band", type="Rule", formula="age >= 70")
    graph.add_node("type_4b_mi", type="Diagnosis", Name="Type 4b MI")
    graph.add_node("type_4a_mi", type="Diagnosis", Name="Type 4a MI")
    graph.add_edge("age", "age_band", relationship="triggers")
    graph.add_edge("age_band", "type_4b_mi", relationship="results_in")
    graph_file = tmp_path / "demo" / "Graph.graphml"
    graph_file.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, graph_file)
    session.graph = graph

    class _Delineator:
        def delineate(self, payload):
            beat = HeartbeatRecord(0, BeatBoundary(10, 20), {"II": {"R_peaks": 15}})
            return payload, [beat]

    monkeypatch.setattr("app.signal_service.get_delineator", lambda _strategy=None: (_Delineator(), "NeurokitDwt"))
    session.strategy = "NeurokitDwt"
    monkeypatch.setattr("app.analysis_job._AUTO_START", False)
    monkeypatch.setattr(
        "app.reasoning_service.llm_for_reasoning_run",
        lambda: (ReplayModel(), "replay"),
    )
    from app.config import settings
    from app.reasoning_cache import run_key_from_graph_path, save_reasoning_cache
    from app.signal_service import evaluate_signal_against_graph

    monkeypatch.setattr(settings, "graph_root", tmp_path)
    monkeypatch.setattr(settings, "signal_root", tmp_path)
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path)
    cache_dir = tmp_path / "viewer-cache"
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", cache_dir)
    evaluate_signal_against_graph(
        graph_relative_path=session.graph_path,
        signal_id=session.signal_id,
        graph_root=session.graph_root,
        signal_root=session.signal_root,
        uploaded_root=session.uploaded_root,
        delineation_strategy="NeurokitDwt",
        app_reasoning_cache=True,
    )
    cache_key = run_key_from_graph_path(session.graph_path)
    seeded = _load_entry(session)
    assert seeded is not None and seeded.math_values
    seeded.corrected_values = dict(seeded.math_values)
    seeded.log = {"note": "kept"}
    corrected = dict(seeded.corrected_values)
    save_reasoning_cache(session.signal_id, cache_key, seeded)
    cache_before = _tree(cache_dir)
    try:
        with TestClient(app) as client:
            response = client.post(f"/api/case-sessions/{session.id}/update-report")
            assert response.status_code == 200, response.text
            body = response.json()
            entry = _load_entry(session)
            assert entry is not None
            assert (entry.math_values or {}).get("math_run_id") != "before"
            assert entry.corrected_values == corrected
            assert (entry.log or {}).get("note") == "kept"
            assert set(_tree(cache_dir)) == set(cache_before)
            switched = client.post(
                "/api/signals/reason/applied",
                json={
                    "signal_id": session.signal_id,
                    "graph_path": session.graph_path,
                    "applied": "reasoning",
                    "delineation_strategy": "NeurokitDwt",
                },
            )
            evaluated = client.post(
                "/api/signals/evaluate",
                json={
                    "signal_id": session.signal_id,
                    "graph_path": session.graph_path,
                    "patient_values": {"age": 71},
                    "delineation_strategy": "NeurokitDwt",
                },
            )
        assert session.evaluate_fn is None
        assert str(session.patient_values.get("age")) == "71"
        changed = {row["node"]: row for row in session.out_of_date_changes}
        assert changed["age_band"]["before"] is None
        assert changed["age_band"]["after"]["satisfied"] is True
        assert "type_4b_mi" in body["touched"]
        stored = opened.read().payload(REPORT_STORE)
        sections = stored.get("sections") or {}
        assert "findings" not in sections, sections.get("findings")
        assert sections["conclusion"]["patched"] is True
        rows = (opened.read().payload(LEDGER_STORE) or {}).get(LEDGER_ROWS_KEY) or {}
        assert rows["type_4b_mi"]["status"] == "undetermined"
        assert rows["type_4b_mi"]["reason"] == "values changed; start a new run to re-decide"
        assert rows["type_4a_mi"].get("reason") is None
        assert "Values updated after this report" in (dest / "report.md").read_text(encoding="utf-8")
        assert len(_ledger_rows(dest)) == 1
        assert switched.status_code == 409, switched.text
        assert "Math changed after reasoning" in switched.text
        assert evaluated.status_code == 200, evaluated.text
        assert "Math changed after reasoning" in str(evaluated.json().get("corrections_unavailable_reason") or "")
        from ecgpipeline import cli

        session.save_patient_draft({"age": "80"})
        assert cli.main(["case", "update-report", session.id, "--json"]) == 0
        assert str(session.patient_values.get("age")) == "80"
        assert len(_ledger_rows(dest)) == 2
    finally:
        _SESSIONS.pop(session.id, None)


def test_failed_update_leaves_the_reasoning_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A raising model, a 422, and a 409 each leave the reasoning cache byte-identical."""
    import shutil

    from app.reasoning_service import _run_key_from_dir

    def one(label: str, model: Any, submit: Any = None, during: Any = None) -> None:
        root = tmp_path / label
        root.mkdir(parents=True, exist_ok=True)
        session, state = _ready(root, monkeypatch)
        session.evaluate_fn = None
        state.persist(label=label)
        import reasoning.paths as rp

        dest = rp.REASONING_RUNS_ROOT / "kb" / "uploaded" / "Demo_patient_E" / f"ecg-run-{label}" / "V9"
        dest.parent.mkdir(parents=True)
        shutil.copytree(state.run_dir, dest)
        session.reasoning_run_id = _run_key_from_dir(dest)
        import networkx as nx

        from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
        from tests.viewer.sta414_helpers import _isolate_caches, _write_recording

        _isolate_caches(tmp_path / label, monkeypatch)
        _write_recording(
            tmp_path / label,
            dataset="Demo_patient_E",
            name="ecg_2026-11-02_1144",
            fs=100,
            n_samples=400,
        )
        graph = nx.DiGraph()
        graph.add_node("age", type="Patient", datatype="number", subject_key="age")
        graph.add_node("age_band", type="Rule", formula="age >= 70")
        graph.add_node("type_4b_mi", type="Diagnosis", Name="Type 4b MI")
        graph.add_edge("age_band", "type_4b_mi", relationship="results_in")
        graph_file = (tmp_path / label) / "demo" / "Graph.graphml"
        graph_file.parent.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(graph, graph_file)
        session.graph = graph

        class _Delineator:
            def delineate(self, payload):
                beat = HeartbeatRecord(0, BeatBoundary(10, 20), {"II": {"R_peaks": 15}})
                return payload, [beat]

        monkeypatch.setattr("app.signal_service.get_delineator", lambda _strategy=None: (_Delineator(), "NeurokitDwt"))
        session.strategy = "NeurokitDwt"
        monkeypatch.setattr("app.analysis_job._AUTO_START", False)
        cache_dir = tmp_path / label / "viewer-cache"
        monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", cache_dir)
        _plant_entry(
            session,
            math_values={"math_run_id": "before", "visualization": [{"id": "type_4b_mi"}]},
            corrected_values={"math_run_id": "before", "visualization": [{"id": "type_4b_mi"}]},
            log={"note": "kept"},
        )
        if submit is not None:
            monkeypatch.setattr("reasoning.report_tools.submit_report", submit)
        from app.reasoning_cache import clear_reasoning_cache
        from app.values_snapshots import corrections_switch_state

        clear_reasoning_cache()
        before_entry = _load_entry(session)
        before_switch = corrections_switch_state(before_entry)
        assert before_switch == (True, "")
        before = _tree(cache_dir)
        try:
            with pytest.raises((HTTPException, RuntimeError)):
                session.update_report(model() if during is None else during(dest))
            clear_reasoning_cache()
            assert _tree(cache_dir) == before, label
            assert corrections_switch_state(_load_entry(session)) == before_switch
            assert session.patient_values.get("age") in (None, "")
            assert session.value_drafts.get("age") in {"71", 71}
        finally:
            _SESSIONS.pop(session.id, None)

    one("raise", RaisingModel)
    one("submit", ReplayModel, submit=lambda *_args, **_kwargs: json.dumps({"error": "refused by the real submit"}))

    # A delete marker during the call is no longer a failure (STA-428): it is a free apply
    # (see test_marker_during_the_call_leaves_the_run).


def test_submit_error_and_non_json_are_422(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session, _state = _ready(tmp_path, monkeypatch)
    _touching(session)
    monkeypatch.setattr(
        "reasoning.report_tools.submit_report",
        lambda *_args, **_kwargs: json.dumps({"error": "refused by the real submit"}),
    )
    try:
        with pytest.raises(HTTPException) as caught:
            session.update_report(ReplayModel())
        assert caught.value.status_code == 422
        assert caught.value.detail == "refused by the real submit"
    finally:
        _SESSIONS.pop(session.id, None)

    text_root = tmp_path / "text"
    text_root.mkdir()
    session, _state = _ready(text_root, monkeypatch)
    _touching(session)
    monkeypatch.setattr(
        "reasoning.report_tools.submit_report",
        lambda *_args, **_kwargs: "not a report",
    )
    try:
        with pytest.raises(HTTPException) as caught:
            session.update_report(ReplayModel())
        assert caught.value.status_code == 422
        assert caught.value.detail == "not a report"
    finally:
        _SESSIONS.pop(session.id, None)


def test_update_prompt_describes_patient_values_in_words(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import AIMessage
    from reasoning.run_state import REPORT_STORE

    def answer(root: Path, findings: str):
        root.mkdir()
        session, state = _ready(root, monkeypatch)
        _touching(session)
        seen: dict[str, str] = {}

        class Typed(ReplayModel):
            def invoke(self, messages):
                seen["prompt"] = str(getattr(messages[-1], "content", messages[-1]))
                return AIMessage(
                    content=json.dumps(
                        {"slots": {}, "conclusion": findings, "next_steps": {}}
                    ),
                    response_metadata={
                        "token_usage": {"prompt_tokens": 4, "completion_tokens": 2, "cost": 0.01}
                    },
                )

        before = {key: value for key, value in _tree(state.run_dir).items() if key != "cost.jsonl"}
        try:
            try:
                session.update_report(Typed())
            except HTTPException as exc:
                return session, state, seen, before, exc
            return session, state, seen, before, None
        finally:
            _SESSIONS.pop(session.id, None)

    _session, state, seen, _before, failed = answer(
        tmp_path / "words",
        "The patient's age now meets the age band.",
    )
    prompt = seen["prompt"]
    assert "Do not restate a changed patient value or lab as a number." in prompt
    assert "Describe the change in words." in prompt
    assert "Values updated after this report" in prompt
    assert "{{value}} tokens are only for ECG features already in the case." in prompt
    assert "qrs_duration" not in prompt
    assert failed is None
    sections = (state.read().payload(REPORT_STORE).get("sections") or {})
    # The model writes the Conclusion and slots only; code owns Findings (STA-475).
    assert sections["conclusion"]["patched"] is True
    assert "age now meets the age band" in sections["conclusion"]["markdown"]

    session, state, _seen, before, failed = answer(tmp_path / "literal", "The patient is now 71.")
    assert failed is not None
    assert failed.status_code == 422
    assert "71" in str(failed.detail)
    after = {key: value for key, value in _tree(state.run_dir).items() if key != "cost.jsonl"}
    assert after == before
    assert str(session.patient_values.get("age") or "") != "71"


def test_reasoning_log_is_not_current_when_corrections_do_not_apply() -> None:
    from app.reasoning_cache import ReasoningCacheEntry
    from app.signal_service import annotate_reasoning_log
    from app.values_snapshots import REASON_MATH_CHANGED

    entry = ReasoningCacheEntry(log={"note": "kept"}, math_values={"math_run_id": "new"})
    shown = annotate_reasoning_log(entry, corrections_available=False, reason=REASON_MATH_CHANGED)
    assert shown["current"] is False
    assert shown["corrections_unavailable_reason"] == REASON_MATH_CHANGED
    assert shown["note"] == "kept"


def test_no_recorded_agent_is_a_phase1_refusal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """STA-423 D3 in the two-phase update: a run with no agent writes nothing and spends nothing."""
    from app.case_session import REPORT_UPDATE_NO_AGENT_DETAIL

    session, state = _ready(tmp_path, monkeypatch)
    SpyReplayModel.invocations = 0
    cache = tmp_path / "cache-no-agent"
    cache.mkdir()
    (cache / "kept.json").write_text("same", encoding="utf-8")
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", cache)
    continuation = state.run_dir / "continuation.json"
    stored = json.loads(continuation.read_text(encoding="utf-8"))
    stored.pop("agent_name", None)
    continuation.write_text(json.dumps(stored), encoding="utf-8")

    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the refusal must come before the budget and the edit")

    monkeypatch.setattr("app.evaluation_cost.job_budget", _forbidden)
    monkeypatch.setattr("app.evaluation_cost.note_open_budget", _forbidden)
    monkeypatch.setattr(type(session), "apply_patient_edit", _forbidden)
    before_run = _tree(state.run_dir)
    before_cache = _tree(cache)
    before_session = _guarded(session)
    try:
        with pytest.raises(HTTPException) as refused:
            session.update_report(SpyReplayModel())
        assert refused.value.status_code == 409
        assert refused.value.detail == REPORT_UPDATE_NO_AGENT_DETAIL
        assert SpyReplayModel.invocations == 0
        assert _tree(state.run_dir) == before_run
        assert _tree(cache) == before_cache
        assert _guarded(session) == before_session
        assert session.value_drafts.get("age") in {"71", 71}
        assert session._update_in_progress is False
    finally:
        _SESSIONS.pop(session.id, None)
