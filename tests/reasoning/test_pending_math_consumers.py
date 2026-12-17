"""STA-174: pending math_status is not decided; consumers show missing fields."""

from __future__ import annotations

from pathlib import Path

from reasoning.case_builder import MATH_STATUS_PENDING, missing_patient_for_math
from reasoning.case_reads import attach_case_reads
from reasoning.ledger_view import render_ledger_view
from reasoning.report_render import build_ledger_fallback_markdown
from reasoning.report_wiki import recorded_diagnosis_status
from reasoning.rerun import diff_math_nodes, math_snapshot
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.worker_return import worker_result_is_changed_or_uncertain
from reasoning.workers import _linked_context
from tests.reasoning.test_case_builder import _beats, pending_ami_case


def test_ledger_view_pending_shows_missing_fields():
    _graph, _visualization, case = pending_ami_case()
    text = render_ledger_view(
        {"rows": {"acute_myocardial_infarction": {"status": "open"}}},
        case,
    )
    assert "math=pending" in text
    assert "troponin" in text


def test_report_render_pending_is_not_decided():
    _graph, _visualization, case = pending_ami_case()
    _findings, conclusion = build_ledger_fallback_markdown(
        case=case,
        ledger={"rows": {"acute_myocardial_infarction": {"status": "open"}}},
        fallback_reason="no_tool_calls",
    )
    assert "math=pending" in conclusion
    assert "troponin" in conclusion


def test_workers_linked_context_passes_pending(tmp_path: Path):
    graph, visualization, case = pending_ami_case()
    attached = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels={"patient_values": {}},
    )
    graph.add_node("other_dx", type="Diagnosis")
    graph.add_edge("acute_myocardial_infarction", "other_dx", relationship="related")
    state = ReasoningRunState.load(tmp_path / "pending-linked")
    try:
        with state.write("case") as tx:
            tx.replace(CASE_STORE, attached)
        rows = _linked_context(
            state,
            "other_dx",
            graph=graph,
            prior_results={},
        )
        # If the graph has no linked-diagnosis helper hit, still freeze pending on the case.
        pending = attached["candidates"][0]["math_status"]
        assert pending == MATH_STATUS_PENDING
        if rows:
            assert any(row.get("math_status") == MATH_STATUS_PENDING for row in rows)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_worker_return_treats_pending_as_not_decided(tmp_path: Path):
    _graph, _visualization, case = pending_ami_case()
    state = ReasoningRunState.load(tmp_path / "pending-worker")
    try:
        with state.write("case") as tx:
            tx.replace(CASE_STORE, case)
        assert worker_result_is_changed_or_uncertain(
            state,
            "acute_myocardial_infarction",
            {"verdict": "present"},
        )
        assert worker_result_is_changed_or_uncertain(
            state,
            "acute_myocardial_infarction",
            {"verdict": "absent"},
        )
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_case_reads_and_snapshot_keep_pending():
    graph, visualization, case = pending_ami_case()
    attached = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels={"patient_values": {}},
    )
    dx = "acute_myocardial_infarction"
    frozen = attached["reads"]["diagnoses"][dx]
    assert frozen["math_status"] == MATH_STATUS_PENDING
    assert missing_patient_for_math(attached, dx)
    snap = math_snapshot(attached)
    assert snap[dx]["math_status"] == MATH_STATUS_PENDING
    present = dict(snap)
    present[dx] = {"math_status": "present", "active_ordinals": []}
    changed = diff_math_nodes(snap, present)
    assert any(row["node"] == dx for row in changed)


def test_report_wiki_pending_status_is_explicit():
    before, after = recorded_diagnosis_status(
        {"by": "acute_myocardial_infarction"},
        {
            "changed": [
                {
                    "node": "acute_myocardial_infarction",
                    "before": {"math_status": "pending"},
                    "after": {"math_status": "present"},
                }
            ]
        },
    )
    assert before == "pending"
    assert after == "present"


def test_reasoning_case_payload_includes_pending_missing(tmp_path: Path, monkeypatch):
    from app.reasoning_service import reasoning_case
    from tests.reasoning.test_reasoning_run_state import _sample_payloads

    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    _graph, _visualization, case = pending_ami_case()
    rel = "g1/offline/ds1/pending"
    run_dir = root.joinpath(*rel.split("/"))
    payloads = _sample_payloads()
    payloads[CASE_STORE] = case
    state = ReasoningRunState.load(run_dir)
    try:
        with state.write("seed") as tx:
            for name, payload in payloads.items():
                tx.replace(name, payload)
        state.persist()
    finally:
        discard_reasoning_run_state(run_dir)
    data = reasoning_case(rel)
    row = next(item for item in data["candidates"] if item["id"] == "acute_myocardial_infarction")
    assert row["math_status"] == MATH_STATUS_PENDING
    assert "troponin" in (row.get("missing_patient") or [])
