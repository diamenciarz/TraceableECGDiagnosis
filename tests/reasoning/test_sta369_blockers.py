"""STA-369 blockers: report update, note delivery, and value checks.

Scripted model replies only. Nothing in this file calls a paid API.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.case_session import CaseSession, _SESSIONS
from app.evaluation_cost import job_budget
from app.main import app
from mapping.review import rules_values_from_picks
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.report_render import render_code_sections
from reasoning.run_state import CASE_STORE, LEDGER_STORE, REPORT_STORE, ReasoningRunState
from reasoning.seed import seed_reasoning_run
from reasoning.worker_log import record_worker_event
from reasoning.workers import worker_own_message
from tests.mapping.test_sta345_procedure_findings import (
    PATIENT_E_TEXT,
    QUOTE_SUSPECTED,
    QUOTE_TROPONIN_BEFORE,
)

client = TestClient(app)

SIGNAL = "uploaded:Demo_patient_E/ecg_2026-11-02_1144"
NOTE_4B = "Suspected stent thrombosis."
NOTE_4A = "Pre-procedure troponin only."


class ReplayModel:
    """Scripted report rewrite priced at $0.01 so a numeric cap does not fail closed."""

    def invoke(self, messages: Any) -> AIMessage:
        del messages
        return AIMessage(
            content=json.dumps(
                {
                    "slots": {},
                    "conclusion": "Conclusion kept.",
                    "next_steps": {},
                }
            ),
            response_metadata={
                "token_usage": {"prompt_tokens": 4, "completion_tokens": 2, "cost": 0.01}
            },
        )

    def bind_tools(self, *args: Any, **kwargs: Any) -> "ReplayModel":
        del args, kwargs
        return self


class PricedReplayModel(ReplayModel):
    def invoke(self, messages: Any) -> AIMessage:
        del messages
        return AIMessage(
            content=json.dumps(
                {
                    "findings": "Priced findings.",
                    "conclusion": "Priced conclusion.",
                    "next_steps": {},
                }
            ),
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "cost": 0.01,
                }
            },
        )


class SpyReplayModel(PricedReplayModel):
    invocations = 0

    def invoke(self, messages: Any) -> AIMessage:
        SpyReplayModel.invocations += 1
        return super().invoke(messages)


class RaisingModel:
    def invoke(self, messages: Any) -> AIMessage:
        del messages
        raise RuntimeError("patch failed")

    def bind_tools(self, *args: Any, **kwargs: Any) -> "RaisingModel":
        del args, kwargs
        return self


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import ecgpipeline.paths as paths
    import mapping.paths as mapping_paths
    from app.mapping_service import set_artifact_root

    generated = tmp_path / "generated"
    monkeypatch.setattr(paths, "GENERATED_ROOT", generated)
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", generated / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", generated / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", generated / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", generated / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", generated / "runs")
    set_artifact_root(generated / "artifacts")
    # The runs root is the test folder itself, so a seeded run (``tmp_path/reasoning/...``) lies
    # under it: an absolute run link counts only when it is under the runs root (STA-428).
    runs = tmp_path
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", runs)


def _nodes() -> list[dict[str, Any]]:
    return [
        {
            "node_name": "type4b_stent_thrombosis_evidence",
            "subject_key": "type4b_stent_thrombosis_evidence",
            "label": "Stent or Scaffold Thrombosis Evidence",
            "datatype": "bool",
            "description": "Documented stent thrombosis.",
        },
        {
            "node_name": "type4a_postprocedure_troponin_gt_5_url",
            "subject_key": "type4a_postprocedure_troponin_gt_5_url",
            "label": "Post-procedure troponin",
            "datatype": "bool",
            "description": "Troponin after the procedure.",
        },
        {
            "node_name": "age",
            "subject_key": "age",
            "label": "Age",
            "datatype": "number",
            "description": "Age in years.",
        },
    ]


def _graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("type_4b_mi", type="Diagnosis", Name="Type 4b MI")
    graph.add_node("type_4a_mi", type="Diagnosis", Name="Type 4a MI")
    for node in _nodes():
        graph.add_node(node["node_name"], type="Patient", datatype=node["datatype"], Name=node["label"])
    graph.add_edge("type4b_stent_thrombosis_evidence", "type_4b_mi")
    graph.add_edge("type4a_postprocedure_troponin_gt_5_url", "type_4a_mi")
    return graph


def _patient_e_artifact(tmp_path: Path) -> dict[str, Any]:
    from app.mapping_service import run_patient_mapping

    calls = {"n": 0}
    worker = ScriptedChatModel(
        responses=[
            ai_tool_call("read_document", {"doc": "clerking", "page": 1}, call_id="read"),
            ai_tool_call(
                "submit_context_note",
                {
                    "text": NOTE_4B,
                    "quotes": [QUOTE_SUSPECTED],
                    "nodes": ["type4b_stent_thrombosis_evidence"],
                },
                call_id="n4b",
            ),
            ai_tool_call(
                "submit_context_note",
                {
                    "text": NOTE_4A,
                    "quotes": [QUOTE_TROPONIN_BEFORE],
                    "nodes": ["type4a_postprocedure_troponin_gt_5_url"],
                },
                call_id="n4a",
            ),
            ai_stop("worker"),
        ]
    )
    lead = ScriptedChatModel(responses=[ai_stop("lead")])

    def factory(_spec: dict[str, Any]) -> ScriptedChatModel:
        calls["n"] += 1
        return worker if calls["n"] == 1 else lead

    with job_budget(1.0, run_path=tmp_path / "mapping-budget"):
        artifact = run_patient_mapping(
            [{"name": "clerking", "link": "clerking", "text": PATIENT_E_TEXT}],
            _nodes(),
            model="replayed",
            graph_path="demo/Graph.graphml",
            patient_id="Demo_patient_E",
            signal_id=SIGNAL,
            llm_factory=factory,
            run_root=tmp_path / "mapping-runs",
            graph=_graph(),
            prompt_version="V2",
        )
    assert artifact.get("status") == "complete", artifact.get("reason")
    texts = [str(note.get("text") or "") for note in artifact.get("notes") or []]
    assert any(NOTE_4B in text for text in texts)
    assert any(NOTE_4A in text for text in texts)
    assert artifact.get("signal_id") == SIGNAL
    return artifact


def _seed_chain(tmp_path: Path, artifact: dict[str, Any]) -> ReasoningRunState:
    state = seed_reasoning_run(
        tmp_path / "reasoning" / "patient-e",
        graph=_graph(),
        beats=[],
        documents=list(artifact.get("documents") or []),
        signal_id=SIGNAL,
        graph_path="demo/Graph.graphml",
        agent_name="V9",
        mapping_bundle=artifact,
        persist=True,
    )
    case = dict(state.read().payload(CASE_STORE) or {})
    case["evaluability"] = {"analysable_beats": 8}
    case["candidates"] = [
        {
            "id": "type_4b_mi",
            "label": "Type 4b MI",
            "missing_patient": ["type4b_stent_thrombosis_evidence"],
        },
        {
            "id": "type_4a_mi",
            "label": "Type 4a MI",
            "missing_patient": ["type4a_postprocedure_troponin_gt_5_url"],
        },
    ]
    ledger = {
        "rows": {
            "type_4b_mi": {"status": "undetermined", "missing_fields": [], "next_step": "Confirm the stent."},
            "type_4a_mi": {
                "status": "undetermined",
                "missing_fields": ["type4a_postprocedure_troponin_gt_5_url"],
                "next_step": "Enter the post-procedure troponin.",
            },
        }
    }
    sections = render_code_sections(case=case, ledger=ledger)
    assert "needs_confirmation" in sections
    assert "not_assessed" in sections
    sections["findings"] = {"id": "findings", "markdown": "Prior findings."}
    sections["conclusion"] = {"id": "conclusion", "markdown": "Prior conclusion."}
    with state.write("patient-e-chain") as tx:
        tx.replace(CASE_STORE, case)
        tx.replace(LEDGER_STORE, ledger)
        tx.replace(REPORT_STORE, {"sections": sections, "submitted": True})
    for diagnosis in ("type_4b_mi", "type_4a_mi"):
        record_worker_event(state.run_dir, diagnosis, "started", {"diagnosis": diagnosis})
        message = worker_own_message(state, diagnosis, graph=_graph())
        text = str(message.content)
        assert diagnosis in text
        assert (NOTE_4B if diagnosis == "type_4b_mi" else NOTE_4A) in text
    return state


def _session(tmp_path: Path, state: ReasoningRunState, artifact: dict[str, Any]) -> CaseSession:
    session = CaseSession(
        "Demo_patient_E",
        SIGNAL,
        "demo/Graph.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        graph=_graph(),
    )
    session.reasoning_run_id = str(state.run_dir)
    # The update saves under the run's own agent, read from its continuation file.
    from graph_building.continuation import write_continuation

    write_continuation(Path(state.run_dir), status="completed", agent_name="V10", note="test")
    session.case = dict(state.read().payload(CASE_STORE) or {})
    session.mapping_artifact = artifact
    # Left unset on purpose: the default path reads the run limit, else $2.
    session.cost_limit_usd = None
    session.evaluate_fn = lambda _session: {"candidates": list((session.case or {}).get("candidates") or [])}
    _SESSIONS[session.id] = session
    return session


def _ledger_rows(run_dir: Path) -> list[dict[str, Any]]:
    ledger = run_dir / "cost.jsonl"
    if not ledger.is_file():
        return []
    return [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]


def _ledger_total_usd(rows: list[dict[str, Any]]) -> float:
    total = 0.0
    for row in rows:
        usd = row.get("usd") if row.get("usd") is not None else row.get("cost_usd")
        if isinstance(usd, (int, float)) and not isinstance(usd, bool):
            total += float(usd)
    return total


def test_http_and_cli_update_report_on_patient_e_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import argparse

    from app import reasoning_service
    from ecgpipeline.cli_app import cmd_case_update_report

    _isolate(monkeypatch, tmp_path)
    from reasoning.run_scope import save_run_scope

    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0})
    session = _session(tmp_path, state, artifact)
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: ReplayModel())
    try:
        assert len(_ledger_rows(state.run_dir)) == 0
        session.save_patient_draft({"age": "71"})
        response = client.post(f"/api/case-sessions/{session.id}/update-report")
        assert response.status_code == 200, response.text
        body = response.json()
        usage = body["patch"]["usage"]
        assert usage["usd"] == pytest.approx(0.01)
        assert usage.get("usd_source") == "provider"
        assert session.value_drafts == {}
        assert [item["name"] for item in session.case["review_edits"]] == ["age"]
        rows = _ledger_rows(state.run_dir)
        assert len(rows) == 1
        assert rows[-1].get("kind") == "update_report"
        assert _ledger_total_usd(rows) == pytest.approx(0.01)

        session.save_patient_draft({"age": "72"})
        assert cmd_case_update_report(argparse.Namespace(session=session.id, json=True)) == 0
        names = [item["name"] for item in session.case["review_edits"]]
        assert names == ["age", "age"]
        assert session.value_drafts == {}
        assert len(_ledger_rows(state.run_dir)) == 2
        assert _ledger_total_usd(_ledger_rows(state.run_dir)) == pytest.approx(0.02)

        session.save_patient_draft({"age": "73"})
        monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: RaisingModel())
        with pytest.raises(RuntimeError, match="patch failed"):
            session.update_report(RaisingModel())
        assert session.value_drafts["age"] == 73
        assert [item["value"] for item in session.case["review_edits"]] == [71, 72]
    finally:
        _SESSIONS.pop(session.id, None)


def test_update_report_writes_one_ledger_row_at_one_cent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.reasoning_service import llm_for_reasoning_run
    from reasoning.run_scope import save_run_scope

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0})
    session = _session(tmp_path, state, artifact)
    from app import reasoning_service

    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: PricedReplayModel())
    try:
        assert len(_ledger_rows(state.run_dir)) == 0
        session.save_patient_draft({"age": "71"})
        llm, _name = llm_for_reasoning_run()
        session.update_report(llm)
        rows = _ledger_rows(state.run_dir)
        assert len(rows) == 1
        assert _ledger_total_usd(rows) == pytest.approx(0.01)
        assert rows[0].get("usd_source") == "provider"
        assert rows[0].get("kind") == "update_report"
        meta = json.loads((state.run_dir / "run_manifest.json").read_text(encoding="utf-8"))["metadata"]
        assert meta["cost_limit_source"] == "recorded"
        assert meta["cost_limit_usd"] == 2.0
        assert isinstance(meta.get("price_snapshot"), dict)
        assert isinstance(meta.get("max_tokens_affects_reasoning"), dict)
    finally:
        _SESSIONS.pop(session.id, None)


def test_update_report_cost_limit_blocks_before_invoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from graph_building.cost import CostLimitReached

    from app.evaluation_cost import cost_path
    from app.reasoning_service import llm_for_reasoning_run
    from ecgpipeline.atomic_io import append_text

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    session = _session(tmp_path, state, artifact)
    session.cost_limit_usd = 0.30
    if isinstance(session.case, dict):
        session.case["review_edits"] = [{"name": "prior", "value": 1}]
    from app import reasoning_service

    SpyReplayModel.invocations = 0
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: SpyReplayModel())
    append_text(
        cost_path(state.run_dir),
        json.dumps({"category": "completion", "cost_usd": 0.30, "usd_known": True}) + "\n",
    )
    session.save_patient_draft({"age": "71"})
    prior_edits = list((session.case or {}).get("review_edits") or [])
    llm, _ = llm_for_reasoning_run()
    try:
        with pytest.raises(CostLimitReached):
            session.update_report(llm)
        assert SpyReplayModel.invocations == 0
        assert session.value_drafts == {"age": 71}
        assert list((session.case or {}).get("review_edits") or []) == prior_edits
        assert len(_ledger_rows(state.run_dir)) == 1
    finally:
        _SESSIONS.pop(session.id, None)


def _seed_priced_row(run_dir: Path, usd: float) -> None:
    from app.evaluation_cost import cost_path
    from ecgpipeline.atomic_io import append_text

    append_text(
        cost_path(run_dir),
        json.dumps({"category": "completion", "cost_usd": usd, "usd_known": True, "usd_source": "provider"}) + "\n",
    )


def test_default_cap_blocks_when_the_run_already_spent_two_dollars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from graph_building.cost import CostLimitReached

    from app.reasoning_service import llm_for_reasoning_run
    from reasoning.run_scope import save_run_scope

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0})
    session = _session(tmp_path, state, artifact)
    assert session.cost_limit_usd is None
    from app import reasoning_service

    SpyReplayModel.invocations = 0
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: SpyReplayModel())
    _seed_priced_row(state.run_dir, 2.00)
    before = len(_ledger_rows(state.run_dir))
    session.save_patient_draft({"age": "71"})
    llm, _name = llm_for_reasoning_run()
    try:
        with pytest.raises(CostLimitReached):
            session.update_report(llm)
        assert SpyReplayModel.invocations == 0
        assert session.value_drafts == {"age": 71}
        assert len(_ledger_rows(state.run_dir)) == before
    finally:
        _SESSIONS.pop(session.id, None)


def test_http_and_cli_report_the_default_cap_as_a_clean_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import argparse

    from app import reasoning_service
    from app.case_session import REPORT_UPDATE_COST_LIMIT_DETAIL
    from ecgpipeline.cli_app import cmd_case_update_report
    from reasoning.run_scope import save_run_scope

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0})
    session = _session(tmp_path, state, artifact)
    SpyReplayModel.invocations = 0
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: SpyReplayModel())
    _seed_priced_row(state.run_dir, 2.00)
    session.save_patient_draft({"age": "71"})
    try:
        response = client.post(f"/api/case-sessions/{session.id}/update-report")
        assert response.status_code == 409
        assert response.status_code < 500
        assert REPORT_UPDATE_COST_LIMIT_DETAIL in str(response.json().get("detail") or "")
        assert SpyReplayModel.invocations == 0
        assert session.value_drafts == {"age": 71}
        code = cmd_case_update_report(argparse.Namespace(session=session.id, json=True))
        assert code == 1
        assert REPORT_UPDATE_COST_LIMIT_DETAIL in capsys.readouterr().err
        assert SpyReplayModel.invocations == 0
    finally:
        _SESSIONS.pop(session.id, None)


def test_recreated_session_blocks_when_the_recorded_cap_is_already_spent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0.30 recorded and 0.30 spent blocks a new session. Falling back to $2 would allow the call."""
    from graph_building.cost import CostLimitReached

    from app.reasoning_service import llm_for_reasoning_run
    from reasoning.run_scope import save_run_scope

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    started = _session(tmp_path, state, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 0.30})
    _seed_priced_row(state.run_dir, 0.30)
    _SESSIONS.pop(started.id, None)
    recreated = _session(tmp_path, state, artifact)
    assert recreated is not started
    assert recreated.cost_limit_usd is None
    from app import reasoning_service

    SpyReplayModel.invocations = 0
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: SpyReplayModel())
    recreated.save_patient_draft({"age": "71"})
    llm, _name = llm_for_reasoning_run()
    try:
        with pytest.raises(CostLimitReached):
            recreated.update_report(llm)
        assert SpyReplayModel.invocations == 0
    finally:
        _SESSIONS.pop(recreated.id, None)


def test_recorded_zero_cap_blocks_and_is_not_treated_as_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorded cap of 0 blocks. Treating 0 as missing would fall through to the $2 default."""
    from graph_building.cost import CostLimitReached

    from app.reasoning_service import llm_for_reasoning_run
    from reasoning.run_scope import save_run_scope

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 0})
    session = _session(tmp_path, state, artifact)
    assert session.cost_limit_usd is None
    from app import reasoning_service

    SpyReplayModel.invocations = 0
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: SpyReplayModel())
    session.save_patient_draft({"age": "71"})
    llm, _name = llm_for_reasoning_run()
    try:
        with pytest.raises(CostLimitReached):
            session.update_report(llm)
        assert SpyReplayModel.invocations == 0
    finally:
        _SESSIONS.pop(session.id, None)


def test_recorded_run_limit_still_allows_a_call_under_the_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.reasoning_service import llm_for_reasoning_run
    from reasoning.run_scope import save_run_scope

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    session = _session(tmp_path, state, artifact)
    assert session.cost_limit_usd is None
    save_run_scope(state.run_dir, {"cost_limit_usd": 0.30})
    _seed_priced_row(state.run_dir, 0.29)
    from app import reasoning_service

    SpyReplayModel.invocations = 0
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: SpyReplayModel())
    session.save_patient_draft({"age": "71"})
    llm, _name = llm_for_reasoning_run()
    try:
        session.update_report(llm)
        assert SpyReplayModel.invocations == 1
        assert "age" not in session.value_drafts
        assert session.patient_values.get("age") == 71
    finally:
        _SESSIONS.pop(session.id, None)


def test_blocked_update_does_not_apply_edits_or_duplicate_labs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from graph_building.cost import CostLimitReached

    from app.reasoning_service import llm_for_reasoning_run
    from reasoning.run_scope import save_run_scope
    from reasoning.run_state import LEDGER_STORE

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0})
    session = _session(tmp_path, state, artifact)
    ledger_before = dict(state.read().payload(LEDGER_STORE) or {})
    session.labs = [{"metric": "troponin", "value": 1, "unit": "ng/L"}]
    from app import reasoning_service

    SpyReplayModel.invocations = 0
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: SpyReplayModel())
    _seed_priced_row(state.run_dir, 2.00)
    session.save_patient_draft(
        {"age": "71"},
        labs=[{"metric": "troponin", "value": "80", "unit": "ng/L", "url": "14"}],
    )
    llm, _name = llm_for_reasoning_run()
    try:
        for _ in range(2):
            with pytest.raises(CostLimitReached):
                session.update_report(llm)
        assert SpyReplayModel.invocations == 0
        assert session.patient_values.get("age") is None
        assert session.labs == [{"metric": "troponin", "value": 1, "unit": "ng/L"}]
        assert len(session.lab_drafts) == 1
        assert session.value_drafts["age"] == 71
        assert state.read().payload(LEDGER_STORE) == ledger_before
    finally:
        _SESSIONS.pop(session.id, None)


def test_case_session_passes_real_mapping_notes_into_reasoning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.case_session import start_case_session
    from app.reasoning_service import _run_dir_for_id
    from reasoning.case_builder import MATH_STATUS_PRESENT

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)

    def assign(_session: CaseSession) -> dict[str, Any]:
        return {
            "assignments": list(artifact.get("assignments") or []),
            "mapping_artifact": artifact,
            "mapping_complete": True,
        }

    def evaluate(_session: CaseSession) -> dict[str, Any]:
        return {
            "candidates": [
                {"id": "type_4b_mi", "math_status": MATH_STATUS_PRESENT},
            ]
        }

    def delineate(_session: CaseSession):
        yield {"start_sample": 0, "end_sample": 40}

    session = start_case_session(
        patient_id="Demo_patient_E",
        signal_id=SIGNAL,
        graph_path="demo/Graph.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=lambda _session: {"sampling_rate": 500, "n_samples": 40, "lead_order": ["II"]},
        delineate_fn=delineate,
        evaluate_fn=evaluate,
        assign_fn=assign,
        synchronous=True,
    )
    try:
        session.request_run(agent="V9", cost_limit_usd=0.5)
        stored = ReasoningRunState.load(_run_dir_for_id(str(session.reasoning_run_id))).read().payload(CASE_STORE)
        notes = ((stored.get("reads") or {}).get("mapping") or {}).get("notes") or []
        texts = " ".join(str(note.get("text") or "") for note in notes)
        assert NOTE_4B in texts
        assert NOTE_4A in texts
    finally:
        _SESSIONS.pop(session.id, None)


def test_live_runner_and_reasoning_route_load_the_saved_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.live_session import LiveSession, _register, clear_sessions
    from app.reasoning_service import _RUNS, _LOCK, _run_dir_for_id
    from reasoning.seed import WindowInputs
    from tests.reasoning.test_api_dry_run import _inputs_from_fixture, _patch_window
    from reasoning.harness import beats_window_fixture

    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    inputs = _inputs_from_fixture(beats_window_fixture())
    inputs = WindowInputs(
        graph=inputs.graph,
        visualization=inputs.visualization,
        beats=inputs.beats,
        labels=inputs.labels,
        documents=inputs.documents,
        node_history=inputs.node_history,
        signal_id=SIGNAL,
        fs=inputs.fs,
        graph_path=inputs.graph_path,
        slot_range=inputs.slot_range,
        delineation_status=inputs.delineation_status,
    )
    _patch_window(monkeypatch, inputs)
    with _LOCK:
        _RUNS.clear()

    session = LiveSession(
        "e-live",
        tmp_path / "live",
        sampling_rate=500,
        channels=["II"],
        source_kind="replay",
        graph_path="demo/Graph.graphml",
        patient_id="Demo_patient_E",
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        graph_root=tmp_path,
    )
    _register(session)
    from app.mapping_service import artifact_for_signal

    saved = dict(artifact)
    saved["signal_id"] = session.signal_id
    from app.mapping_service import _save_artifact

    _save_artifact(str(saved.get("request_key") or "patient-e"), saved)
    try:
        from app.live_session import _default_reasoning_runner

        result = _default_reasoning_runner({"signal_id": f"uploaded/live/{session.id}", "covered_ranges": []})
        stored = ReasoningRunState.load(_run_dir_for_id(str(result["id"]))).read().payload(CASE_STORE)
        texts = " ".join(
            str(note.get("text") or "")
            for note in (((stored.get("reads") or {}).get("mapping") or {}).get("notes") or [])
        )
        assert NOTE_4B in texts
        with _LOCK:
            _RUNS.clear()
        response = client.post(
            "/api/reasoning/runs",
            json={
                "agent": "V9",
                "graph_run_key": "demo",
                "kind": "uploaded",
                "dataset": "Demo_patient_E",
                "name": "route-e",
                "recording_id": session.signal_id,
                "graph_path": "demo/Graph.graphml",
                "slot_range": "0:40",
            },
        )
        assert response.status_code == 200, response.text
        routed = ReasoningRunState.load(_run_dir_for_id(str(response.json()["id"]))).read().payload(CASE_STORE)
        routed_text = " ".join(
            str(note.get("text") or "")
            for note in (((routed.get("reads") or {}).get("mapping") or {}).get("notes") or [])
        )
        assert NOTE_4A in routed_text
        assert artifact_for_signal(session.signal_id) is not None
    finally:
        clear_sessions()
        with _LOCK:
            _RUNS.clear()


def test_draft_and_pick_values_match_the_mapping_datatype(tmp_path: Path) -> None:
    session = CaseSession(
        "p",
        "uploaded:p/rec",
        "demo.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
    )
    session.mapping_artifact = {"assignments": _nodes()}
    session.save_patient_draft({"age": "71"})
    assert session.value_drafts["age"] == 71
    with pytest.raises(HTTPException) as refused:
        session.save_patient_draft({"age": "nope"})
    assert refused.value.status_code == 422
    assert refused.value.detail[0]["field"] == "age" and "not a number" in refused.value.detail[0]["error"]
    with pytest.raises(HTTPException) as unknown:
        session.save_patient_draft({"not_a_node": 1})
    assert unknown.value.status_code == 422 and "unknown mapping node" in unknown.value.detail[0]["error"]
    nodes = _nodes()
    assert rules_values_from_picks(
        [{"action": "enter", "node_name": "age", "value": "70"}],
        nodes=nodes,
    ) == {"age": 70}
    with pytest.raises(ValueError, match="not a bool"):
        rules_values_from_picks(
            [{"action": "promote", "node_name": "type4b_stent_thrombosis_evidence", "proposed_value": "maybe"}],
            nodes=nodes,
        )
