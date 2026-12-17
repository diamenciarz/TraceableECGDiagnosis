"""STA-388 part 1: report-update guards, mapping notes, budget folders, seams.

Scripted models only. Nothing here calls a paid API.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.case_session import CaseSession, _SESSIONS
from app.evaluation_cost import cost_context, current_budget, job_budget
from app.main import app
from ecgpipeline.paths import REPO_ROOT
from mapping.merge import STATUS_NO_VALUE, merge_worker_results
from mapping.types import STATUS_READ, DocumentResult
from reasoning.harness import ScriptedChatModel, ai_stop
from reasoning.run_state import LEDGER_STORE, REPORT_STORE

client = TestClient(app)

STALE_CONTEXT_HASH = "ch1:a1a8db13c7a185ab"
_SCRIPTED_SWAP = '_llm_type", None) == "scripted-fake"'


def _no_network_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.evaluation_cost.freeze_prices", lambda *_args, **_kwargs: {})


def _note(text: str, quotes: list[str], subjects: list[str]) -> dict[str, Any]:
    return {
        "text": text,
        "quotes": quotes,
        "spans": [],
        "document_id": "doc",
        "subject_keys": list(subjects),
        "origin": "agent",
    }


def _merged(notes: list[dict[str, Any]], *, candidates: list[dict[str, Any]] | None = None) -> Any:
    nodes = [
        {
            "node_name": "chest_pain",
            "subject_key": "chest_pain",
            "label": "Chest pain",
            "datatype": "bool",
            "description": "",
        },
        {
            "node_name": "orphan",
            "subject_key": "orphan",
            "label": "Orphan",
            "datatype": "bool",
            "description": "",
        },
    ]
    result = DocumentResult(
        document_id="doc",
        document_name="doc",
        status=STATUS_READ,
        candidates=list(candidates or []),
        rejections=[
            {
                "subject_key": "chest_pain",
                "quotes": ["shared quote"],
                "spans": [{"doc_id": "doc", "start": 0, "end": 12}],
                "gate_reason": "not current proof",
            }
        ],
        notes=notes,
    )
    return merge_worker_results(
        [result],
        nodes,
        documents=[{"name": "doc", "link": "doc", "text": "shared quote and more"}],
    )


def _backstops(merged: Any) -> list[dict[str, Any]]:
    return [row for row in merged.notes if row.get("origin") == "gate_backstop"]


def test_a_node_with_no_rows_is_not_stamped_no_value() -> None:
    merged = _merged(
        [],
        candidates=[
            {
                "subject_key": "chest_pain",
                "node_name": "chest_pain",
                "value": None,
                "polarity": "not_mentioned",
                "quotes": ["shared quote"],
                "spans": [],
            }
        ],
    )
    by_subject = {str(row.get("subject_key")): row for row in merged.assignments}
    assert "status" not in by_subject["orphan"]
    assert by_subject["orphan"].get("value") is None
    assert by_subject["chest_pain"]["status"] == STATUS_NO_VALUE


def test_document_level_note_refiles_only_the_same_quote() -> None:
    same = _merged([_note("already filed", ["shared quote"], [])])
    assert _backstops(same) == []
    different_quote = _merged([_note("another fact", ["different quote"], [])])
    assert _backstops(different_quote)
    other_subject = _merged([_note("other subject", ["shared quote"], ["orphan"])])
    assert _backstops(other_subject)


def test_unbound_update_records_one_run_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reasoning.run_scope import save_run_scope
    from tests.reasoning.test_sta369_blockers import (
        ReplayModel,
        _isolate,
        _ledger_rows,
        _patient_e_artifact,
        _seed_chain,
        _session,
    )

    _no_network_prices(monkeypatch)
    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0})
    session = _session(tmp_path, state, artifact)
    model = ReplayModel()
    session.save_patient_draft({"age": "71"})  # an Update with nothing drafted makes no paid call
    try:
        assert not getattr(model, "_evaluation_paid_bound", False)
        session.update_report(model)
        rows = _ledger_rows(state.run_dir)
        assert len(rows) == 1
        assert rows[0].get("kind") == "update_report"
        assert getattr(model, "_evaluation_paid_bound", False) is True
    finally:
        _SESSIONS.pop(session.id, None)


def test_outer_cost_sink_does_not_supply_the_run_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reasoning.run_scope import save_run_scope
    from tests.reasoning.test_sta369_blockers import (
        ReplayModel,
        _isolate,
        _ledger_rows,
        _patient_e_artifact,
        _seed_chain,
        _seed_priced_row,
        _session,
    )

    _no_network_prices(monkeypatch)
    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0})
    session = _session(tmp_path, state, artifact)
    other = tmp_path / "other-sink"
    _seed_priced_row(other, 5.0)
    session.save_patient_draft({"age": "71"})
    try:
        with cost_context(other, kind="outer", role="lead"):
            session.update_report(ReplayModel())
        assert len(_ledger_rows(state.run_dir)) == 1
        assert len(_ledger_rows(other)) == 1
    finally:
        _SESSIONS.pop(session.id, None)


def test_failed_report_update_retries_labs_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reasoning.run_scope import save_run_scope
    from tests.reasoning.test_sta369_blockers import (
        ReplayModel,
        _isolate,
        _patient_e_artifact,
        _seed_chain,
        _session,
    )

    class Flaky(ReplayModel):
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, messages: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("patch failed")
            return super().invoke(messages)

    _no_network_prices(monkeypatch)
    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0})
    session = _session(tmp_path, state, artifact)
    lab = {"metric": "troponin", "value": 50, "unit": "ng/L", "url": 14, "role": "post"}
    session.save_patient_draft({"age": "71"}, labs=[lab])
    model = Flaky()
    try:
        with pytest.raises(RuntimeError, match="patch failed"):
            session.update_report(model)
        assert session.labs == []
        assert "age" not in session.patient_values
        assert session.value_drafts["age"] == 71
        assert len(session.lab_drafts) == 1
        session.update_report(model)
        assert len(session.labs) == 1
        assert session.labs[0]["value"] == 50
        assert session.patient_values["age"] == 71
        assert model.calls == 2
    finally:
        _SESSIONS.pop(session.id, None)


def test_one_batch_reopens_only_the_touched_diagnosis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lab batch does not reopen a diagnosis while mapping is running.

    The drafts are saved while mapping is settled (STA-427 D13 refuses new drafts while it runs).
    Mapping then reruns: Update refuses before any write, as "mapping is unsettled", and leaves
    the ledger, the report, and the drafts.
    """
    from app import reasoning_service
    from reasoning.run_scope import save_run_scope
    from tests.reasoning.test_sta369_blockers import (
        ReplayModel,
        _isolate,
        _patient_e_artifact,
        _seed_chain,
        _session,
    )

    _no_network_prices(monkeypatch)
    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    state = _seed_chain(tmp_path, artifact)
    save_run_scope(state.run_dir, {"cost_limit_usd": 2.0})
    session = _session(tmp_path, state, artifact)
    monkeypatch.setattr(reasoning_service, "LLM_FACTORY", lambda: ReplayModel())
    before_sections = json.dumps(state.read().payload(REPORT_STORE), sort_keys=True, default=str)
    before_rows = json.dumps(state.read().payload(LEDGER_STORE), sort_keys=True, default=str)
    session.save_patient_draft(
        {"age": "71"},
        labs=[{"metric": "troponin", "value": 50, "unit": "ng/L", "url": 14, "role": "post"}],
    )
    session.stages["mapping"] = {"state": "running"}
    try:
        response = client.post(f"/api/case-sessions/{session.id}/update-report")
        assert response.status_code == 409, response.text
        assert response.json()["detail"] == "mapping is unsettled"
        assert json.dumps(state.read().payload(REPORT_STORE), sort_keys=True, default=str) == before_sections
        assert json.dumps(state.read().payload(LEDGER_STORE), sort_keys=True, default=str) == before_rows
        rows = state.read().payload(LEDGER_STORE)["rows"]
        assert rows["type_4b_mi"]["status"] == "undetermined"
        assert rows["type_4a_mi"]["status"] == "undetermined"
        assert session.labs == []
        assert "troponin_above_99th_percentile_url" not in session.patient_values
        assert "age" in session.value_drafts
        assert len(session.lab_drafts) == 1
    finally:
        _SESSIONS.pop(session.id, None)


def test_draft_without_mapping_nodes_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.case_session.load_assignment_cache", lambda *_args, **_kwargs: None)
    session = CaseSession(
        "p",
        "uploaded:p/rec",
        "demo.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
    )
    _SESSIONS[session.id] = session
    try:
        drafted = session.save_patient_draft({"age": "71"})
        assert drafted["draft_count"] == 1
        assert session.value_drafts["age"] == "71"
        payload = session._mapping_payload()
        assert payload["mapping_complete"] is True
        assert payload["assignments"] == []
        response = client.put(
            f"/api/case-sessions/{session.id}/patient-values/draft",
            json={"values": {"age": "70"}},
        )
        assert response.status_code == 200, response.text
        assert response.json()["draft_count"] == 1
        assert session.value_drafts["age"] == "70"
    finally:
        _SESSIONS.pop(session.id, None)


def test_assignment_cache_hit_ignores_mapping_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called: list[str] = []

    def refuse_mapping(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        called.append("mapped")
        return {"assignments": [], "status": "complete", "mapping_complete": True}

    monkeypatch.setattr(
        "app.case_session.load_assignment_cache",
        lambda *_args, **_kwargs: {"assignments": [{"node_id": "age", "value": 70}]},
    )
    monkeypatch.setattr("app.mapping_service.run_patient_mapping", refuse_mapping)
    session = CaseSession(
        "p",
        "uploaded:p/rec",
        "demo.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
    )
    payload = session._mapping_payload()
    assert called == []
    assert payload["assignments"] == [{"node_id": "age", "value": 70}]
    assert "mapping_complete" not in payload


def test_phase_models_come_from_the_factory_arguments() -> None:
    from reasoning.context_tabs import IdleContextTabsModel, _llm_for_context_tabs
    from reasoning.qualifier_eval import IdleQualifierEvalModel, _llm_for_qualifier_eval
    from reasoning.run_package import _llm_for_signal_check
    from reasoning.signal_check import IdleSignalCheckModel

    lead = ScriptedChatModel(responses=[ai_stop("lead")])
    signal = IdleSignalCheckModel()
    qualifier = IdleQualifierEvalModel()
    tabs = IdleContextTabsModel()
    assert _llm_for_signal_check(lead, None) is lead
    assert _llm_for_signal_check(lead, signal) is signal
    assert _llm_for_qualifier_eval(lead, None) is lead
    assert _llm_for_qualifier_eval(lead, qualifier) is qualifier
    assert _llm_for_context_tabs(lead, None) is lead
    assert _llm_for_context_tabs(lead, tabs) is tabs
    roots = [
        REPO_ROOT / "src/reasoning/run_package.py",
        REPO_ROOT / "src/reasoning/context_tabs.py",
        REPO_ROOT / "src/reasoning/context_tab_request.py",
        REPO_ROOT / "src/reasoning/qualifier_eval.py",
    ]
    for path in roots:
        assert _SCRIPTED_SWAP not in path.read_text(encoding="utf-8")


def test_v1_budget_factory_uses_mapping_run_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    _no_network_prices(monkeypatch)
    path = REPO_ROOT / "data/mapping_agents/V1/run.py"
    spec = importlib.util.spec_from_file_location("mapping_v1_run_sta388", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hooks = module.lead_hooks({"cost_limit_usd": 2.0})
    with hooks["budget_factory"](tmp_path / "owned") as owned:
        assert owned is True
        assert current_budget() is not None
        assert current_budget().limit_usd is None
    with job_budget(0.3, run_path=tmp_path / "outer") as outer:
        with hooks["budget_factory"](tmp_path / "inner") as owned:
            assert owned is False
            assert current_budget() is outer
            assert current_budget().limit_usd == 0.3


def test_successive_mapping_budgets_keep_one_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mapping.paths as mapping_paths
    from app.mapping_service import app_mapping_budget

    _no_network_prices(monkeypatch)
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
    with app_mapping_budget("sig-a"):
        pass
    root = tmp_path / "runs" / "budgets"
    idle = next(path for path in root.iterdir() if path.is_dir())
    ledger = idle / "cost.jsonl"
    ledger.write_text('{"kind": "mapping", "usd": 0.1}\n', encoding="utf-8")
    with app_mapping_budget("sig-b"):
        pass
    assert not idle.exists()
    assert not ledger.exists()
    left = [path for path in root.iterdir() if path.is_dir()]
    assert len(left) == 1


def test_open_mapping_budget_survives_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mapping.paths as mapping_paths
    from app.mapping_service import app_mapping_budget

    _no_network_prices(monkeypatch)
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
    root = tmp_path / "runs" / "budgets"
    started = threading.Event()
    release = threading.Event()
    held: dict[str, str] = {}

    def sit() -> None:
        with app_mapping_budget("sig-live"):
            names = [path.name for path in root.iterdir() if path.is_dir()]
            assert len(names) == 1
            held["name"] = names[0]
            ledger = root / names[0] / "cost.jsonl"
            ledger.write_text('{"kind": "mapping", "usd": 0.2}\n', encoding="utf-8")
            started.set()
            assert release.wait(5)

    thread = threading.Thread(target=sit)
    thread.start()
    assert started.wait(2)
    try:
        with app_mapping_budget("sig-next"):
            pass
        assert (root / held["name"] / "cost.jsonl").is_file()
        assert (root / held["name"]).is_dir()
    finally:
        release.set()
        thread.join(2)
    assert (root / held["name"]).is_dir()
    assert (root / held["name"] / "cost.jsonl").read_text(encoding="utf-8").startswith('{"kind": "mapping"')


def test_mapping_budget_warns_when_its_lock_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    import mapping.paths as mapping_paths
    from app.mapping_service import app_mapping_budget

    _no_network_prices(monkeypatch)
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr("app.mapping_service._try_budget_lock", lambda _path: None)
    with caplog.at_level(logging.WARNING, logger="app.mapping_service"):
        with app_mapping_budget("sig-unlocked"):
            pass
    assert any("already locked" in record.message for record in caplog.records)


def test_committed_context_tabs_entry_misses_current_documents(tmp_path: Path) -> None:
    from app.cache_keys import build_context_tabs_inputs, context_tabs_key
    from app.context_tabs_cache import lookup_tabs
    from ecgpipeline.content_hash import context_content_hash
    from symptom_detection.rule_cache import safe_component

    committed = (
        REPO_ROOT / "data/demo/E/generated/context_tabs_cache/Demo_patient_E.json"
    )
    raw = json.loads(committed.read_text(encoding="utf-8"))
    entry_key, entry = next(
        (key, row)
        for key, row in raw["entries"].items()
        if isinstance(row, dict) and row.get("kind") == "patient_context"
    )
    stored_inputs = entry["inputs"]
    stale = stored_inputs["context_hash"]
    assert stale == STALE_CONTEXT_HASH
    folder = REPO_ROOT / "data/demo/E/uploaded/documents"
    documents = [
        {"name": path.name, "text": path.read_text(encoding="utf-8")}
        for path in sorted(folder.glob("*.txt"))
    ]
    current = context_content_hash(documents)
    assert current != stale
    copied = tmp_path / f"{safe_component('Demo_patient_E')}.json"
    payload = dict(raw)
    payload["schema_version"] = 2
    copied.write_text(json.dumps(payload), encoding="utf-8")
    assert lookup_tabs("Demo_patient_E", entry_key, root=tmp_path)
    current_key = context_tabs_key(
        build_context_tabs_inputs(
            kind=str(entry.get("kind") or ""),
            kb_hash=str(stored_inputs.get("kb_hash") or ""),
            model_id=str(stored_inputs.get("model_id") or ""),
            prompt_version=str(stored_inputs.get("prompt_version") or ""),
            records_hash="-",
            signal_content=str(stored_inputs.get("signal_content") or ""),
            mapped_context_hash=current,
            candidates="-",
        )
    )
    assert current_key != entry_key
    assert lookup_tabs("Demo_patient_E", current_key, root=tmp_path) is None
    assert json.loads(committed.read_text(encoding="utf-8"))["schema_version"] == raw["schema_version"]


def test_evaluation_service_has_no_dead_row_runner() -> None:
    import app.evaluation_service as service

    assert not hasattr(service, "_run_services")
    assert not hasattr(service, "_evaluate_rows")
    assert not hasattr(service, "assign_patient_nodes")


def _intact_artifact(**extra: Any) -> dict[str, Any]:
    from ecgpipeline.portable_paths import full_digest
    from ecgpipeline.source_ids import document_text
    from mapping.projection import ARTIFACT_SCHEMA, note_projection_row

    projection = {"policy": "evaluation-lead-v1", "revision": 1, "values": {}, "unknown": []}
    assignments: list[dict[str, Any]] = []
    documents: list[dict[str, Any]] = []
    notes = [dict(row) for row in extra.pop("notes", []) or []]
    evidence = [
        {
            "subject_key": row.get("subject_key") or row.get("node_name"),
            "quotes": row.get("quotes"),
            "spans": row.get("spans"),
            "status": row.get("status"),
        }
        for row in assignments
    ]
    projection_digest = full_digest(
        {
            "policy": projection.get("policy"),
            "revision": projection.get("revision"),
            "values": projection.get("values"),
            "unknown": projection.get("unknown"),
            "evidence": evidence,
        }
    )
    document_rows = [
        {"document_id": row.get("document_id"), "text": document_text(row)}
        for row in documents
    ]
    document_digest = full_digest({"documents": document_rows})
    context_digest = full_digest(
        {
            "documents": document_rows,
            "notes": [note_projection_row(row) for row in notes],
            "resolutions": [],
            "note_verdicts": [],
            "context_fingerprint": "",
        }
    )
    payload: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA,
        "status": "complete",
        "rules_projection": projection,
        "assignments": assignments,
        "documents": documents,
        "notes": notes,
        "resolutions": [],
        "note_verdicts": [],
        "context_fingerprint": "",
        "rules_projection_digest": projection_digest,
        "document_digest": document_digest,
        "context_digest": context_digest,
    }
    payload.update(extra)
    payload["digest"] = full_digest(
        {
            "schema_version": ARTIFACT_SCHEMA,
            "status": str(payload.get("status") or ""),
            "rules_projection_digest": projection_digest,
            "context_digest": context_digest,
            "resolutions": list(payload.get("resolutions") or []),
            "notes": notes,
        }
    )
    return payload


def test_artifact_lookup_filters_patient_graph_and_source(tmp_path: Path) -> None:
    from app.mapping_service import artifact_for_signal, set_artifact_root
    from ecgpipeline.store_writer import write_json
    from mapping.projection import artifact_is_intact

    root = tmp_path / "artifacts"
    set_artifact_root(root)
    live = _intact_artifact(
        signal_id="uploaded:live/1",
        patient_id="patient-a",
        graph_path="kb/a.graphml",
    )
    source = _intact_artifact(
        signal_id="uploaded:demo/source",
        patient_id="patient-a",
        graph_path="kb/a.graphml",
    )
    other_patient = _intact_artifact(
        signal_id="uploaded:live/1",
        patient_id="patient-b",
        graph_path="kb/a.graphml",
    )
    other_graph = _intact_artifact(
        signal_id="uploaded:live/1",
        patient_id="patient-a",
        graph_path="kb/b.graphml",
    )
    unstamped = _intact_artifact(signal_id="uploaded:live/1", patient_id="patient-a")
    assert artifact_is_intact(live)
    write_json(root / "aa" / "live.json", live)
    write_json(root / "aa" / "source.json", source)
    write_json(root / "aa" / "other-patient.json", other_patient)
    write_json(root / "aa" / "other-graph.json", other_graph)
    write_json(root / "aa" / "unstamped.json", unstamped)
    slashed = _intact_artifact(
        signal_id="uploaded:slash/1",
        patient_id="patient-a",
        graph_path="./kb/a.graphml",
    )
    bare_source = _intact_artifact(
        signal_id="uploaded:demo/bare-source",
        patient_id="patient-a",
    )
    write_json(root / "aa" / "slashed.json", slashed)
    write_json(root / "aa" / "bare-source.json", bare_source)
    # Newer wrong artifacts must lose. Equal mtimes would keep the first hit.
    # The unstamped copy is older, so the stamped match stays the exact hit.
    os.utime(root / "aa" / "unstamped.json", (1_000, 1_000))
    os.utime(root / "aa" / "live.json", (2_000, 2_000))
    os.utime(root / "aa" / "other-graph.json", (3_000, 3_000))
    os.utime(root / "aa" / "other-patient.json", (4_000, 4_000))
    found = artifact_for_signal(
        "uploaded:live/1",
        patient_id="patient-a",
        graph_path="kb/a.graphml",
        source_signal_id="uploaded:demo/source",
    )
    assert found is not None
    assert found["signal_id"] == "uploaded:live/1"
    assert found["patient_id"] == "patient-a"
    assert found["graph_path"] == "kb/a.graphml"
    missed = artifact_for_signal(
        "uploaded:live/missing",
        patient_id="patient-b",
        graph_path="kb/a.graphml",
        source_signal_id="uploaded:demo/source",
    )
    assert missed is None
    fallback = artifact_for_signal(
        "uploaded:live/missing",
        patient_id="patient-a",
        graph_path="kb/a.graphml",
        source_signal_id="uploaded:demo/source",
        document_fingerprint=source["document_digest"],
    )
    assert fallback is not None
    assert fallback["signal_id"] == "uploaded:demo/source"
    assert artifact_for_signal("uploaded:live/1")["patient_id"] in {"patient-a", "patient-b"}
    normalized = artifact_for_signal("uploaded:slash/1", graph_path="kb\\a.graphml")
    assert normalized is not None
    assert normalized["graph_path"] == "./kb/a.graphml"
    assert artifact_for_signal("uploaded:slash/1", graph_path="kb/b.graphml") is None
    bare_fallback = artifact_for_signal(
        "uploaded:live/missing",
        patient_id="patient-a",
        graph_path="kb/a.graphml",
        source_signal_id="uploaded:demo/bare-source",
    )
    assert bare_fallback is None


def test_legacy_artifact_without_graph_path_serves_reasoning_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.mapping_service import artifact_for_signal, set_artifact_root
    from app.reasoning_cache import _reasoning_inputs
    from ecgpipeline.store_writer import write_json

    root = tmp_path / "artifacts"
    set_artifact_root(root)
    signal = "uploaded:legacy/rec"
    legacy = _intact_artifact(
        signal_id=signal,
        patient_id="legacy",
        scope_id="scope-legacy",
        notes=[{"note_id": "note_legacy", "text": "LEGACY_MAPPED_NOTE", "quotes": ["q"]}],
    )
    assert "graph_path" not in legacy
    write_json(root / "bb" / "legacy.json", legacy)
    monkeypatch.setattr("app.cache_resolve.signal_content_for", lambda _signal_id: "sig-legacy")
    monkeypatch.setattr(
        "app.cache_resolve.delineation_key_for",
        lambda _signal_id, strategy: f"delin-{strategy}",
    )
    found = artifact_for_signal(signal, graph_path="kb/Other.graphml")
    assert found is not None
    assert found["scope_id"] == "scope-legacy"
    assert artifact_for_signal(signal, patient_id="other", graph_path="kb/Other.graphml") is None
    assert (
        artifact_for_signal(
            signal,
            graph_path="kb/Other.graphml",
            document_fingerprint="not-the-digest",
        )
        is None
    )
    assert (
        artifact_for_signal(
            signal,
            graph_path="kb/Other.graphml",
            document_fingerprint=str(found["document_digest"]),
        )
        is not None
    )
    mismatched = _intact_artifact(signal_id="uploaded:legacy/other", patient_id="someone-else")
    write_json(root / "bb" / "mismatched.json", mismatched)
    assert artifact_for_signal("uploaded:legacy/other", graph_path="kb/Other.graphml") is None
    inputs = _reasoning_inputs(signal, "kb/Other.graphml", agent_version="V10", strategy="NeurokitDwt")
    assert "LEGACY_MAPPED_NOTE" in inputs["items_rendered"]


def test_different_graph_path_is_refused(tmp_path: Path) -> None:
    from app.mapping_service import artifact_for_signal, set_artifact_root
    from ecgpipeline.store_writer import write_json

    root = tmp_path / "artifacts"
    set_artifact_root(root)
    stored = _intact_artifact(
        signal_id="uploaded:graphs/1",
        patient_id="graphs",
        graph_path="./kb/a.graphml",
    )
    write_json(root / "cc" / "stored.json", stored)
    absolute = str(Path("kb/a.graphml").resolve())
    found = artifact_for_signal("uploaded:graphs/1", graph_path=absolute)
    assert found is not None
    assert found["graph_path"] == "./kb/a.graphml"
    assert artifact_for_signal("uploaded:graphs/1", graph_path="kb/b.graphml") is None


def test_completed_mapping_stamps_graph_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.mapping_service import artifact_for_signal
    from tests.reasoning.test_sta369_blockers import SIGNAL, _isolate, _patient_e_artifact

    _no_network_prices(monkeypatch)
    _isolate(monkeypatch, tmp_path)
    artifact = _patient_e_artifact(tmp_path)
    assert artifact["graph_path"] == "demo/Graph.graphml"
    assert artifact_for_signal(SIGNAL, graph_path="other.graphml") is None
    loaded = artifact_for_signal(
        SIGNAL,
        patient_id="Demo_patient_E",
        graph_path="demo/Graph.graphml",
    )
    assert loaded is not None
    assert loaded["graph_path"] == "demo/Graph.graphml"
