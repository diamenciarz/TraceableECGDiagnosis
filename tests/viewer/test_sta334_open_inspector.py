"""STA-334: the server names the inspector run; the client only receives the id."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.evaluation_job import _public_attempt_row, show_public_evaluation
from app.inspector_service import inspector_run_tree, run_id_for_path
from app.patient_context_evidence import annotate_evidence_run_ids, load_patient_context_evidence
from mapping.cache import MappingExtractionCache
from mapping.types import STATUS_READ, DocumentResult
from tests.run_records.test_sta331_kb_build import COMMITTED, _committed_as_builder_run

def test_committed_build_run_id_and_totals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The tracked run keeps its old cost.jsonl; a test-made builder run carries its rows as work/steps.
    runs = tmp_path / "runs"
    built = _committed_as_builder_run(runs / COMMITTED.name)
    monkeypatch.setattr("app.inspector_service.build_runs_root", lambda: runs)
    monkeypatch.setattr("app.builder_service.RUNS_DIR", runs)
    run_id = run_id_for_path(built)
    assert run_id == "build:run_20261028_175641"
    tree = inspector_run_tree(run_id)
    assert tree["run_id"] == run_id
    workers = [
        agent
        for agent in tree["phases"][0]["agents"]
        if agent["kind"] != "finding_check" and agent["agent_id"] != "builder"
    ]
    assert len(workers) == 192
    assert tree["cost_usd"] == pytest.approx(0.78640113)
    from app.builder_service import builder_run_status

    status = builder_run_status("run_20261028_175641")
    assert status["inspector_run_id"] == run_id


def test_attempt_row_names_the_reasoning_child_then_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reasoning_root = tmp_path / "reasoning"
    mapping_root = tmp_path / "mapping"
    reasoning = reasoning_root / "patient" / "run"
    mapped = mapping_root / "doc"
    reasoning.mkdir(parents=True)
    mapped.mkdir(parents=True)
    monkeypatch.setattr("app.inspector_service.reasoning_runs_root", lambda: reasoning_root)
    monkeypatch.setattr("app.inspector_service.mapping_runs_root", lambda: mapping_root)
    row = _public_attempt_row(
        "uploaded:ludb/55",
        {"status": "complete", "result": {"work": {"reasoning": str(reasoning), "mapping": str(mapped)}}},
        folder=str(tmp_path / "attempt"),
    )
    assert row["inspector_run_id"] == "reasoning:patient/run"
    mapping_only = _public_attempt_row(
        "uploaded:ludb/55",
        {"status": "complete", "result": {"work": {"mapping": str(mapped)}}},
        folder=str(tmp_path / "attempt"),
    )
    assert mapping_only["inspector_run_id"] == "mapping:doc"
    assert _public_attempt_row(
        "x",
        {"status": "complete", "result": {}},
        folder=str(tmp_path / "attempt"),
    )["inspector_run_id"] is None


def test_public_evaluation_names_the_job_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "generated"
    job = root / "evaluation_setups" / "runs" / "job-9"
    job.mkdir(parents=True)
    (job / "evaluation.json").write_text(
        '{"schema_version": "es2", "job_id": "job-9", "tests": [{"signal_id": "s", "status": "complete"}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", root)
    shown = show_public_evaluation(job)
    assert shown["inspector_run_id"] == "evaluation:runs/job-9"
    assert shown["tests"][0]["inspector_run_id"] is None


def test_case_session_state_names_its_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.case_session import clear_case_sessions, start_case_session
    from reasoning.case_builder import MATH_STATUS_PENDING

    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", tmp_path / "generated")
    clear_case_sessions()
    session = start_case_session(
        patient_id="patient-e",
        signal_id="uploaded:ludb/55",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=lambda _session: {"sampling_rate": 500, "n_samples": 200, "lead_order": ["II"]},
        delineate_fn=lambda _session: iter([{"start_sample": 0, "end_sample": 200}]),
        evaluate_fn=lambda _session: {"candidates": [{"id": "dx", "math_status": MATH_STATUS_PENDING, "missing_patient": []}]},
        assign_fn=lambda _session: {"assignments": [], "run_dirs": []},
        context_tabs_fn=lambda _session, request: {"tabs": [{"id": "t", "scope": request.get("kind")}], "status": "finished"},
        context_cache_root=tmp_path / "ctx",
        patient_records={"notes": ""},
        synchronous=True,
    )
    run_id = session.public_state()["inspector_run_id"]
    assert run_id.startswith("case:patient-e/")
    tree = inspector_run_tree(run_id)
    assert [phase["phase_id"] for phase in tree["phases"]] == [
        "signal",
        "delineation",
        "mapping",
        "context",
        "math",
        "reasoning",
        "report",
    ]


def test_patient_context_document_names_its_mapping_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mapping_root = tmp_path / "mapping"
    run_dir = mapping_root / "note"
    run_dir.mkdir(parents=True)
    monkeypatch.setattr("app.inspector_service.mapping_runs_root", lambda: mapping_root)
    result = DocumentResult(document_id="note", document_name="Note", status=STATUS_READ, run_dir=str(run_dir))
    rows = annotate_evidence_run_ids(
        [{"document_id": "note", "document_name": "Note"}],
        [result],
    )
    assert rows[0]["inspector_run_id"] == "mapping:note"
    cache = MappingExtractionCache(tmp_path / "cache")
    assert cache.put("note", result) is True
    stored = cache.get("note")
    assert stored is not None and stored.run_dir == str(run_dir)
    monkeypatch.setattr(
        "app.patient_context_evidence.documents_for_signal",
        lambda *_args, **_kwargs: [{"name": "Note", "link": "note", "source": "patient"}],
    )
    loaded = load_patient_context_evidence(
        graph_path="missing.graphml",
        patient_id="patient-e",
        signal_id="uploaded:ludb/55",
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        cache=cache,
    )
    assert loaded[0]["inspector_run_id"] == "mapping:note"
    missing = annotate_evidence_run_ids(
        [{"document_id": "other", "document_name": "Other"}],
        [DocumentResult(document_id="other", document_name="Other", status=STATUS_READ)],
    )
    assert missing[0]["inspector_run_id"] is None
