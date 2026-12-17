"""STA-347: case-session math must pass uploaded documents into the case store."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import networkx as nx
import pytest

from app.case_session import CaseSession, start_case_session
from app.patients import add_patient_documents, assign_signal, create_patient
from app import reasoning_service
from reasoning.read_tools import read_document
from reasoning.run_scope import load_run_scope
from reasoning.run_state import CASE_STORE, discard_reasoning_run_state, peek_reasoning_run_state
from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME


NO_DOCS_FACT = "no uploaded documents for this case"
DOC_COUNT = 6


def _graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Dx", type="Diagnosis")
    return graph


def _meta(_session: CaseSession) -> dict:
    return {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]}


def _evaluate(_session: CaseSession) -> dict:
    return {"visualization": [], "ranking": [], "beats": []}


def _recording(uploaded: Path, patient_id: str, name: str) -> None:
    folder = uploaded / patient_id / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SIGNAL_FILENAME).write_bytes(b"npy")
    (folder / LABEL_FILENAME).write_text(
        json.dumps({"fs": 100, "channels": ["II"], "subject": {}}),
        encoding="utf-8",
    )


def _six_files() -> list[tuple[str, bytes]]:
    return [
        (f"note-{index:02d}.txt", f"synthetic note {index}\n".encode())
        for index in range(1, DOC_COUNT + 1)
    ]


def _patient_with_docs(tmp_path: Path) -> tuple[str, str, Path, Path]:
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    created = create_patient(builtin, uploaded, "Sta347")
    patient_id = created["id"]
    add_patient_documents(builtin, uploaded, patient_id, _six_files())
    _recording(uploaded, patient_id, "ecg1")
    signal_id = f"uploaded:{patient_id}/ecg1"
    assign_signal(builtin, uploaded, patient_id, signal_id)
    return patient_id, signal_id, builtin, uploaded


def _start(tmp_path: Path, **kwargs) -> CaseSession:
    patient_id, signal_id, builtin, uploaded = _patient_with_docs(tmp_path)
    defaults = dict(
        patient_id=patient_id,
        signal_id=signal_id,
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=builtin,
        uploaded_root=uploaded,
        graph=_graph(),
        load_signal_fn=_meta,
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        synchronous=True,
        delineate_fn=lambda _s: iter(({"start_sample": 0, "end_sample": 200},)),
    )
    defaults.update(kwargs)
    return start_case_session(**defaults)


def _doc_names(case: dict) -> list[str]:
    rows = (case.get("evaluability") or {}).get("documents") or []
    return [str(item.get("name") or "") for item in rows if isinstance(item, dict)]


def test_math_case_lists_six_uploaded_documents(tmp_path: Path):
    session = _start(tmp_path)
    case = session.case or {}
    facts = (case.get("evaluability") or {}).get("case_facts") or []
    names = _doc_names(case)
    assert NO_DOCS_FACT not in facts
    assert names == [f"note-{index:02d}" for index in range(1, DOC_COUNT + 1)]
    payload = json.loads(read_document(case, "note-03"))
    assert payload["name"] == "note-03"
    assert payload["text"] == "synthetic note 3\n"


def test_click_time_run_freezes_the_document_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)

    session = _start(tmp_path)
    before = deepcopy(session.case)
    run_dir = None
    try:
        session.request_run()
        run_id = session.reasoning_run_id
        assert run_id
        run_dir = reasoning_service._run_dir_for_id(run_id)
        assert load_run_scope(run_dir)["covered_ranges"] == [
            {"start_sample": 0, "end_sample": 200}
        ]
        loaded = peek_reasoning_run_state(run_dir)
        if loaded is None:
            from reasoning.run_state import ReasoningRunState

            loaded = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
        frozen = loaded.read().payload(CASE_STORE)
        frozen_facts = (frozen.get("evaluability") or {}).get("case_facts") or []
        assert NO_DOCS_FACT not in frozen_facts
        assert _doc_names(frozen) == _doc_names(before or {})
        assert len(_doc_names(frozen)) == DOC_COUNT
    finally:
        reasoning_service._RUNS.clear()
        if run_dir is not None:
            discard_reasoning_run_state(run_dir)


def test_production_eval_path_also_loads_documents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    def fake_eval(**_kwargs):
        return {
            "signal": {"beats": []},
            "rules": {"visualization": []},
            "ranking": [],
        }

    monkeypatch.setattr("app.signal_service.evaluate_signal_against_graph", fake_eval)
    session = _start(tmp_path, evaluate_fn=None)
    case = session.case or {}
    facts = (case.get("evaluability") or {}).get("case_facts") or []
    assert NO_DOCS_FACT not in facts
    assert len(_doc_names(case)) == DOC_COUNT
