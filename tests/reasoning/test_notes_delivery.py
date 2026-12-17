"""Notes reach the worker, read_context_note, and read_mapping_evidence in full."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from app.reasoning_service import _install_click_case
from reasoning.read_tools import read_context_note, read_mapping_evidence
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.workers import worker_own_message

LONG = "N" * 5000


def _bundle() -> dict:
    return {
        "schema_version": "map-artifact-2",
        "notes": [
            {
                "note_id": "note_long",
                "text": LONG,
                "quotes": [LONG],
                "spans": [{"doc_id": "d1", "start": 0, "end": 4}],
                "document_id": "d1",
                "subject_keys": ["type4b_stent_thrombosis_evidence"],
                "why_relevant": "kept separate",
                "origin": "agent",
            },
            {
                "note_id": "note_doc",
                "text": "document level plan",
                "quotes": ["Repeat troponin and ECG after the procedure."],
                "document_id": "d1",
                "subject_keys": [],
                "origin": "agent",
            },
        ],
        "documents": [{"document_id": "d1", "name": "d1", "text": LONG}],
    }


def _case(bundle: dict) -> dict:
    return {
        "candidates": [
            {
                "id": "type_4b_mi",
                "label": "Type 4b",
                "missing_patient": ["type4b_stent_thrombosis_evidence"],
            }
        ],
        "evaluability": {"analysable_beats": 4, "patient_fields": {"missing": ["type4b_stent_thrombosis_evidence"]}},
        "reads": {"mapping": bundle, "documents": {}},
        "recording": {"signal_id": "uploaded:demo/rec", "case_id": "case-abc"},
    }


def test_long_note_is_byte_equal_on_push_and_pull(tmp_path: Path) -> None:
    bundle = _bundle()
    case = _case(bundle)
    state = ReasoningRunState.load(tmp_path / "run")
    try:
        with state.write("seed") as tx:
            tx.replace(CASE_STORE, case)
        message = worker_own_message(state, "type_4b_mi")
        assert LONG in message.content
        assert "document level plan" in message.content
        pulled = json.loads(read_context_note(case, "note_long"))
        assert pulled["text"] == LONG
        assert pulled["quotes"] == [LONG]
        assert pulled["why_relevant"] == "kept separate"
        evidence = json.loads(read_mapping_evidence(case))
        stored = next(row for row in evidence["notes"] if row["note_id"] == "note_long")
        assert stored["text"] == LONG
        assert stored["quotes"] == [LONG]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_app_click_path_seeds_the_mapping_bundle(tmp_path: Path) -> None:
    bundle = _bundle()
    run_dir = tmp_path / "click"
    run_dir.mkdir()
    _install_click_case(
        run_dir,
        agent_name="V9",
        graph_path="demo/Graph.graphml",
        graph_run_key="demo",
        signal_id="uploaded:demo/rec",
        slot_range="all",
        case=_case({"notes": []}),
        graph=None,
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        delineation_strategy=None,
        previous_run_id="",
        mapping_bundle=bundle,
    )
    state = ReasoningRunState.load(run_dir)
    try:
        stored = state.read().payload(CASE_STORE)
        assert stored["reads"]["mapping"]["notes"][0]["text"] == LONG
        message = worker_own_message(state, "type_4b_mi", graph=nx.DiGraph())
        assert LONG in message.content
    finally:
        discard_reasoning_run_state(state.run_dir)
