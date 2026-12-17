"""STA-403: a second case open reuses the assignment cache.

The first open maps through the real factory (``chat_openai`` returns
``ScriptedChatModel``). The second open of the same case must not call that
factory again. The stage-key artifact and the extraction cache are pointed at
empty directories before the second open, so a miss of the assignment-cache
branch cannot pass by reading those other stores.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ecgpipeline.atomic_io import replace_text, write_path_atomic
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME

QUOTE = "The patient is 70 years old."
PATIENT = "ward"
SIGNAL = "uploaded:ward/ecg1"
GRAPH = "demo.graphml"


def _graph(root: Path) -> None:
    import networkx as nx

    graph = nx.DiGraph()
    graph.add_node(
        "age",
        type="Patient",
        Name="Age",
        datatype="number",
        subject_key="age",
        description="years",
    )
    write_path_atomic(root / GRAPH, lambda tmp: nx.write_graphml(graph, tmp))


def _recording(root: Path) -> None:
    folder = root / PATIENT / "ecg1"
    write_path_atomic(folder / SIGNAL_FILENAME, lambda tmp: tmp.write_bytes(b"npy"))
    replace_text(
        folder / LABEL_FILENAME,
        json.dumps({"fs": 500, "channels": ["I"], "subject": {}}),
    )


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path, Path]:
    import ecgpipeline.paths as paths
    import mapping.paths as mapping_paths
    from app.config import settings
    from app.mapping_service import set_artifact_root

    generated = tmp_path / "generated"
    graphs = tmp_path / "graphs"
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    graphs.mkdir()
    builtin.mkdir()
    monkeypatch.setattr(paths, "GENERATED_ROOT", generated)
    monkeypatch.setattr("app.patient_assignment_cache.CACHE_DIR", generated / "patient_assignment_cache")
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr("app.ui_preferences.PREFERENCES_PATH", tmp_path / "prefs.json")
    set_artifact_root(tmp_path / "artifacts")
    monkeypatch.setattr(settings, "graph_root", graphs)
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    return graphs, builtin, uploaded


def _worker() -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[
            ai_tool_call("read_document", {"doc": "note", "page": 1}, call_id="read"),
            ai_tool_call(
                "submit_value",
                {
                    "node": "age",
                    "value": "70",
                    "polarity": "asserted",
                    "quotes": [QUOTE],
                },
                call_id="age",
            ),
            ai_stop("done"),
        ]
    )


def _install_model(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    seen: dict[str, Any] = {"mapping_factories": 0, "generations": 0, "models": []}
    original = ScriptedChatModel._generate

    def tracking_generate(self, messages, stop=None, run_manager=None, **kwargs):
        if any(self is model for model in seen["models"]):
            seen["generations"] += 1
        return original(self, messages, stop=stop, run_manager=run_manager, **kwargs)

    def chat_openai(use_case: str = "patient_assignment", *_args: object, **_kwargs: object) -> ScriptedChatModel:
        model = _worker()
        if use_case == "patient_assignment":
            seen["mapping_factories"] += 1
            seen["models"].append(model)
        return model

    monkeypatch.setattr(ScriptedChatModel, "_generate", tracking_generate)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)
    return seen


def _open(graphs: Path, builtin: Path, uploaded: Path, tmp_path: Path):
    from app.case_session import CaseSession, start_case_session

    session = CaseSession(
        PATIENT,
        SIGNAL,
        GRAPH,
        graph_root=graphs,
        signal_root=builtin,
        uploaded_root=uploaded,
        load_signal_fn=lambda _session: {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]},
        delineate_fn=lambda _session: iter(({"start_sample": 0, "end_sample": 200},)),
        evaluate_fn=lambda _session: {"candidates": []},
        context_tabs_fn=lambda _session, _request: {"status": "finished"},
        context_cache_root=tmp_path / "context-cache",
        patient_records={"labs": [], "meds": [], "visits": []},
    )
    # A live open has no dollar default. A numeric limit is what lets the first
    # open reach the mapping model and write the assignment cache.
    session.cost_limit_usd = 1.0
    return start_case_session(
        patient_id=PATIENT,
        signal_id=SIGNAL,
        graph_path=GRAPH,
        graph_root=graphs,
        signal_root=builtin,
        uploaded_root=uploaded,
        session=session,
        synchronous=True,
    )


def _hide_other_mapping_stores(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the assignment cache. Drop the stores a second mapping would hit."""
    import mapping.paths as mapping_paths
    from app.mapping_service import set_artifact_root

    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract-second")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve-second")
    set_artifact_root(tmp_path / "artifacts-second")


def test_second_case_open_makes_zero_mapping_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.case_session import clear_case_sessions
    from app.mapping_service import set_artifact_root
    from app.patient_assignment_cache import load_assignment_cache
    from app.patients import add_patient_documents

    graphs, builtin, uploaded = _isolate(monkeypatch, tmp_path)
    _graph(graphs)
    _recording(uploaded)
    add_patient_documents(builtin, uploaded, PATIENT, [("note.txt", QUOTE.encode())])
    seen = _install_model(monkeypatch)
    try:
        first = _open(graphs, builtin, uploaded, tmp_path)
        assert first.stages["mapping"]["state"] == "done", first.stages["mapping"]
        assert first.patient_values.get("age") == 70
        assert seen["mapping_factories"] >= 1
        assert seen["generations"] > 0
        cached = load_assignment_cache(GRAPH, PATIENT, SIGNAL)
        assert cached is not None
        assert cached.get("mapping_complete") is not True
        assert cached.get("status") == "ok"
        factories = seen["mapping_factories"]
        generations = seen["generations"]

        clear_case_sessions()
        _hide_other_mapping_stores(monkeypatch, tmp_path)
        second = _open(graphs, builtin, uploaded, tmp_path)
        assert second.id != first.id
        assert second.stages["mapping"]["state"] == "done", second.stages["mapping"]
        assert second.patient_values.get("age") == 70
        assert seen["mapping_factories"] == factories
        assert seen["generations"] == generations
    finally:
        set_artifact_root(None)
        clear_case_sessions()
