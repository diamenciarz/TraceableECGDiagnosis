"""STA-271 sentinel tests: label.json ground truth never reaches the agent."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from fastapi import HTTPException

from app.annotations import annotations_document_for_signal
from app.config import settings
import app.reasoning_service  # noqa: F401  binds seed helpers
from app.patients import list_patients
from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME
from symptom_detection.signal_eval import reasoning_label_opt_in, session_documents
from kb.qualifier_context import REASONING_LABEL_KEYS
from reasoning.case_id import opaque_case_id
from reasoning.pack import build_case_pack

SENTINEL_DX = "SENTINELDIAGNOSISLEAK"
SENTINEL_EVENT = "SENTINELEVENTLABELX"
SENTINEL_REGION = "SENTINELREGIONLABEL"
SENTINEL_GT = "SENTINELGROUNDTRUTHX"
SENTINEL_ARTERY = "SENTINELARTERYTOKEN"
SENTINEL_DOC = "SENTINELDOCUMENTNAME"
GROUP = "SENTINELDS"
RECORD = "SENTINELREC"
SIGNAL_ID = f"dataset:{GROUP}/{RECORD}"
SENTINELS = (
    SENTINEL_DX,
    SENTINEL_EVENT,
    SENTINEL_REGION,
    SENTINEL_GT,
    SENTINEL_ARTERY,
    SENTINEL_DOC,
    GROUP,
    RECORD,
    SIGNAL_ID,
)


def _sentinel_label() -> dict:
    return {
        "fs": 500,
        "n_samples": 64,
        "channels": [
            "I", "II", "III", "aVR", "aVL", "aVF",
            "V1", "V2", "V3", "V4", "V5", "V6",
        ],
        "diagnoses": [{"label": SENTINEL_DX}],
        "events": [{"label": SENTINEL_EVENT, "sample": 4}],
        "regions": [{"label": SENTINEL_REGION, "start_sample": 0, "end_sample": 8}],
        "ground_truth": {"report": SENTINEL_GT, "occlusion": SENTINEL_GT},
        "territories": [{"artery": SENTINEL_ARTERY, "start_sample": 0, "end_sample": 8}],
        "documents": [{"name": SENTINEL_DOC, "link": f"/tmp/{SENTINEL_DOC}.pdf"}],
        "dataset": GROUP,
        "record_id": RECORD,
    }


def _write_sentinel_recording(uploaded: Path) -> Path:
    folder = uploaded / GROUP / RECORD
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / SIGNAL_FILENAME, np.zeros((12, 64), dtype=np.float32))
    (folder / LABEL_FILENAME).write_text(json.dumps(_sentinel_label()), encoding="utf-8")
    (folder / "context.txt").write_text("age: 43\nsex: male\n", encoding="utf-8")
    return folder


def _write_sentinel_dataset(datasets: Path) -> Path:
    """Current layout: ``data/datasets/<ds>/{dataset.json,records.csv,records/<id>/}``."""
    root = datasets / GROUP
    folder = root / "records" / RECORD
    folder.mkdir(parents=True)
    (root / "dataset.json").write_text(
        json.dumps({"schema": 1, "name": GROUP, "title": "Sentinel"}),
        encoding="utf-8",
    )
    (root / "records.csv").write_text(
        f"record_id,rhythm\n{RECORD},{SENTINEL_DX}\n",
        encoding="utf-8",
    )
    np.save(folder / SIGNAL_FILENAME, np.zeros((12, 64), dtype=np.float32))
    (folder / LABEL_FILENAME).write_text(json.dumps(_sentinel_label()), encoding="utf-8")
    (folder / "context.txt").write_text("age: 43\nsex: male\n", encoding="utf-8")
    return folder


def _blob(labels: dict | None, documents: list | None, case_file: str = "") -> str:
    return json.dumps(
        {"labels": labels, "documents": documents, "case_file": case_file},
        default=str,
    )


def _assert_no_sentinels(blob: str, *, allow_signal_id: bool = False) -> None:
    blocked = SENTINELS if not allow_signal_id else tuple(
        item for item in SENTINELS if item not in {SIGNAL_ID, GROUP, RECORD}
    )
    for token in blocked:
        assert token not in blob, token


@pytest.fixture
def sentinel_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path | str]:
    uploaded = tmp_path / "uploaded"
    builtin = tmp_path / "builtin"
    graphs = tmp_path / "graphs"
    datasets = tmp_path / "datasets"
    uploaded.mkdir()
    builtin.mkdir()
    graphs.mkdir()
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "graph_root", graphs)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", datasets)
    _write_sentinel_dataset(datasets)
    list_patients(builtin, uploaded)
    graph = nx.DiGraph()
    graph.add_node("Dx", type="Diagnosis")
    graph_path = graphs / "leak.graphml"
    nx.write_graphml(graph, graph_path)
    return {
        "uploaded": uploaded,
        "builtin": builtin,
        "graphs": graphs,
        "graph_path": graph_path,
        "signal_id": SIGNAL_ID,
    }


def testsession_documents_and_opt_in_drop_label_sentinels(sentinel_case: dict) -> None:
    uploaded = Path(sentinel_case["uploaded"])
    builtin = Path(sentinel_case["builtin"])
    signal_id = str(sentinel_case["signal_id"])
    opt = reasoning_label_opt_in(signal_id, builtin, uploaded)
    assert set(opt) <= set(REASONING_LABEL_KEYS)
    docs = session_documents(signal_id, builtin, uploaded)
    _assert_no_sentinels(_blob(opt, docs), allow_signal_id=True)
    for item in docs:
        _assert_no_sentinels(json.dumps(item, default=str), allow_signal_id=True)


def test_three_reasoning_paths_omit_label_sentinels(
    sentinel_case: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    uploaded = Path(sentinel_case["uploaded"])
    builtin = Path(sentinel_case["builtin"])
    graphs = Path(sentinel_case["graphs"])
    graph_path = Path(sentinel_case["graph_path"])
    signal_id = str(sentinel_case["signal_id"])

    def boom(*_a: object, **_k: object) -> None:
        raise HTTPException(status_code=400, detail="no delineator in this test")

    monkeypatch.setattr("symptom_detection.signal_eval.get_delineator", boom)
    graph = nx.read_graphml(graph_path)
    captured: list[dict] = []

    def take(labels: dict | None, documents: list | None, case_id: str = "") -> dict:
        pack = build_case_pack(
            graph,
            visualization=[],
            labels=labels,
            documents=documents,
            signal_id=signal_id,
            fs=500,
            case_id=case_id,
        )
        captured.append({"labels": labels, "documents": documents, "case_file": pack["case_file"]})
        return pack

    from reasoning.seed import load_window_inputs

    seeded = load_window_inputs(
        graph_path="leak.graphml",
        recording_id=signal_id,
        slot_range="all",
        graph_root=graphs,
        signal_root=builtin,
        uploaded_root=uploaded,
    )
    take(seeded.labels, seeded.documents)

    overlay_labels = {
        "patient_values": {},
        **reasoning_label_opt_in(signal_id, builtin, uploaded),
    }
    overlay_docs = session_documents(signal_id, builtin, uploaded)
    take(overlay_labels, overlay_docs)

    class _Quiet:
        """No ``_clean_signal``: ``clean_channels`` returns the slice unchanged."""

    monkeypatch.setattr(
        "symptom_detection.signal_eval.get_delineator",
        lambda strategy=None: (_Quiet(), "quiet"),
    )

    from reasoning.rerun import CASE_STORE, load_rerun_window
    from reasoning.run_state import ReasoningRunState

    session_calls: list[str] = []
    real_session = session_documents

    def spy(sid: str, *args: object, **kwargs: object) -> list:
        session_calls.append(sid)
        return real_session(sid, *args, **kwargs)

    monkeypatch.setattr("symptom_detection.signal_eval.session_documents", spy)
    run_dir = tmp_path / "rerun"
    run_dir.mkdir()
    state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    with state.write("seed_case") as tx:
        tx.replace(
            CASE_STORE,
            {
                "signal_id": signal_id,
                "graph_path": "leak.graphml",
                "slot_range": "all",
                "recording": {"signal_id": signal_id},
            },
        )
    window = load_rerun_window(
        state,
        graph=graph,
        graph_root=graphs,
        signal_root=builtin,
        uploaded_root=uploaded,
        delineation_strategy=None,
    )
    assert window is not None
    assert session_calls == [signal_id]
    take(window.labels, window.documents)

    assert len(captured) == 3
    seed_src = Path("src/reasoning/seed.py").read_text(encoding="utf-8")
    overlay_src = Path("src/app/signal_service.py").read_text(encoding="utf-8")
    rerun_src = Path("src/reasoning/rerun.py").read_text(encoding="utf-8")
    assert "session_documents" in seed_src
    assert "agent_case_labels" in seed_src
    assert "session_documents" in overlay_src
    assert "load_agent_signal" in overlay_src
    assert "session_documents" in rerun_src
    assert "agent_case_labels" in rerun_src
    for record in captured:
        labels = record["labels"]
        assert isinstance(labels, dict)
        assert set(labels) <= {"patient_values", *REASONING_LABEL_KEYS}
        _assert_no_sentinels(_blob(labels, record["documents"], record["case_file"]), allow_signal_id=True)
        for token in (SENTINEL_DX, SENTINEL_EVENT, SENTINEL_REGION, SENTINEL_GT, SENTINEL_ARTERY, SENTINEL_DOC):
            assert token not in record["case_file"]

    # V6 (STA-280): Recording line uses a neutral case id, so the sentinel
    # signal_id must not appear. V5 still prints "Recording: <signal_id>" by
    # design; STA-271 does not remove that line.
    v5 = build_case_pack(
        graph,
        visualization=[],
        labels=overlay_labels,
        documents=overlay_docs,
        signal_id=signal_id,
        fs=500,
    )
    assert f"Recording: {signal_id}" in v5["case_file"]
    v6 = build_case_pack(
        graph,
        visualization=[],
        labels=overlay_labels,
        documents=overlay_docs,
        signal_id=signal_id,
        fs=500,
        case_id=opaque_case_id(tmp_path / "v6-run", signal_id),
    )
    assert SIGNAL_ID not in v6["case_file"]
    assert GROUP not in v6["case_file"]
    assert RECORD not in v6["case_file"]
    assert "Recording: case-" in v6["case_file"]


def test_annotations_document_does_not_copy_label_json(sentinel_case: dict) -> None:
    uploaded = Path(sentinel_case["uploaded"])
    builtin = Path(sentinel_case["builtin"])
    folder = _write_sentinel_recording(uploaded)
    (folder / "annotations.json").write_text(
        json.dumps({
            "schema": 1,
            "diagnoses": [{"label": "chest pain on admission"}],
            "events": [],
            "ranges": [],
        }),
        encoding="utf-8",
    )
    doc = annotations_document_for_signal(f"uploaded:{GROUP}/{RECORD}", builtin, uploaded)
    assert doc is not None
    blob = json.dumps(doc)
    for token in (SENTINEL_DX, SENTINEL_EVENT, SENTINEL_REGION, SENTINEL_GT, SENTINEL_ARTERY, SENTINEL_DOC):
        assert token not in blob
    assert "chest pain on admission" in doc["text"]
