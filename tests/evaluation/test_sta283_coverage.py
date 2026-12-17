"""STA-283: evaluation setup lists dataset labels the chosen KB cannot diagnose."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.kb_identity import stamp_completed_run
from evaluation.coverage import coverage_report, label_coverage
from evaluation.scoring import ExpectedLabel, subtype_index_from_graph
from evaluation.datasets import DatasetStore

_GRAPHML = """<?xml version="1.0"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="type" for="node" attr.name="type" attr.type="string"/>
  <key id="Name" for="node" attr.name="Name" attr.type="string"/>
  <graph edgedefault="directed">
    <node id="age"><data key="type">Patient</data><data key="Name">Age</data></node>
    <node id="STEMI"><data key="type">Diagnosis</data><data key="Name">STEMI</data></node>
  </graph>
</graphml>
"""


def write_dataset(root: Path, name: str, records: list[tuple[str, list[dict[str, str]]]]) -> list[str]:
    ds = root / name
    ds.mkdir(parents=True, exist_ok=True)
    (ds / "dataset.json").write_text(
        json.dumps({"schema": 1, "name": name, "title": name, "patient_id_column": None, "split": None}),
        encoding="utf-8",
    )
    rows = ["record_id,age,sex"]
    ids: list[str] = []
    for index, (record_id, diagnoses) in enumerate(records):
        rows.append(f"{record_id},{40 + index},M")
        rec = ds / "records" / record_id
        rec.mkdir(parents=True, exist_ok=True)
        np.save(rec / "signal.npy", np.arange(16, dtype=np.float64).reshape(2, 8) + index)
        (rec / "label.json").write_text(
            json.dumps({
                "fs": 100,
                "n_samples": 8,
                "channels": ["I", "II"],
                "dataset": name,
                "record_id": record_id,
                "diagnoses": diagnoses,
                "delineation": {"I": {"p": [1]}},
            }),
            encoding="utf-8",
        )
        (rec / "context.txt").write_text(f"age: {40 + index}\n", encoding="utf-8")
        ids.append(f"dataset:{name}/{record_id}")
    (ds / "records.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return ids


def write_kb(graph_root: Path, run_id: str) -> str:
    run = graph_root / run_id
    run.mkdir(parents=True, exist_ok=True)
    (run / "Graph.graphml").write_text(_GRAPHML, encoding="utf-8")
    (run / "continuation.json").write_text(
        json.dumps({"status": "completed", "agent_name": "V2"}),
        encoding="utf-8",
    )
    (run / "run_manifest.json").write_text(
        json.dumps({"status": "completed", "extra": {"selection_hash": "a" * 64}}), encoding="utf-8"
    )
    scripts = run / "ecg_scripts"
    scripts.mkdir(exist_ok=True)
    (scripts / "rule.py").write_text("# base\n", encoding="utf-8")
    stamp_completed_run(run)
    return f"{run_id}/Graph.graphml"


def _snapshot(root: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    if not root.is_dir():
        return rows
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows[path.relative_to(root).as_posix()] = digest
    return rows


def _graph(names: list[str]) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("age", type="Patient")
    for name in names:
        graph.add_node(name, type="Diagnosis")
    return graph


def _write_dx_kb(graph_root: Path, run_id: str, names: list[str]) -> str:
    run = graph_root / run_id
    run.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(_graph(names), run / "Graph.graphml")
    return f"{run_id}/Graph.graphml"


def _index(names: list[str]):
    return subtype_index_from_graph(_graph(names), "")


def test_uncovered_labels_counts_skip_covered_and_follow_kb(tmp_path: Path) -> None:
    write_dataset(
        tmp_path,
        "tiny",
        [
            ("r1", [{"label": "STEMI"}]),
            ("r2", [{"label": "STEMI"}, {"label": "LBBB"}]),
            ("r3", [{"label": "LBBB"}]),
        ],
    )
    before = _snapshot(tmp_path)
    store = DatasetStore(tmp_path)

    stemi_only = coverage_report(_graph(["STEMI"]), store, ["tiny"], _index(["STEMI"]))
    assert stemi_only["uncovered"] == [
        {"dataset": "tiny", "group": "", "diagnosis": "LBBB", "record_count": 2, "covered_strict": False, "covered_lenient": False},
    ]
    assert all(row["diagnosis"] != "STEMI" for row in stemi_only["uncovered"])

    lbbb_only = coverage_report(_graph(["LBBB"]), store, ["tiny"], _index(["LBBB"]))
    assert lbbb_only["uncovered"] == [
        {"dataset": "tiny", "group": "", "diagnosis": "STEMI", "record_count": 2, "covered_strict": False, "covered_lenient": False},
    ]
    assert all(row["diagnosis"] != "LBBB" for row in lbbb_only["uncovered"])

    both = label_coverage(
        ["STEMI", "LBBB"],
        {"tiny": {ExpectedLabel("STEMI", "", "tiny"): 2, ExpectedLabel("LBBB", "", "tiny"): 2}},
        _index(["STEMI", "LBBB"]),
    )
    assert [row["diagnosis"] for row in both] == ["LBBB", "STEMI"]
    assert all(row["covered_strict"] and row["covered_lenient"] for row in both)
    assert _snapshot(tmp_path) == before


def test_http_coverage_changes_with_kb_and_does_not_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.config import settings
    from app.main import app

    graphs = tmp_path / "graphs"
    datasets = tmp_path / "datasets"
    graphs.mkdir()
    datasets.mkdir()
    monkeypatch.setattr(settings, "graph_root", graphs)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", datasets)

    write_kb(graphs, "kb_a")
    _write_dx_kb(graphs, "kb_b", ["LBBB"])
    write_dataset(
        datasets,
        "tiny",
        [
            ("r1", [{"label": "STEMI"}]),
            ("r2", [{"label": "LBBB"}]),
            ("r3", [{"label": "LBBB"}]),
        ],
    )
    before = _snapshot(datasets)
    client = TestClient(app)

    stemi_kb = client.get(
        "/api/evaluation/coverage",
        params={"kb": "kb_a/Graph.graphml", "datasets": "tiny"},
    )
    assert stemi_kb.status_code == 200
    assert stemi_kb.json()["uncovered"] == [
        {"dataset": "tiny", "group": "", "diagnosis": "LBBB", "record_count": 2, "covered_strict": False, "covered_lenient": False},
    ]

    lbbb_kb = client.get(
        "/api/evaluation/coverage",
        params={"kb": "kb_b/Graph.graphml", "datasets": "tiny"},
    )
    assert lbbb_kb.status_code == 200
    assert lbbb_kb.json()["uncovered"] == [
        {"dataset": "tiny", "group": "", "diagnosis": "STEMI", "record_count": 1, "covered_strict": False, "covered_lenient": False},
    ]
    assert _snapshot(datasets) == before
    assert not any(path.name == "label.json" and "kb" in path.read_text(encoding="utf-8").lower()
                   for path in datasets.rglob("label.json"))
