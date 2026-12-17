"""STA-295: evaluation code uses the fixed setup and never reads the active KB."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.active_kb import save_active_kb
from app.evaluation_service import list_evaluation_coverage
from evaluation.coverage import coverage_report
from evaluation.scoring import subtype_index_from_graph
from evaluation.datasets import DatasetStore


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
from tests.test_package_layers import (
    evaluation_active_kb_leaks,
    evaluation_active_kb_violations,
)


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


def _two_dataset_store(root: Path) -> DatasetStore:
    write_dataset(
        root,
        "picked",
        [("r1", [{"label": "LBBB"}])],
    )
    write_dataset(
        root,
        "other",
        [("r2", [{"label": "Flutter"}])],
    )
    return DatasetStore(root)


def test_coverage_skips_unpicked_dataset_and_warns_on_picked(tmp_path: Path) -> None:
    store = _two_dataset_store(tmp_path)
    setup_graph = _graph(["STEMI"])
    report = coverage_report(setup_graph, store, ["picked"], subtype_index_from_graph(setup_graph, ""))
    assert report["uncovered"] == [
        {"dataset": "picked", "group": "", "diagnosis": "LBBB", "record_count": 1, "covered_strict": False, "covered_lenient": False},
    ]
    assert all(row["dataset"] != "other" for row in report["uncovered"])
    assert all(row["diagnosis"] != "Flutter" for row in report["uncovered"])


def test_coverage_uses_setup_kb_not_active(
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
    active_path = tmp_path / "active_kb.json"
    monkeypatch.setattr("app.active_kb.SETTINGS_PATH", active_path)

    write_dataset(
        datasets,
        "tiny",
        [
            ("r1", [{"label": "LBBB"}]),
            ("r2", [{"label": "Flutter"}]),
        ],
    )
    setup_kb = _write_dx_kb(graphs, "kb_setup", ["STEMI"])
    active_kb = _write_dx_kb(graphs, "kb_active", ["STEMI", "LBBB", "Flutter"])
    save_active_kb(active_kb, graphs, active_path)

    picked_only = list_evaluation_coverage(
        setup_kb,
        ["tiny"],
        graph_root=graphs,
        datasets_root=datasets,
    )
    assert picked_only["uncovered"] == [
        {"dataset": "tiny", "group": "", "diagnosis": "Flutter", "record_count": 1, "covered_strict": False, "covered_lenient": False},
        {"dataset": "tiny", "group": "", "diagnosis": "LBBB", "record_count": 1, "covered_strict": False, "covered_lenient": False},
    ]

    client = TestClient(app)
    response = client.get(
        "/api/evaluation/coverage",
        params={"kb": setup_kb, "datasets": "tiny"},
    )
    assert response.status_code == 200
    assert response.json()["uncovered"] == picked_only["uncovered"]

    skipped_other = coverage_report(
        _graph(["STEMI"]),
        DatasetStore(datasets),
        ["tiny"],
        subtype_index_from_graph(_graph(["STEMI"]), ""),
    )
    write_dataset(datasets, "other", [("r3", [{"label": "AVB"}])])
    still = coverage_report(
        _graph(["STEMI"]),
        DatasetStore(datasets),
        ["tiny"],
        subtype_index_from_graph(_graph(["STEMI"]), ""),
    )
    assert still == skipped_other
    assert all(row["dataset"] != "other" for row in still["uncovered"])
    assert all(row["diagnosis"] != "AVB" for row in still["uncovered"])


def test_layer_check_fails_on_injected_active_kb_read(tmp_path: Path) -> None:
    offending = tmp_path / "app" / "evaluation_job.py"
    offending.parent.mkdir(parents=True)
    offending.write_text(
        "from app.active_kb import active_kb_info\n"
        "def plan():\n"
        "    return active_kb_info()\n",
        encoding="utf-8",
    )
    leaks = evaluation_active_kb_leaks(offending.read_text(encoding="utf-8"))
    assert "from app.active_kb import ..." in leaks
    assert "from app.active_kb import active_kb_info" in leaks
    assert "call active_kb_info" in leaks
    assert evaluation_active_kb_violations([offending])

    cli_offending = tmp_path / "ecgpipeline" / "cli_eval.py"
    cli_offending.parent.mkdir(parents=True)
    cli_offending.write_text(
        "from app.active_kb import active_kb_info\n"
        "def cmd_evaluate_run(args):\n"
        "    return active_kb_info()\n",
        encoding="utf-8",
    )
    cli_leaks = evaluation_active_kb_leaks(cli_offending.read_text(encoding="utf-8"))
    assert "from app.active_kb import ..." in cli_leaks
    assert "from app.active_kb import active_kb_info" in cli_leaks
    assert "call active_kb_info" in cli_leaks
    assert evaluation_active_kb_violations([cli_offending])


def test_layer_check_passes_on_fixed_tree() -> None:
    assert evaluation_active_kb_violations() == []
