"""STA-377 and STA-378 through the real job, HTTP show, and CLI show."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from tests.evaluation.test_sta375_foundation import QUOTE, _agents, _graph, _isolate

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _spike() -> np.ndarray:
    matrix = np.zeros((12, 40), dtype=np.float32)
    matrix[:, 20] = 1.0
    return matrix


class _Algo:
    def __init__(self, seen: list) -> None:
        self.seen = seen
        self.calls = 0

    def delineate(self, signal):
        self.calls += 1
        self.seen.append(signal)
        beat = HeartbeatRecord(
            beat_id=1,
            boundary=BeatBoundary(start=0, end=20),
            leads={"II": {"R_peaks": 8}},
        )
        return signal, [beat]


def _record(datasets: Path, name: str, diagnoses: list[dict], text: str = QUOTE) -> None:
    record = datasets / "synth" / "records" / name
    record.mkdir(parents=True, exist_ok=True)
    np.save(record / "signal.npy", _spike())
    (record / "label.json").write_text(json.dumps({
        "fs": 500,
        "n_samples": 40,
        "channels": LEADS,
        "dataset": "synth",
        "record_id": name,
        "expert_fiducials": "EXPERT-FIDUCIAL-MARKER",
        "diagnoses": diagnoses,
    }), encoding="utf-8")
    if text:
        (record / "context.txt").write_text(text, encoding="utf-8")
    elif (record / "context.txt").is_file():
        (record / "context.txt").unlink()


def _catalog(datasets: Path, names: list[str]) -> None:
    (datasets / "synth").mkdir(parents=True, exist_ok=True)
    (datasets / "synth" / "records.csv").write_text("record_id\n" + "\n".join(names) + "\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")


def _mapper():
    return ScriptedChatModel(responses=[
        ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
        ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s"),
        ai_stop("done"),
    ])


def _run(tmp_path: Path, manifest: dict, cells: list[dict], *, limit: float | None = 1.0):
    from app.evaluation_job import start_job

    return start_job(
        cells,
        setup_id=manifest["setup_id"],
        delineator=None,
        cost_limit_usd=limit,
        splits={},
        kb="demo.graphml",
        graph_root=tmp_path / "graphs",
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        pinned_setup=manifest,
    )


def test_kb_quality_keeps_hard_positives_and_kleene_or() -> None:
    from evaluation.diagnosis_metrics import project_paths, resolve_label, table
    from evaluation.scoring import SubtypeIndex, subtype_index_from_graph
    import networkx as nx

    rows = [
        {"diagnosis": "Dx", "truth": "positive", "prediction": "present"},
        {"diagnosis": "Dx", "truth": "positive", "prediction": "absent"},
        {"diagnosis": "Dx", "truth": "positive", "prediction": "unknown"},
        {"diagnosis": "Dx", "truth": "positive", "prediction": "uncovered"},
        {"diagnosis": "Dx", "truth": "negative", "prediction": "present"},
        {"diagnosis": "Dx", "truth": "negative", "prediction": "absent"},
        {"diagnosis": "Dx", "truth": "negative", "prediction": "unknown"},
        {"diagnosis": "Dx", "truth": "unknown", "prediction": "present"},
    ]
    quality = table(rows)["diagnoses"][0]
    strict, lenient = quality["strict"], quality["lenient"]
    assert strict == lenient
    assert strict["tp"] == strict["fp"] == strict["fn"] == strict["tn"] == 1
    assert strict["evaluable_pairs"] == 4
    assert strict["precision"] == strict["recall"] == strict["accuracy"] == 0.5
    assert quality["positive_support"] == 4
    assert strict["detection"] == 0.25
    assert strict["coverage"] == 0.5
    assert quality["uncovered_positive"] == 1
    empty = table([{"diagnosis": "Empty", "truth": "negative", "prediction": "unknown"}])["diagnoses"][0]
    assert empty["strict"]["precision"] is None

    assert project_paths([True, None]) == "present"
    assert project_paths([False, None]) == "unknown"
    assert project_paths([False, False]) == "absent"
    assert project_paths([]) == "uncovered"

    graph = nx.DiGraph()
    graph.add_node("A", type="Diagnosis", Name="Shared")
    graph.add_node("B", type="Diagnosis", Name="Shared")
    index = subtype_index_from_graph(graph, "")
    assert resolve_label("Shared", index)[0]["status"] == "unmapped"
    exact = SubtypeIndex()
    exact.ids = {"Parent"}
    exact.alias = {"Parent name": "Parent"}
    [by_id] = resolve_label("Parent", exact)
    assert by_id["node_id"] == "Parent" and by_id["via"] == "node"
    [by_alias] = resolve_label("Parent name", exact)
    assert by_alias["via"] == "alias" and by_alias["strict"] and by_alias["lenient"]


def test_agreement_unknown_is_excluded_from_the_public_summary(tmp_path: Path) -> None:
    from evaluation.arm_agreement import paired_agreement
    from evaluation.experiment_arms import arm_specs

    unknown = paired_agreement([
        {"reference": "present", "other": "unknown"},
        {"reference": "missing", "other": "absent"},
    ])
    assert unknown["evaluable_pairs"] == 0
    assert unknown["agreement"] is None
    assert unknown["both_absent"] == 0
    specs = arm_specs()
    assert len(specs) == 6
    assert {item["strategy"] for item in specs} == {"GroundTruthLudb", "NeurokitDwt", "OpenEcg"}
    assert not (tmp_path / "unused").exists()


def test_free_profile_blocks_a_mapping_miss_without_a_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _record(datasets, "rec1", [{"id": "dx", "label": "N"}])
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    manifest = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator="GroundTruthLudb",
        reasoning=False,
        preclose_enabled=False,
        execution_profile="free",
        dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    chats: list[str] = []

    def refuse(*_args, **_kwargs):
        chats.append("call")
        raise AssertionError("free profile called a model")

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Algo([]), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", refuse)
    outcome = _run(tmp_path, manifest, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    assert outcome["tests"][0]["status"] == "incomplete"
    assert "mapping required" in str(outcome["tests"][0].get("failure") or "")
    assert chats == []
    assert outcome["tests"][0]["usage"]["usd"] is None


def test_two_kb_comparison_rejects_a_different_cohort() -> None:
    from evaluation.diagnosis_metrics import cohort_compatible

    left = {"dataset_namespace": "synth", "import_fingerprint": "a", "split_fingerprint": "b", "delineator": {"strategy": "GroundTruthLudb"}}
    right = dict(left)
    right["import_fingerprint"] = "c"
    assert cohort_compatible(left, {**left}) is None
    assert "import_fingerprint" in str(cohort_compatible(left, right))


def test_delineation_experiments_import_does_not_pull_pandas() -> None:
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    code = (
        "import evaluation.delineation_experiments as experiments, sys; "
        "assert 'pandas' not in sys.modules; "
        "assert not hasattr(experiments, 'run_experiment'); "
        "assert hasattr(experiments, '_run_experiment')"
    )
    env = dict(**{key: value for key, value in __import__("os").environ.items()})
    env["PYTHONPATH"] = str(root / "src")
    result = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_offset_loop_command_refuses() -> None:
    from evaluation.delineation_experiments import main

    assert main(["run", "--run-id", "retired"]) == 2
    source = (Path(__file__).resolve().parents[2] / "src/evaluation/delineation_experiments.py").read_text(encoding="utf-8")
    assert "def run_experiment(" not in source
    assert "The offset and Prominence loop is retired" in source

