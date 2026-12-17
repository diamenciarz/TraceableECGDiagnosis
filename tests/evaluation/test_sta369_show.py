"""Two records through start_job, then HTTP and CLI show. Fake model only at the call boundary."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from tests.evaluation.test_sta375_f_review import LEADS, _spike
from tests.evaluation.test_sta375_foundation import _graph, _isolate

QUOTE = "Age is 70 years."
NOTE = "Plan: repeat troponin after the procedure."


def _label(record_id: str) -> str:
    return json.dumps({
        "fs": 500,
        "n_samples": 40,
        "channels": LEADS,
        "dataset": "synth",
        "record_id": record_id,
        "diagnoses": [{"id": "dx", "label": "N"}],
    })


def _write(datasets: Path, record_id: str) -> None:
    record = datasets / "synth" / "records" / record_id
    record.mkdir(parents=True)
    np.save(record / "signal.npy", _spike())
    (record / "label.json").write_text(_label(record_id), encoding="utf-8")
    (record / "context.txt").write_text(f"{QUOTE} {NOTE}\n", encoding="utf-8")


def _mapper() -> ScriptedChatModel:
    return ScriptedChatModel(responses=[
        ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
        ai_tool_call(
            "submit_value",
            {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]},
            call_id="s",
        ),
        ai_tool_call(
            "submit_context_note",
            {"text": NOTE, "quotes": [NOTE], "nodes": ["age"], "why_relevant": "pending test"},
            call_id="n",
        ),
        ai_stop("done"),
    ])


def test_start_job_then_http_and_cli_show_two_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup, start_job
    from app.main import app
    from evaluation.splits import save_split
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    (datasets / "synth").mkdir(parents=True)
    (datasets / "synth" / "records.csv").write_text("record_id\nrec1\nrec2\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    _write(datasets, "rec1")
    _write(datasets, "rec2")
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1", "rec2"], [])
    manifest = put_setup(
        {
            "patient_values": {"version": "V2", "model": "frozen-map"},
            "reasoning": {"version": "V9", "model": "frozen-reason"},
            "judge": {"version": "v1", "model": "frozen-judge"},
        },
        kb="demo.graphml",
        graph_root=graph,
        delineator="GroundTruthLudb",
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1", "dataset:synth/rec2"],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )

    class _Algo:
        def delineate(self, signal):
            beat = HeartbeatRecord(
                beat_id=1,
                boundary=BeatBoundary(start=0, end=20),
                leads={"II": {"R_peaks": 8}},
            )
            return signal, [beat]

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Algo(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    outcome = start_job(
        [
            {"signal_id": "dataset:synth/rec1", "step": "rules"},
            {"signal_id": "dataset:synth/rec2", "step": "rules"},
        ],
        setup_id=manifest["setup_id"],
        delineator=None,
        cost_limit_usd=1.0,
        splits={},
        kb="demo.graphml",
        graph_root=graph,
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        pinned_setup=manifest,
    )
    tests = outcome["tests"]
    assert len(tests) >= 2
    by_id = {row.get("record_id") or row.get("signal_id"): row for row in tests}
    assert "dataset:synth/rec1" in by_id or any("rec1" in str(key) for key in by_id)
    assert all(row.get("status") == "complete" for row in tests), tests

    folder = str(outcome.get("folder") or "")
    client = TestClient(app)
    shown = client.get("/api/evaluation/runs/show", params={"folder": folder})
    assert shown.status_code == 200
    body = shown.json()
    text = json.dumps(body)
    assert "rec1" in text and "rec2" in text

    from ecgpipeline.cli_eval import cmd_evaluate_show
    import argparse

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cmd_evaluate_show(argparse.Namespace(folder=folder, json=True))
    assert code == 0
    cli = buf.getvalue()
    assert "rec1" in cli and "rec2" in cli
