"""STA-296 job cap, request file, and rerun-stopped, through start_job."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

from ecgpipeline.portable_paths import full_digest


def _write_record(root: Path, record_id: str) -> str:
    record = root / "synth" / "records" / record_id
    record.mkdir(parents=True, exist_ok=True)
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    np.save(record / "signal.npy", np.zeros((12, 40), dtype=np.float32))
    (record / "label.json").write_text(json.dumps({
        "fs": 500, "n_samples": 40, "channels": leads, "dataset": "synth", "record_id": record_id,
        "diagnoses": [{"id": "dx", "label": "N"}],
    }), encoding="utf-8")
    (record / "context.txt").write_text("Age is 70 years.\n", encoding="utf-8")
    return f"dataset:synth/{record_id}"


def test_request_json_rerun_and_unpriced_model(monkeypatch, tmp_path: Path) -> None:
    import ecgpipeline.paths as paths
    from app.evaluation_job import put_setup, start_job
    from evaluation.splits import save_split
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

    datasets = tmp_path / "datasets"
    monkeypatch.setattr(paths, "GENERATED_ROOT", tmp_path / "generated")
    monkeypatch.setattr(paths, "DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.ui_preferences.PREFERENCES_PATH", tmp_path / "prefs.json")
    monkeypatch.setattr("evaluation.splits.SPLITS_ROOT", tmp_path / "splits")
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "delin")
    from evaluation.datasets import DatasetSignalSource, DatasetStore
    import symptom_detection.signal_eval as signal_eval

    store = DatasetStore(datasets)
    monkeypatch.setattr(
        signal_eval,
        "_SOURCE_FOR",
        lambda sid, **kwargs: DatasetSignalSource(store),
    )
    signal_id = _write_record(datasets, "rec1")
    (datasets / "synth" / "records.csv").write_text("record_id\nrec1\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    graph = tmp_path / "graphs"
    graph.mkdir()
    import networkx as nx

    built = nx.DiGraph()
    built.add_node("age", type="Patient", datatype="number", Name="Age")
    nx.write_graphml(built, graph / "demo.graphml")
    (graph / "ecg_features").mkdir()
    (graph / "ecg_features" / "age.py").write_text("VALUE = 1\n", encoding="utf-8")
    saved = save_split("synth", ["rec1"], [])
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
        cohort_record_ids=[signal_id],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )

    def fill_delineation(**kwargs):
        cache = kwargs["cache"]
        cache.add_beats([HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=20), leads={"II": {"R_peaks": 10}})], 0, 40)

    monkeypatch.setattr("symptom_detection.signal_eval.fill_delineation", fill_delineation)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (object(), name))
    sends = {"n": 0}

    def fetch(url, key, timeout=20):
        del url, key, timeout
        return {"data": []}

    monkeypatch.setenv("API_KEY", "scripted")
    monkeypatch.setattr("ecgpipeline.llm_settings.catalog_get_json", fetch)
    import app.evaluation_cost as cost
    from ecgpipeline.paid_attempt import override_transport

    cost._PRICE_CACHE.clear()
    import openai

    module = next(candidate for name in ("httpx2", "httpx") if issubclass(openai.DefaultHttpxClient, (candidate := __import__(name)).Client))

    def handler(request):
        sends["n"] += 1
        return module.Response(200, json={"id": "x", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "no"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.3}})

    cells = [
        {"signal_id": signal_id, "step": "mapping", "force": True},
        {"signal_id": signal_id, "step": "rules", "force": True},
    ]
    with override_transport(lambda sync: module.MockTransport(handler)):
        result = start_job(
            cells,
            setup_id=manifest["setup_id"],
            delineator=None,
            cost_limit_usd=2,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )
    assert sends["n"] == 0
    blob = json.dumps(result)
    assert "price unknown: cannot reserve" in blob
    assert result.get("status") != "stopped_cost_cap"
    folder = Path(str(result.get("folder") or ""))
    stored = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    assert stored["cells"][0]["force"] is True
    assert "mapping" in stored["expanded"][signal_id]
    with pytest.raises(HTTPException, match="no stored request"):
        start_job(
            cells,
            setup_id=manifest["setup_id"],
            delineator=None,
            cost_limit_usd=2,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
            rerun_of=str(tmp_path / "generated" / "evaluation_setups" / "runs" / "missing-job"),
        )
    changed = dict(manifest)
    changed["setup_digest"] = full_digest({"other": True})
    with pytest.raises(HTTPException, match="setup or knowledge base changed"):
        start_job(
            cells,
            setup_id=manifest["setup_id"],
            delineator=None,
            cost_limit_usd=10,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=changed,
            rerun_of=str(folder),
        )


def test_cli_rerun_stopped_and_matcher_flags() -> None:
    from ecgpipeline.cli import build_parser

    parser = build_parser()
    commands = next(action for action in parser._actions if getattr(action, "dest", "") == "cmd")
    evaluate = commands.choices["evaluate"]
    evaluate_cmds = next(action for action in evaluate._actions if getattr(action, "dest", "") == "evaluate_cmd")
    run_help = evaluate_cmds.choices["run"].format_help()
    assert "--rerun-stopped" in run_help
    kb = commands.choices["kb"]
    kb_cmds = next(action for action in kb._actions if getattr(action, "dest", "") == "kb_cmd")
    compare_help = kb_cmds.choices["compare"].format_help()
    assert "--matcher" in compare_help
    assert "kb_matching-V1" in compare_help
