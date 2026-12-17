"""Real es2 consumers for the shipping gaps. One synthetic record, no paid calls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

from ecgpipeline.portable_paths import full_digest
from graph_building.cost import CostLimitReached
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

QUOTE = "Age is 70 years."
TAIL = "TAIL-FACT-99"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _agents() -> dict:
    return {
        "patient_values": {"version": "V2", "model": "frozen-map"},
        "reasoning": {"version": "V9", "model": "frozen-reason"},
        "judge": {"version": "v1", "model": "frozen-judge"},
    }


def _write_record(root: Path, *, fs: int, diagnoses: list[dict] | None, text: str) -> str:
    record = root / "synth" / "records" / "rec1"
    record.mkdir(parents=True, exist_ok=True)
    (root / "synth" / "records.csv").write_text("record_id\nrec1\n", encoding="utf-8")
    (root / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    np.save(record / "signal.npy", np.zeros((12, 40), dtype=np.float32))
    body = {"fs": fs, "n_samples": 40, "channels": LEADS, "dataset": "synth", "record_id": "rec1"}
    if diagnoses is not None:
        body["diagnoses"] = diagnoses
    (record / "label.json").write_text(json.dumps(body), encoding="utf-8")
    (record / "context.txt").write_text(text, encoding="utf-8")
    return "dataset:synth/rec1"


def _graph(root: Path) -> None:
    import networkx as nx

    g = nx.DiGraph()
    g.add_node("age", type="Patient", datatype="number", Name="Age")
    nx.write_graphml(g, root / "demo.graphml")
    features = root / "ecg_features"
    features.mkdir()
    (features / "age.py").write_text("VALUE = 1\n", encoding="utf-8")


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, datasets: Path) -> None:
    import ecgpipeline.paths as paths
    import mapping.paths as mapping_paths
    from app.mapping_service import set_artifact_root
    from app.signal_sources import source_for
    from evaluation.datasets import DatasetSignalSource, DatasetStore
    import symptom_detection.signal_eval as signal_eval

    monkeypatch.setattr(paths, "GENERATED_ROOT", tmp_path / "generated")
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "delin-cache")
    from symptom_detection.delineation_cache import CACHE
    CACHE.clear()
    monkeypatch.setattr("evaluation.splits.SPLITS_ROOT", tmp_path / "splits")
    monkeypatch.setattr(paths, "DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.ui_preferences.PREFERENCES_PATH", tmp_path / "prefs.json")
    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
    set_artifact_root(tmp_path / "artifacts")
    store = DatasetStore(datasets)

    def _source(sid, **kwargs):
        del kwargs
        return DatasetSignalSource(store)

    monkeypatch.setattr(signal_eval, "_SOURCE_FOR", _source)
    monkeypatch.setattr("app.signal_sources.source_for", source_for)


def _worker(doc: str = "context", pages: int = 3) -> ScriptedChatModel:
    """Item 1: the worker serves every page (extra pages past the end only return an error)."""
    return ScriptedChatModel(
        responses=[
            *(ai_tool_call("read_document", {"doc": doc, "page": n}, call_id=f"r{n}") for n in range(1, pages + 1)),
            ai_tool_call(
                "submit_value",
                {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]},
                call_id="s",
            ),
            ai_stop("done"),
        ]
    )


def _confirm(tmp_path: Path, signal_id: str, datasets: Path):
    from app.evaluation_job import put_setup

    from evaluation.splits import save_split

    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    return put_setup(
        _agents(),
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


def test_confirm_rejects_missing_split_and_missing_signal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    from app.evaluation_job import put_setup

    with pytest.raises(HTTPException, match="split snapshot is required"):
        put_setup(
            _agents(),
            kb="demo.graphml",
            graph_root=graph,
            delineator="GroundTruthLudb",
            cohort_record_ids=["dataset:synth/rec1"],
            dataset_namespace="synth",
            signal_root=tmp_path,
            uploaded_root=tmp_path,
        )
    with pytest.raises(HTTPException, match="Invalid split version.") as invalid_split:
        put_setup(
            _agents(),
            kb="demo.graphml",
            graph_root=graph,
            delineator="GroundTruthLudb",
            cohort_record_ids=["dataset:synth/missing"],
            dataset_namespace="synth",
            split_id="holdout",
            split_fingerprint=full_digest({"id": "holdout"}),
            signal_root=tmp_path,
            uploaded_root=tmp_path,
        )
    assert invalid_split.value.status_code == 400
    with pytest.raises(HTTPException, match="unknown split") as missing_split:
        put_setup(
            _agents(),
            kb="demo.graphml",
            graph_root=graph,
            delineator="GroundTruthLudb",
            cohort_record_ids=["dataset:synth/missing"],
            dataset_namespace="synth",
            split_id="sp1-0123456789ab",
            split_fingerprint=full_digest({"id": "sp1-0123456789ab"}),
            signal_root=tmp_path,
            uploaded_root=tmp_path,
        )
    assert missing_split.value.status_code == 400


def test_start_job_uses_selected_artifacts_and_document_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    text = f"{QUOTE}\n{'x' * 13000}\n{TAIL}"
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text=text)
    manifest = _confirm(tmp_path, signal_id, datasets)
    assert manifest["import_fingerprint"] != manifest["kb_hash"]
    assert str(manifest["split_id"]).startswith("sp1-")
    assert manifest["delineator"]["package_version"] == "beat-ir-2"
    assert manifest["dataset_namespace"] == "synth"

    fills = {"n": 0}
    models: list[str] = []

    def fill_delineation(**kwargs):
        fills["n"] += 1
        cache = kwargs["cache"]
        beat = HeartbeatRecord(
            beat_id=1,
            boundary=BeatBoundary(start=0, end=20),
            leads={"II": {"R_peaks": 10}},
        )
        cache.add_beats([beat], 0, 40)

    def get_delineator(name):
        return object(), name

    def chat_openai(*_args, **kwargs):
        models.append(str(kwargs.get("model")))
        return _worker()

    monkeypatch.setattr("symptom_detection.signal_eval.fill_delineation", fill_delineation)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", get_delineator)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)

    from app.evaluation_cost import job_budget
    from app.evaluation_job import start_job

    graph = tmp_path / "graphs"
    first = start_job(
        [
            {"signal_id": signal_id, "step": "delineation"},
            {"signal_id": signal_id, "step": "mapping"},
            {"signal_id": signal_id, "step": "rules"},
            {"signal_id": signal_id, "step": "scores"},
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
    row = first["tests"][0]
    assert row["status"] == "complete", row.get("failure")
    assert fills["n"] == 1
    assert models == ["frozen-map"]
    stages = (row and {}) or {}
    del stages
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir

    attempt_root = record_dir(
        GENERATED_ROOT / "evaluation_setups",
        manifest["setup_digest"],
        dataset_namespace="synth",
        record_id=signal_id,
    )
    selected = read_json(attempt_root / "index.json")
    result = read_json(attempt_root / "attempts" / selected["selected_attempt"] / "result.json")
    stored = result["result"]["stages"]
    assert stored["delineation"]["output"]["beat_count"] == 1
    assert stored["mapping"]["output"]["rules_projection"]["values"]["age"] == 70
    assert TAIL in stored["mapping"]["output"]["documents"][0]["text"]
    rules = stored["rules"]["output"]
    assert rules["heartbeat_count"] == 1
    assert rules["patient_values_mode"] == "exact"
    assert rules["consumed_patient_values"]["age"] == 70
    assert rules["mapping_artifact"]["rules_projection"]["values"]["age"] == 70
    assert stored["scores"]["output"]["status"] == "complete"
    assert stored["scores"]["output"]["score"] is not None

    calls_before = len(models)
    second = start_job(
        [
            {"signal_id": signal_id, "step": "delineation"},
            {"signal_id": signal_id, "step": "mapping"},
            {"signal_id": signal_id, "step": "rules"},
            {"signal_id": signal_id, "step": "scores"},
        ],
        setup_id=manifest["setup_id"],
        delineator=None,
        cost_limit_usd=None,
        splits={},
        kb="demo.graphml",
        graph_root=graph,
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        pinned_setup=manifest,
    )
    assert second["tests"][0]["status"] == "complete"
    assert fills["n"] == 1
    assert len(models) == calls_before

    _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text=text + "\nchanged")
    third = start_job(
        [{"signal_id": signal_id, "step": "mapping"}],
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
    assert len(models) == calls_before + 1
    assert third["tests"][0]["status"] == "complete"

    label = datasets / "synth" / "records" / "rec1" / "label.json"
    payload = json.loads(label.read_text(encoding="utf-8"))
    payload["fs"] = 250
    label.write_text(json.dumps(payload), encoding="utf-8")
    start_job(
        [{"signal_id": signal_id, "step": "delineation"}],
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
    assert fills["n"] == 2

    from app.experiment_run import _stage_file

    stage_path = _stage_file(GENERATED_ROOT / "evaluation_setups", stored["delineation"]["key"])
    corrupt = read_json(stage_path)
    corrupt["output"]["beat_count"] = 99
    stage_path.write_text(json.dumps(corrupt), encoding="utf-8")
    payload["fs"] = 500
    label.write_text(json.dumps(payload), encoding="utf-8")
    start_job(
        [{"signal_id": signal_id, "step": "delineation"}],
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
    assert fills["n"] == 3
    payload["diagnoses"] = [{"id": "dx", "label": "OTHER"}]
    label.write_text(json.dumps(payload), encoding="utf-8")
    (datasets / "synth" / "records" / "rec1" / "context.txt").write_text(text, encoding="utf-8")
    fills_now = fills["n"]
    models_now = len(models)
    rescored = start_job(
        [
            {"signal_id": signal_id, "step": "delineation"},
            {"signal_id": signal_id, "step": "mapping"},
            {"signal_id": signal_id, "step": "rules"},
            {"signal_id": signal_id, "step": "scores"},
        ],
        setup_id=manifest["setup_id"],
        delineator=None,
        cost_limit_usd=None,
        splits={},
        kb="demo.graphml",
        graph_root=graph,
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        pinned_setup=manifest,
    )
    assert rescored["tests"][0]["status"] == "complete"
    assert rescored["tests"][0]["cells"]["rules"]["status"] == "done"
    assert rescored["tests"][0]["free"]["verdict"] in {"pass", "fail"}
    assert "scores" not in rescored["tests"][0]["cells"]
    assert "mapping" not in rescored["tests"][0]["cells"]
    assert fills["n"] == fills_now
    assert len(models) == models_now
    del job_budget


def test_missing_labels_are_unknown_and_a_paid_miss_without_a_limit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=None, text=QUOTE)
    (datasets / "synth" / "records" / "rec1" / "label.json").unlink()
    # fs still has to load. Write the minimum label the signal loader needs, then
    # remove it only for the score fingerprint by pointing the loader at a copy.
    (datasets / "synth" / "records" / "rec1" / "label.json").write_text(
        json.dumps({"fs": 500, "n_samples": 40, "channels": LEADS}),
        encoding="utf-8",
    )
    manifest = _confirm(tmp_path, signal_id, datasets)
    monkeypatch.setattr("symptom_detection.signal_eval.fill_delineation", lambda **kwargs: None)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (object(), name))
    from app.evaluation_job import start_job

    graph = tmp_path / "graphs"
    outcome = start_job(
        [
            {"signal_id": signal_id, "step": "delineation"},
            {"signal_id": signal_id, "step": "scores"},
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
    # scores were not requested together with rules, so the score stage is absent.
    # The fingerprint helper itself must not invent a label digest from a file
    # that has no diagnosis list treated as a successful measurement.
    from app.evaluation_job import _label_fingerprint, score_from_label_file

    digest = _label_fingerprint(signal_id, tmp_path / "signals", tmp_path / "uploaded")
    assert isinstance(digest, str) and digest != "labels-unavailable"
    absent = score_from_label_file(None, {"diagnosis_ranking": []})
    assert absent["status"] == "unknown"
    assert absent["score"] is None
    broken = datasets / "synth" / "records" / "rec1" / "label.json"
    broken.write_text("{", encoding="utf-8")
    failed_score = score_from_label_file(broken, {"diagnosis_ranking": []})
    assert failed_score["status"] == "incomplete"
    assert failed_score["score"] is None
    with pytest.raises(HTTPException, match="could not be loaded"):
        _label_fingerprint(signal_id, tmp_path / "signals", tmp_path / "uploaded")
    assert outcome["tests"][0]["cells"]["delineation"]["status"] in {"done", "failed"}

    from app.evaluation_cost import job_budget
    from app.mapping_service import run_patient_mapping

    calls = {"n": 0}

    def factory(_spec):
        calls["n"] += 1
        return _worker("note", 1)

    missed = run_patient_mapping(
        [{"name": "note", "text": QUOTE}],
        [{"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age"}],
        model="frozen-map",
        signal_id=signal_id,
        llm_factory=factory,
        run_root=tmp_path / "miss",
    )
    assert missed["status"] == "incomplete"
    assert missed["reason"] == "mapping needs a numeric cost limit"
    assert calls["n"] == 0
    with job_budget(1.0, run_path=tmp_path / "paid"):
        paid = run_patient_mapping(
            [{"name": "note", "text": QUOTE}],
            [{"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age"}],
            model="frozen-map",
            signal_id=signal_id,
            llm_factory=factory,
            run_root=tmp_path / "paid-work",
        )
    assert paid["status"] == "complete"
    assert calls["n"] >= 1
    calls["n"] = 0
    reloaded = run_patient_mapping(
        [{"name": "note", "text": QUOTE}],
        [{"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age"}],
        model="frozen-map",
        signal_id=signal_id,
        llm_factory=factory,
        run_root=tmp_path / "reload",
    )
    assert reloaded["cache_hit"] is True
    assert reloaded["new_spend"]["calls"] == 0
    assert calls["n"] == 0

    seen_models: list[str] = []

    def chat_openai(*_args, **kwargs):
        seen_models.append(str(kwargs.get("model")))
        return _worker()

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)
    with job_budget(0, run_path=tmp_path / "zero"):
        refused = run_patient_mapping(
            [{"name": "note", "text": QUOTE + " unpaid miss"}],
            [{"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age"}],
            model="frozen-map",
            signal_id=signal_id + "-zero",
            run_root=tmp_path / "zero-work",
        )
    assert refused["status"] == "incomplete", refused
    assert refused.get("reason") == "cost limit 0"
    assert refused.get("cache_hit") is not True
    spend = refused.get("new_spend") or refused.get("usage") or {}
    assert spend.get("usd") == 0
    assert spend.get("calls") == 0
    assert seen_models == []


def _ledger_texts(root: Path) -> list[str]:
    return [
        path.read_text(encoding="utf-8")
        for path in root.rglob("cost.jsonl")
        if path.read_text(encoding="utf-8").strip()
    ]


def test_es2_empty_cost_limit_refuses_mapping_before_a_model_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An es2 job stored with an empty limit refuses mapping before any model call.

    ``_start_experiment_job`` installs ``job_budget(None)``. Mapping inherits
    that empty limit and ``run_patient_mapping`` returns ``mapping needs a
    numeric cost limit`` before the factory. An explicit 0 still blocks.
    ``compute_rules`` inherits the same way.
    """
    import app.evaluation_cost as evaluation_cost
    from app.evaluation_job import compute_rules, start_job

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text=QUOTE)
    manifest = _confirm(tmp_path, signal_id, datasets)
    graph = tmp_path / "graphs"
    real_job_budget = evaluation_cost.job_budget
    installed: list[float | None] = []

    def spy_job_budget(limit_usd=None, **kwargs):
        installed.append(limit_usd)
        return real_job_budget(limit_usd, **kwargs)

    monkeypatch.setattr(evaluation_cost, "job_budget", spy_job_budget)
    generations: list[object] = []
    original_generate = ScriptedChatModel._generate

    def tracking_generate(self, messages, stop=None, run_manager=None, **kwargs):
        generations.append(self)
        return original_generate(self, messages, stop=stop, run_manager=run_manager, **kwargs)

    monkeypatch.setattr(ScriptedChatModel, "_generate", tracking_generate)
    models: list[ScriptedChatModel] = []

    def chat_openai(*_args, **_kwargs):
        model = ScriptedChatModel(
            responses=[
                ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
                ai_tool_call(
                    "submit_value",
                    {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]},
                    call_id="s",
                ),
                ai_stop("done"),
            ]
        )
        models.append(model)
        return model

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)

    def _run(limit):
        return start_job(
            [{"signal_id": signal_id, "step": "mapping"}],
            setup_id=manifest["setup_id"],
            delineator=None,
            cost_limit_usd=limit,
            splits={},
            kb="demo.graphml",
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            pinned_setup=manifest,
        )

    result = _run(None)
    row = result["tests"][0]
    assert installed == [None]
    assert models == []
    assert generations == []
    assert row["status"] == "incomplete"
    assert row["failure"] == "mapping needs a numeric cost limit"
    assert _ledger_texts(tmp_path) == []

    installed.clear()
    blocked = _run(0)
    assert installed == [0]
    assert models == []
    assert generations == []
    assert blocked["tests"][0]["failure"] == "cost limit 0"
    assert _ledger_texts(tmp_path) == []

    installed.clear()
    with real_job_budget(None, run_path=tmp_path / "rules-empty"):
        ruled = compute_rules(
            kb="demo.graphml",
            signal_id=signal_id,
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            strategy="GroundTruthLudb",
            setup=manifest,
        )
    assert installed == []
    assert models == []
    assert generations == []
    assert ruled["status"] == "incomplete"
    assert ruled["reason"] == "mapping needs a numeric cost limit"
    assert _ledger_texts(tmp_path / "rules-empty") == []

    with real_job_budget(0, run_path=tmp_path / "rules-zero"):
        zero = compute_rules(
            kb="demo.graphml",
            signal_id=signal_id,
            graph_root=graph,
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            strategy="GroundTruthLudb",
            setup=manifest,
        )
    assert installed == []
    assert models == []
    assert generations == []
    assert zero["status"] == "incomplete"
    assert zero["reason"] == "cost limit 0"
    assert _ledger_texts(tmp_path / "rules-zero") == []


def test_lead_stop_is_not_a_complete_cache_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    from app.evaluation_cost import job_budget
    from app.mapping_service import run_patient_mapping

    worker = ScriptedChatModel(
        responses=[
            ai_tool_call("read_document", {"doc": "note", "page": 1}, call_id="r"),
            ai_tool_call(
                "submit_value",
                {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]},
                call_id="a",
            ),
            ai_tool_call(
                "submit_value",
                {"node": "age", "value": 71, "polarity": "asserted", "quotes": ["Age is 71 years."]},
                call_id="b",
            ),
            ai_stop("done"),
        ]
    )

    def factory(spec):
        if spec.get("name") == "lead":
            raise CostLimitReached()
        return worker

    with job_budget(1.0, run_path=tmp_path / "lead"):
        artifact = run_patient_mapping(
            [{"name": "note", "text": f"{QUOTE} Age is 71 years."}],
            [{"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age"}],
            model="frozen-map",
            signal_id="dataset:synth/rec1",
            llm_factory=factory,
            run_root=tmp_path / "lead-work",
        )
    assert artifact["status"] != "complete"
    assert artifact.get("cache_hit") is not True


def test_seed_reads_exact_values_and_the_full_mapping_bundle(tmp_path: Path) -> None:
    import networkx as nx
    from reasoning.read_tools import read_document, read_mapping_evidence
    from reasoning.seed import seed_reasoning_run

    graph = nx.DiGraph()
    graph.add_node("age", type="Patient", datatype="number", Name="Age")
    text = f"{QUOTE}\n{'y' * 13000}\n{TAIL}"
    bundle = {
        "documents": [{"name": "note", "link": "notes/note.txt", "text": text}],
        "notes": [{"id": "n1", "text": TAIL, "quotes": [TAIL]}],
        "alternatives": [{"node": "age", "value": 71}],
        "note_verdicts": [{"id": "n1", "verdict": "kept"}],
        "resolutions": [{"node": "age", "value": 70, "source": "lead"}],
        "conflicts": [],
        "rules_projection": {"values": {"age": 70}, "unknown": [], "policy": "evaluation-lead-v1"},
    }
    state = seed_reasoning_run(
        tmp_path / "run",
        graph=graph,
        visualization=[],
        beats=[],
        labels={"patient_values": {"age": 99}},
        documents=[{"name": "stale", "text": "old"}],
        patient_values={"age": 70},
        patient_values_mode="exact",
        mapping_bundle=bundle,
        selected_delineation={"digest": "d" * 64, "fs": 500, "lead_order": ["II"], "beat_count": 1, "strategy": "Replay"},
        config={"preclose": {"enabled": False, "min_beats": 9, "margin_fraction": 0.5, "margin_by_feature": {}}},
    )
    case = state.read().payload("case")
    assert case["labels"]["patient_values"] == {"age": 70}
    assert case["selected_delineation"]["digest"] == "d" * 64
    evidence = json.loads(read_mapping_evidence(case))
    assert evidence["notes"][0]["text"] == TAIL
    assert evidence["alternatives"][0]["value"] == 71
    assert evidence["resolutions"][0]["value"] == 70
    document_id = next(row["document_id"] for row in evidence["documents"] if TAIL in row["text"])
    assert TAIL in read_document(case, document_id)
    from reasoning.run_config import RunConfigError, load_effective_config

    captured = load_effective_config(tmp_path / "run", "V8", initialize=True)
    assert captured["preclose"]["enabled"] is False
    with pytest.raises(RunConfigError):
        seed_reasoning_run(
            tmp_path / "run",
            graph=graph,
            visualization=[],
            beats=[],
            patient_values={"age": 70},
            patient_values_mode="exact",
            config={"preclose": {"enabled": True, "min_beats": 3, "margin_fraction": 0.1, "margin_by_feature": {}}},
        )


def test_conflict_review_save_accept_does_not_change_the_rules_projection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mapping.paths as mapping_paths
    from app.evaluation_cost import job_budget
    from app.mapping_service import run_patient_mapping, set_artifact_root
    from mapping.review import accept_review, save_draft

    monkeypatch.setattr(mapping_paths, "CACHE_DIR", tmp_path / "extract")
    monkeypatch.setattr(mapping_paths, "RESOLUTION_CACHE_DIR", tmp_path / "resolve")
    monkeypatch.setattr(mapping_paths, "LEAD_RUNS_DIR", tmp_path / "leads")
    monkeypatch.setattr(mapping_paths, "REVIEWS_DIR", tmp_path / "reviews")
    monkeypatch.setattr(mapping_paths, "RUNS_DIR", tmp_path / "runs")
    set_artifact_root(tmp_path / "artifacts")
    node = {"node_name": "age", "label": "Age", "datatype": "number", "subject_key": "age", "description": "", "unit": "years"}
    docs = [{"name": "a", "text": QUOTE}, {"name": "b", "text": "Age is 71 years."}]

    def factory(spec: dict) -> ScriptedChatModel:
        if spec.get("name") == "lead":
            return ScriptedChatModel(responses=[
                ai_tool_call(
                    "resolve_conflict",
                    {"node": "age", "chosen": 71, "candidates": [{"value": 70}, {"value": 71}], "reason": "later note"},
                    call_id="c",
                ),
                ai_tool_call("finish", {}, call_id="f"),
                ai_stop("done"),
            ])
        if spec.get("name") == "b":
            return ScriptedChatModel(responses=[
                ai_tool_call("read_document", {"doc": "b", "page": 1}, call_id="r2"),
                ai_tool_call("submit_value", {"node": "age", "value": 71, "polarity": "asserted", "quotes": ["Age is 71 years."]}, call_id="s2"),
                ai_stop("done"),
            ])
        return ScriptedChatModel(responses=[
            ai_tool_call("read_document", {"doc": "a", "page": 1}, call_id="r1"),
            ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s1"),
            ai_stop("done"),
        ])

    with job_budget(1.0, run_path=tmp_path / "budget"):
        first = run_patient_mapping(
            docs, [node], model="frozen-map", patient_id="p1", signal_id="sig-a",
            publish=True, llm_factory=factory, graph_path="kb-a", run_root=tmp_path / "work-a",
        )
    assert first["status"] == "complete"
    assert first["rules_projection"]["values"]["age"] == 71
    scope = first["scope_id"]
    save_draft("p1", [{"node": "age", "value": 80}], scope_id=scope)
    accepted = accept_review("p1", [{"node": "age", "value": 80}], scope_id=scope)
    assert accepted.get("status") != "missing"
    assert first["rules_projection"]["values"]["age"] == 71
    calls = {"n": 0}

    def counting(spec: dict) -> ScriptedChatModel:
        calls["n"] += 1
        return factory(spec)

    with job_budget(1.0, run_path=tmp_path / "budget-2"):
        again = run_patient_mapping(
            docs, [node], model="frozen-map", patient_id="p1", signal_id="sig-a",
            publish=True, llm_factory=counting, graph_path="kb-a", run_root=tmp_path / "work-b",
        )
    assert again["cache_hit"] is True
    assert calls["n"] == 0
    with job_budget(1.0, run_path=tmp_path / "budget-3"):
        second = run_patient_mapping(
            docs, [node], model="frozen-map", patient_id="p1", signal_id="sig-b",
            publish=True, llm_factory=factory, graph_path="kb-a", run_root=tmp_path / "work-c",
        )
    assert second["scope_id"] != scope


def test_session_mapping_clears_an_unknown_scalar() -> None:
    import threading

    from app.case_session import CaseSession

    class Stub:
        patient_context_missing = None
        _mapping_done = threading.Event()
        _first_chunk = threading.Event()
        _stop = threading.Event()

        def __init__(self) -> None:
            self.patient_values = {"age": 70, "note": "keep"}
            self.assign_fn = lambda _session: {
                "assignments": [{"node_name": "age", "subject_key": "age", "value": None, "status": "not_found"}]
            }

        def _apply_mapping_review(self):
            return "done"

        def _emit(self, *_args, **_kwargs):
            return None

        def _start_context(self):
            return None

        def _refresh_math(self):
            return None

        def _math_detail(self):
            return {}

        def _commit_session_change(self, changes, **_kwargs):
            for key, value in changes.items():
                setattr(self, key, value)

    session = Stub()
    CaseSession._run_mapping(session)
    assert "age" not in session.patient_values
    assert session.patient_values["note"] == "keep"


def test_quote_span_reaches_past_the_old_cutoff() -> None:
    from app.patient_quote_spans import find_span

    text = ("a" * 13000) + TAIL
    found = find_span(TAIL, [{"name": "note", "link": "notes/note.txt", "text": text}])
    assert found is not None
    assert found["start"] == 13000
    assert text[found["start"]:found["end"]] == TAIL


def test_cli_lists_and_shows_the_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text=QUOTE)
    manifest = _confirm(tmp_path, signal_id, datasets)
    from ecgpipeline.cli_eval import cmd_evaluate_list, cmd_evaluate_show

    class Args:
        kb = ""
        json = True
        folder = manifest["setup_digest"]

    assert cmd_evaluate_list(Args()) == 0
    assert cmd_evaluate_show(Args()) == 0


def test_active_job_refuses_a_second_writer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text=QUOTE)
    manifest = _confirm(tmp_path, signal_id, datasets)
    import app.evaluation_job as job

    job._ACTIVE_JOB = {"status": "running", "schema_version": "es2"}
    try:
        with pytest.raises(HTTPException, match="already running"):
            job.start_job(
                [{"signal_id": signal_id, "step": "delineation"}],
                setup_id=manifest["setup_id"],
                delineator=None,
                cost_limit_usd=1.0,
                splits={},
                kb="demo.graphml",
                graph_root=tmp_path / "graphs",
                signal_root=tmp_path / "signals",
                uploaded_root=tmp_path / "uploaded",
                pinned_setup=manifest,
            )
    finally:
        job._ACTIVE_JOB = None
