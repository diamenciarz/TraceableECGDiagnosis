"""Second-rejection proofs for PR 304. Real paths, no paid calls."""

from __future__ import annotations

import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

from evaluation.setup import ENGINE_REVISIONS
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from tests.evaluation.test_sta375_foundation import _agents, _graph, _isolate
from tests.evaluation.test_sta377_378 import _Algo, _catalog, _mapper, _record, _run
from tests.evaluation.test_sta377_378_fix import _install_openecg, _rules_graph, _signal


def test_openecg_stamp_is_reloaded_and_mixed_gaps_are_not_stored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup
    from app.experiment_run import confirm_experiment
    from ecgpipeline import paths as pathmod
    from delineation.openecg_pin import loaded_openecg_provenance
    from evaluation.splits import save_split
    from symptom_detection.delineation_cache import CACHE, SignalDelineationCache
    from symptom_detection.signal_eval import fill_delineation

    _install_openecg(tmp_path / "pkg", b"fixture-onnx-not-weights", monkeypatch)
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _signal(datasets, "rec1", 120, [{"id": "dx", "label": "N"}])
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    base = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    actual = loaded_openecg_provenance()
    root = pathmod.GENERATED_ROOT / "evaluation_setups"
    pinned = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard", transport=base.get("transport"),
        captured_config=base.get("captured_config"),
        delineator={"strategy": "OpenEcg", "version": "OpenEcg", "package_version": actual["package"],
                    "adapter_revision": ENGINE_REVISIONS["delineation_adapter"], "provenance": {**actual, "verified": True}},
    )
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    first = _run(tmp_path, pinned, [{"signal_id": "dataset:synth/rec1", "step": "delineation"}])
    assert first["tests"][0]["status"] == "complete", first["tests"][0].get("failure")
    stage_root = pathmod.GENERATED_ROOT / "evaluation_setups" / "stages"
    for path in stage_root.rglob("*.json"):
        path.unlink()
    CACHE.clear()
    second = _run(tmp_path, pinned, [{"signal_id": "dataset:synth/rec1", "step": "delineation"}])
    assert second["tests"][0]["status"] == "complete", second["tests"][0].get("failure")

    cache_dir = tmp_path / "mixed-cache"
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", cache_dir)

    class _Flip:
        def __init__(self) -> None:
            self.n = 0

        def delineate(self, signal):
            from delineation.delineation_models.OpenEcg import stamp_used_strategy

            self.n += 1
            beat = HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=10), leads={"II": {"R_peaks": 4}})
            return stamp_used_strategy(
                {"sampling_rate": 500, "channels": signal["channels"], "metadata": {}},
                "NeurokitProminence",
            ), [beat]

    class _Loaded:
        labels: dict = {}
        signal_id = "dataset:synth/rec1"
        source_kind = "dataset"
        sampling_rate = 500

    cache = SignalDelineationCache(n_samples=800)
    cache.covered_ranges = [(300, 500)]
    channels = {"II": np.ones(800, dtype=np.float32)}
    with pytest.raises(AssertionError, match="does not match requested"):
        fill_delineation(
            cache=cache, delineator=_Flip(), selected_strategy="OpenEcg", loaded_signal=_Loaded(),
            full_channels=channels, start=0, end=800, n_samples=800, fs=500, source_path=None,
            signal_id="dataset:synth/rec1", persist=True, include_expert_locator=False, content_hash="mixed",
        )
    assert list(cache_dir.rglob("*")) == []


def test_pin_change_recomputes_delineation_and_reuses_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup
    from app.experiment_run import confirm_experiment
    from ecgpipeline import paths as pathmod
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir
    from delineation.openecg_pin import loaded_openecg_provenance
    from evaluation.splits import save_split
    from symptom_detection.delineation_cache import CACHE

    blob = b"fixture-onnx-not-weights"
    _install_openecg(tmp_path / "pkg", blob, monkeypatch)
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _signal(datasets, "rec1", 120, [{"id": "dx", "label": "N"}])
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    base = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    root = pathmod.GENERATED_ROOT / "evaluation_setups"
    chats = {"n": 0}

    def chat(*_a, **_k):
        chats["n"] += 1
        return _mapper()

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat)
    actual = loaded_openecg_provenance()
    first_setup = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard", transport=base.get("transport"),
        captured_config=base.get("captured_config"),
        delineator={"strategy": "OpenEcg", "version": "OpenEcg", "package_version": actual["package"],
                    "adapter_revision": ENGINE_REVISIONS["delineation_adapter"], "provenance": {**actual, "verified": True}},
    )
    first = _run(tmp_path, first_setup, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    assert first["tests"][0]["status"] == "complete", first["tests"][0].get("failure")
    assert chats["n"] >= 1
    calls_after_first = chats["n"]
    CACHE.clear()
    other_blob = b"fixture-onnx-other-bytes"
    _install_openecg(tmp_path / "pkg2", other_blob, monkeypatch)
    changed = loaded_openecg_provenance()
    assert changed["model_sha256"] != actual["model_sha256"]
    second_setup = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard", transport=base.get("transport"),
        captured_config=base.get("captured_config"),
        delineator={"strategy": "OpenEcg", "version": "OpenEcg", "package_version": changed["package"],
                    "adapter_revision": ENGINE_REVISIONS["delineation_adapter"], "provenance": {**changed, "verified": True}},
    )
    second = _run(tmp_path, second_setup, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    assert second["tests"][0]["status"] == "complete", second["tests"][0].get("failure")
    attempt = record_dir(root, second_setup["setup_digest"], dataset_namespace="synth", record_id="dataset:synth/rec1")
    selected = read_json(attempt / "index.json")
    stored = read_json(attempt / "attempts" / selected["selected_attempt"] / "result.json")
    assert stored["result"]["stages"]["delineation"]["cache_hit"] is False
    assert stored["result"]["stages"]["mapping"]["cache_hit"] is True
    assert chats["n"] == calls_after_first


def test_reasoning_rows_come_from_reasoning_not_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import compute_reasoning, publish_arm_comparison, put_setup
    from app.experiment_run import confirm_experiment
    from ecgpipeline import paths as pathmod
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _signal(datasets, "rec1", 80, [{"id": "1", "label": "DxTrue"}, {"id": "2", "label": "DxFalse"}])
    graph = tmp_path / "graphs"
    _rules_graph(graph / "demo.graphml")
    saved = save_split("synth", ["rec1"], [])
    base = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    root = pathmod.GENERATED_ROOT / "evaluation_setups"

    def _mode(strategy: str, mode: str, package: str):
        return confirm_experiment(
            root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
            dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
            split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
            cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode=mode,
            preclose=base["preclose"], execution_profile="standard", transport=base.get("transport"),
            captured_config=base.get("captured_config"),
            delineator={"strategy": strategy, "version": strategy, "package_version": package, "adapter_revision": ENGINE_REVISIONS["delineation_adapter"]},
        )

    gt = _mode("GroundTruthLudb", "rules_only", base["delineator"]["package_version"])
    dwt = _mode("NeurokitDwt", "rules_only", "not-installed")
    gt_reason = _mode("GroundTruthLudb", "reasoning", base["delineator"]["package_version"])
    dwt_reason = _mode("NeurokitDwt", "reasoning", "not-installed")

    class _Beat:
        def delineate(self, signal):
            return signal, [HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=40), leads={"II": {"R_peaks": 80}})]

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Beat(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())

    def reasoned(**kwargs):
        payload = compute_reasoning(**kwargs)
        payload = dict(payload)
        log = dict(payload.get("log") or {})
        log["diagnoses"] = [{"name": "DxFalse"}]
        payload["log"] = log
        return payload

    monkeypatch.setattr("app.evaluation_job.compute_reasoning", reasoned)
    for setup in (gt, dwt):
        outcome = _run(tmp_path, setup, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
        assert outcome["tests"][0]["status"] == "complete", outcome["tests"][0].get("failure")
    for setup in (gt_reason, dwt_reason):
        outcome = _run(tmp_path, setup, [{"signal_id": "dataset:synth/rec1", "step": "reasoning"}])
        assert outcome["tests"][0]["status"] == "complete", outcome["tests"][0].get("failure")
    summary = publish_arm_comparison(root, [gt, dwt, gt_reason, dwt_reason], run_dir=tmp_path / "modes")
    rows = {(row["diagnosis"], row["mode"]): row for row in summary["totals"]["agreement_by_diagnosis"]}
    assert rows[("DxTrue", "rules_only")]["both_present"] == 1
    assert rows[("DxFalse", "rules_only")]["both_absent"] == 1
    assert rows[("DxFalse", "reasoning")]["label"] == "set agreement (positive calls only)"
    assert rows[("DxFalse", "reasoning")]["both_present"] == 1
    assert rows[("DxTrue", "rules_only")] != rows[("DxFalse", "reasoning")]


def test_cross_arm_guards_and_real_label_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import publish_arm_comparison, publish_kb_comparison, put_setup
    from app.experiment_run import confirm_experiment
    from ecgpipeline import paths as pathmod
    from evaluation.arm_agreement import compare_selected_arms
    from evaluation.diagnosis_metrics import compare_kb
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _signal(datasets, "rec1", 80, [{"id": "1", "label": "DxTrue"}])
    graph = tmp_path / "graphs"
    _rules_graph(graph / "demo.graphml")
    _rules_graph(graph / "other.graphml")
    saved = save_split("synth", ["rec1"], [])
    base = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    root = pathmod.GENERATED_ROOT / "evaluation_setups"
    dwt = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard",
        delineator={"strategy": "NeurokitDwt", "version": "NeurokitDwt", "package_version": "not-installed", "adapter_revision": ENGINE_REVISIONS["delineation_adapter"]},
    )

    class _Beat:
        def delineate(self, signal):
            return signal, [HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=40), leads={"II": {"R_peaks": 80}})]

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Beat(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    left = _run(tmp_path, base, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    _run(tmp_path, dwt, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    assert left["tests"][0]["status"] == "complete"
    shifted = json.loads(json.dumps(dwt))
    shifted["kb_hash"] = "f" * 64
    assert compare_selected_arms(root, [base, shifted])["reason"] == "kb_hash does not match"
    shifted = json.loads(json.dumps(dwt))
    shifted["agents"]["reasoning"]["model"] = "other-model"
    assert compare_selected_arms(root, [base, shifted])["reason"] == "agents do not match"
    shifted = json.loads(json.dumps(dwt))
    shifted["preclose"] = {**shifted["preclose"], "enabled": not bool(shifted["preclose"].get("enabled"))}
    assert compare_selected_arms(root, [base, shifted])["reason"] == "preclose does not match"
    published = publish_arm_comparison(root, [base, dwt], run_dir=tmp_path / "guarded")
    assert published["status"] == "done"
    counts = [row["incomplete"] for row in published["totals"]["agreement_by_diagnosis"]]
    assert counts
    assert len(set(counts)) == 1

    other = put_setup(
        _agents(), kb="other.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    renamed = json.loads(json.dumps(left))
    renamed["metadata"]["label_policy"] = "different-label-policy"
    refused = compare_kb(left, renamed)
    assert refused["status"] == "refused"
    assert "label_policy" in refused["reason"]


def test_compare_commands_are_http_and_cli_entry_points(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import compare_arms_public, compare_kb_public, put_setup
    from app.experiment_run import confirm_experiment
    from app.routes.evaluation import evaluation_compare_arms, evaluation_compare_kb, evaluation_show
    from app.models import EvaluationCompareArmsRequest, EvaluationCompareKbRequest
    from ecgpipeline import paths as pathmod
    from ecgpipeline.cli_eval import cmd_evaluate_compare_arms, cmd_evaluate_compare_kb
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _signal(datasets, "rec1", 80, [{"id": "1", "label": "DxTrue"}])
    graph = tmp_path / "graphs"
    _rules_graph(graph / "demo.graphml")
    _rules_graph(graph / "other.graphml", true_formula="1 < 0")
    saved = save_split("synth", ["rec1"], [])
    base = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    root = pathmod.GENERATED_ROOT / "evaluation_setups"
    dwt = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard",
        delineator={"strategy": "NeurokitDwt", "version": "NeurokitDwt", "package_version": "not-installed", "adapter_revision": ENGINE_REVISIONS["delineation_adapter"]},
    )

    class _Beat:
        def delineate(self, signal):
            return signal, [HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=40), leads={"II": {"R_peaks": 80}})]

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Beat(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    left = _run(tmp_path, base, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    _run(tmp_path, dwt, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    eval_root = tmp_path / "evaluations"
    monkeypatch.setattr(
        "app.evaluation_service.evaluation_root",
        lambda root=None: Path(root) if root is not None else eval_root,
    )
    assert cmd_evaluate_compare_arms(argparse.Namespace(setups=f"{base['setup_id']},{dwt['setup_id']}", out="cli-arms", json=True)) == 0
    written = eval_root / "comparisons" / "cli-arms" / "evaluation.json"
    assert written.is_file()
    http = evaluation_compare_arms(EvaluationCompareArmsRequest(setup_ids=[base["setup_id"], dwt["setup_id"]], out_dir="http-arms"))
    shown = evaluation_show(folder=str(written.parent))
    assert shown["kind"] == "comparison"
    assert shown["totals"]["agreement_by_diagnosis"]
    assert http["totals"]["agreement_by_diagnosis"][0]["diagnosis"] == shown["totals"]["agreement_by_diagnosis"][0]["diagnosis"]
    assert str(http["folder"]).startswith(str(eval_root / "comparisons"))
    assert compare_arms_public([base["setup_id"], dwt["setup_id"]], "again")["status"] == "done"

    other = put_setup(
        _agents(), kb="other.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    from app.evaluation_job import start_job
    right = start_job(
        [{"signal_id": "dataset:synth/rec1", "step": "rules"}],
        setup_id=other["setup_id"], delineator=None, cost_limit_usd=1.0, splits={},
        kb="other.graphml", graph_root=graph, signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded", pinned_setup=other,
    )
    def _park(name: str, folder: str) -> str:
        dest = eval_root / name
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "evaluation.json").write_bytes((Path(folder) / "evaluation.json").read_bytes())
        return name

    left_name = _park("left-run", left["folder"])
    right_name = _park("right-run", right["folder"])
    assert cmd_evaluate_compare_kb(argparse.Namespace(left=left_name, right=right_name, out="cli-kb", json=True)) == 0
    kb_written = eval_root / "comparisons" / "cli-kb"
    kb_http = evaluation_compare_kb(EvaluationCompareKbRequest(left=left_name, right=right_name, out_dir="http-kb"))
    assert evaluation_show(folder=str(kb_written))["totals"]["kb_delta"]["changed_rules"]
    assert kb_http["totals"]["kb_delta"]["status"] == "compared"
    assert str(kb_http["folder"]).startswith(str(eval_root / "comparisons"))
    assert compare_kb_public(left_name, right_name, "kb-again")["status"] == "done"


def test_compare_out_dir_stays_under_comparisons(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import redirect_stderr

    from fastapi import HTTPException
    from fastapi.testclient import TestClient

    from app.models import EvaluationCompareKbRequest
    from app.routes.evaluation import evaluation_compare_kb
    from ecgpipeline.cli_eval import cmd_evaluate_compare_arms, cmd_evaluate_compare_kb

    eval_root = tmp_path / "evaluations"
    monkeypatch.setattr(
        "app.evaluation_service.evaluation_root",
        lambda root=None: Path(root) if root is not None else eval_root,
    )
    original = b'{"schema_version":"es2","status":"done","tests":[]}\n'
    kept = eval_root / "A"
    kept.mkdir(parents=True)
    (kept / "evaluation.json").write_bytes(original)
    other = eval_root / "B"
    other.mkdir()
    (other / "evaluation.json").write_bytes(original)
    taken = eval_root / "comparisons" / "taken"
    taken.mkdir(parents=True)
    parked = b'{"schema_version":"es2","status":"done","tests":[{"signal_id":"kept"}]}\n'
    (taken / "evaluation.json").write_bytes(parked)

    errors = io.StringIO()
    with redirect_stderr(errors):
        code = cmd_evaluate_compare_kb(argparse.Namespace(left="A", right="B", out="A", json=True))
    assert code != 0
    assert "refusing to overwrite" in errors.getvalue()
    assert (kept / "evaluation.json").read_bytes() == original

    with pytest.raises(HTTPException) as refusal:
        evaluation_compare_kb(EvaluationCompareKbRequest(left="A", right="B", out_dir="A"))
    assert refusal.value.status_code == 400
    assert (kept / "evaluation.json").read_bytes() == original

    with redirect_stderr(io.StringIO()):
        assert cmd_evaluate_compare_kb(argparse.Namespace(left="A", right="B", out="taken", json=True)) != 0
    with pytest.raises(HTTPException) as parked_refusal:
        evaluation_compare_kb(EvaluationCompareKbRequest(left="A", right="B", out_dir="taken"))
    assert parked_refusal.value.status_code == 400
    assert (taken / "evaluation.json").read_bytes() == parked
    outside = tmp_path / "not-a-root" / "A"
    with pytest.raises(HTTPException) as left_escape:
        evaluation_compare_kb(EvaluationCompareKbRequest(left=str(outside), right="B", out_dir="fresh-kb"))
    assert left_escape.value.status_code == 400
    assert left_escape.value.detail == "Evaluation folder is outside the allowed folders."
    assert not (eval_root / "comparisons" / "fresh-kb").exists()

    bad = [str(tmp_path / "abs-out"), "..", r"C:\somewhere\out", r"\\server\share\out"]
    client = TestClient(__import__("app.main", fromlist=["app"]).app)
    for item in bad:
        response = client.post(
            "/api/evaluation/compare-arms",
            json={"setup_ids": ["a", "b"], "out_dir": item},
        )
        assert response.status_code == 400, item
        with redirect_stderr(io.StringIO()) as cli_error:
            cli = cmd_evaluate_compare_arms(argparse.Namespace(setups="a,b", out=item, json=True))
        assert cli != 0
        assert cli_error.getvalue()
        with redirect_stderr(io.StringIO()):
            assert cmd_evaluate_compare_kb(argparse.Namespace(left="A", right="B", out=item, json=True)) != 0
    assert (kept / "evaluation.json").read_bytes() == original
    assert not (tmp_path / "abs-out").exists()


def test_six_setups_reuse_rules_and_hide_the_expert_locator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup
    from app.experiment_run import confirm_experiment
    from ecgpipeline import paths as pathmod
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir
    from delineation.delineator_identity import delineator_identity
    from evaluation.experiment_arms import arm_specs
    from delineation.openecg_pin import loaded_openecg_provenance
    from evaluation.splits import save_split

    _install_openecg(tmp_path / "pkg", b"fixture-onnx-not-weights", monkeypatch)
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _record(datasets, "rec1", [{"id": "dx", "label": "N"}])
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    base = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    root = pathmod.GENERATED_ROOT / "evaluation_setups"
    actual = loaded_openecg_provenance()
    setups = []
    for spec in arm_specs():
        if spec["strategy"] == "GroundTruthLudb" and spec["mode"] == "rules_only":
            setups.append(base)
            continue
        package = base["delineator"]["package_version"] if spec["strategy"] == "GroundTruthLudb" else "not-installed"
        delineator = {
            "strategy": spec["strategy"], "version": spec["strategy"], "package_version": package,
            "adapter_revision": ENGINE_REVISIONS["delineation_adapter"],
        }
        if spec["strategy"] == "OpenEcg":
            delineator["package_version"] = actual["package"]
            delineator["provenance"] = {**actual, "verified": True}
        setups.append(confirm_experiment(
            root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
            dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
            split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
            cohort_record_ids=list(base["cohort_record_ids"]), delineator=delineator,
            agents=base["agents"], mode=spec["mode"], preclose=base["preclose"],
            execution_profile="standard", transport=base.get("transport"), captured_config=base.get("captured_config"),
        ))
    assert len({item["setup_id"] for item in setups}) == 6
    seen: list = []
    algo = _Algo(seen)
    real = __import__("symptom_detection.delineation_runtime", fromlist=["get_delineator"]).get_delineator

    def factory(name):
        if name == "OpenEcg":
            return real(name)
        return algo, name

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", factory)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    monkeypatch.setattr("app.evaluation_job.compute_reasoning", lambda **_k: {
        "status": "complete",
        "log": {"diagnoses": [{"name": "N"}], "report": [{"type": "text", "markdown": "arm"}]},
        "trace": [],
        "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
    })
    bare = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard",
        delineator={"strategy": "OpenEcg", "version": "OpenEcg", "package_version": actual["package"], "adapter_revision": ENGINE_REVISIONS["delineation_adapter"]},
    )
    refused = _run(tmp_path, bare, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    assert refused["tests"][0]["status"] == "incomplete"
    assert "not verified" in str(refused["tests"][0].get("failure") or "")

    gt_rules = next(item for item in setups if item["delineator"]["strategy"] == "GroundTruthLudb" and item["mode"] == "rules_only")
    gt_reason = next(item for item in setups if item["delineator"]["strategy"] == "GroundTruthLudb" and item["mode"] == "reasoning")
    dwt = next(item for item in setups if item["delineator"]["strategy"] == "NeurokitDwt" and item["mode"] == "rules_only")
    assert _run(tmp_path, gt_rules, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])["tests"][0]["status"] == "complete"
    assert _run(tmp_path, gt_reason, [{"signal_id": "dataset:synth/rec1", "step": "reasoning"}])["tests"][0]["status"] == "complete"
    reason_attempt = record_dir(root, gt_reason["setup_digest"], dataset_namespace="synth", record_id="dataset:synth/rec1")
    reason_selected = read_json(reason_attempt / "index.json")
    reason_stored = read_json(reason_attempt / "attempts" / reason_selected["selected_attempt"] / "result.json")
    rules_attempt = record_dir(root, gt_rules["setup_digest"], dataset_namespace="synth", record_id="dataset:synth/rec1")
    rules_selected = read_json(rules_attempt / "index.json")
    rules_stored = read_json(rules_attempt / "attempts" / rules_selected["selected_attempt"] / "result.json")
    assert delineator_identity(gt_rules)["digest"] == delineator_identity(gt_reason)["digest"]
    assert reason_stored["result"]["stages"]["delineation"]["cache_hit"] is True
    assert reason_stored["result"]["stages"]["rules"]["cache_hit"] is True
    assert reason_stored["result"]["stages"]["rules"]["digest"] == rules_stored["result"]["stages"]["rules"]["digest"]
    assert _run(tmp_path, dwt, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])["tests"][0]["status"] == "complete"
    assert any(isinstance(signal, dict) and (signal.get("metadata") or {}).get("record_id") == "rec1" for signal in seen)
    assert any(isinstance(signal, dict) and not (signal.get("metadata") or {}).get("record_id") for signal in seen)


def test_two_record_quality_is_on_the_http_and_cli_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup
    from app.routes.evaluation import evaluation_runs, evaluation_show
    from ecgpipeline.cli_eval import cmd_evaluate_show
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1", "rec2"])
    _signal(datasets, "rec1", 80, [{"id": "1", "label": "DxTrue"}])
    _signal(datasets, "rec2", 90, [{"id": "1", "label": "NoSuchDiagnosis"}])
    graph = tmp_path / "graphs"
    _rules_graph(graph / "demo.graphml")
    saved = save_split("synth", ["rec1", "rec2"], [])
    manifest = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1", "dataset:synth/rec2"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    calls = {"n": 0}

    class _Beat:
        def delineate(self, signal):
            calls["n"] += 1
            return signal, [HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=40), leads={"II": {"R_peaks": 80}})]

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Beat(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    outcome = _run(tmp_path, manifest, [
        {"signal_id": "dataset:synth/rec1", "step": "rules"},
        {"signal_id": "dataset:synth/rec2", "step": "rules"},
    ])
    quality = {row["id"]: row for row in outcome["totals"]["kb_quality"]["diagnoses"]}
    assert quality["DxTrue"]["strict"]["tp"] == quality["DxTrue"]["lenient"]["tp"] == 1
    assert quality["DxTrue"]["positive_support"] == 1
    assert quality["NoSuchDiagnosis"]["uncovered_positive"] == 1
    assert quality["NoSuchDiagnosis"]["strict"]["detection"] == quality["NoSuchDiagnosis"]["lenient"]["detection"] == 0.0
    shown = evaluation_show(folder=outcome["folder"])
    assert shown["totals"]["kb_quality"]["diagnoses"]
    listed = evaluation_runs(kb=str(outcome["kb"]))
    assert any(item.get("folder") == outcome["folder"] and len(item["tests"]) == 2 for item in listed["evaluations"])
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        assert cmd_evaluate_show(argparse.Namespace(folder=outcome["folder"], json=True)) == 0
    cli = json.loads(buffer.getvalue())
    assert {row["id"]: row["positive_support"] for row in cli["totals"]["kb_quality"]["diagnoses"]}["DxTrue"] == 1
    before = calls["n"]
    again = _run(tmp_path, manifest, [
        {"signal_id": "dataset:synth/rec1", "step": "rules"},
        {"signal_id": "dataset:synth/rec2", "step": "rules"},
    ])
    assert calls["n"] == before
    assert again["tests"][0]["status"] == "complete"
