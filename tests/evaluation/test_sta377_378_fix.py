"""Review fixes for PR 304. Real delineation and rules consumers, fake encoder only."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

from evaluation.setup import ENGINE_REVISIONS
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from tests.evaluation.test_sta375_foundation import QUOTE, _agents, _isolate
from tests.evaluation.test_sta377_378 import _catalog, _mapper, _run


def _inside_evaluation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str) -> Path:
    """Publish a comparison where show is allowed to open it."""
    home = tmp_path / "evaluation"
    monkeypatch.setattr(
        "app.evaluation_service.evaluation_root",
        lambda root=None, base=home: Path(root) if root is not None else base,
    )
    return home / name

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
MARKER = "EXPERT-FIDUCIAL-MARKER"
SECRET = "SECRET-LABEL-DX"


def _install_openecg(root: Path, blob: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake wheel with the real 0.11.0 metadata fields and models/ layout."""
    import sys

    package = root / "openecg"
    models = package / "models"
    models.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (models / "codec_v6_int8.onnx").write_bytes(blob)
    (package / "deploy.py").write_text(
        "from pathlib import Path\n"
        "def bundled_codec_onnx_path(version='v6'):\n"
        "    return Path(__file__).resolve().parent / 'models' / f'codec_{version}_int8.onnx'\n",
        encoding="utf-8",
    )
    (package / "layered.py").write_text(
        "import numpy as np\n"
        "LOADED = []\n"
        "class _Frame:\n"
        "    def __init__(self, series):\n"
        "        series = np.asarray(series, dtype=float).ravel()\n"
        "        frame = np.zeros(series.size, dtype=np.int16)\n"
        "        if series.size:\n"
        "            peak = int(np.argmax(np.abs(series)))\n"
        "            start = max(0, peak - 6)\n"
        "            stop = min(series.size, peak + 6)\n"
        "            frame[start:stop] = 2\n"
        "            if start > 8:\n"
        "                frame[start - 8:start] = 1\n"
        "            if stop + 8 < series.size:\n"
        "                frame[stop:stop + 8] = 3\n"
        "        self.frame = frame\n"
        "def encode_stream(series, fs=500, model=None):\n"
        "    return _Frame(series)\n"
        "def load_codec_onnx(onnx_path=None):\n"
        "    LOADED.append(None if onnx_path is None else str(onnx_path))\n"
        "    return object()\n",
        encoding="utf-8",
    )
    import hashlib

    from delineation.openecg_pin import load_committed_pin

    pin = dict(load_committed_pin())
    pin["model_sha256"] = hashlib.sha256(blob).hexdigest()
    pin["model_bytes"] = len(blob)
    pin["package"] = "0.11.0"
    pin["resource"] = "openecg/models/codec_v6_int8.onnx"
    import delineation.openecg_pin as pinmod

    pinmod._IDENTITY_CACHE.clear()
    pinmod._MEASURED_ONNX = None
    pinmod._MEASURED_BYTES = None
    monkeypatch.setattr(pinmod, "_PIN_OVERRIDE", pin, raising=False)
    seen: dict[str, bytes] = {}

    class _Tensor:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Session:
        def get_inputs(self):
            return [_Tensor("input")]

        def get_outputs(self):
            return [_Tensor("frame"), _Tensor("beat"), _Tensor("rhythm")]

    def _session(data: bytes) -> _Session:
        seen["bytes"] = bytes(data)
        return _Session()

    monkeypatch.setattr(
        "delineation.delineation_models.OpenEcg.build_openecg_session",
        _session,
    )
    monkeypatch.setattr(pinmod, "_TEST_SESSION_BYTES", seen, raising=False)
    dist = root / "openecg-0.11.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.4\n"
        "Name: openecg\n"
        "Version: 0.11.0\n"
        "Summary: Clinically-grounded discrete tokenization and per-frame wave segmentation for electrocardiograms\n"
        "Project-URL: Homepage, https://github.com/vitaldb/openecg\n"
        "Project-URL: Repository, https://github.com/vitaldb/openecg\n"
        "Project-URL: Issues, https://github.com/vitaldb/openecg/issues\n"
        "Author-email: Hyung-Chul Lee <vital@snu.ac.kr>\n"
        "License-Expression: Apache-2.0\n"
        "License-File: LICENSE\n",
        encoding="utf-8",
    )
    (dist / "RECORD").write_text(
        "openecg/__init__.py,sha256=yCeMfl6nBRFR3nbLELS38D_WpTqH3L8rLHjszsXIuCo,2914\n"
        "openecg/deploy.py,sha256=SnUy9kh3v2ipnjKHOjpcb5KVhK-DeuwI_cfx5GUzCiA,20107\n"
        "openecg/layered.py,sha256=Uc37HDuOr4ioFQRqZdzfgAk_cOYjRTLlt6KuXqKfWlw,30003\n"
        "openecg/models/codec_v6_int8.onnx,sha256=ZA0tE_v3EGWzjNmZF37ClPr9Uy1ghmL3Bc-4xIXpUfg,3778653\n",
        encoding="utf-8",
    )
    for name in ("openecg", "openecg.deploy", "openecg.layered"):
        if name in sys.modules:
            monkeypatch.delitem(sys.modules, name)
        else:
            monkeypatch.setitem(sys.modules, name, None)
            del sys.modules[name]
    monkeypatch.syspath_prepend(str(root))
    import importlib
    importlib.invalidate_caches()
    from delineation.delineation_models import OpenEcg as openecg_model
    monkeypatch.setattr(openecg_model, "_MODEL", None)
    openecg_model.reset_openecg_model()


def _signal(datasets: Path, name: str, peak: int, diagnoses: list[dict], text: str = QUOTE) -> None:
    record = datasets / "synth" / "records" / name
    record.mkdir(parents=True, exist_ok=True)
    matrix = np.zeros((12, 800), dtype=np.float32)
    matrix[:, peak] = 1.0
    np.save(record / "signal.npy", matrix)
    (record / "label.json").write_text(json.dumps({
        "fs": 500,
        "n_samples": 800,
        "channels": LEADS,
        "dataset": "synth",
        "record_id": name,
        "expert_fiducials": MARKER,
        "diagnoses": diagnoses,
    }), encoding="utf-8")
    if text:
        (record / "context.txt").write_text(text, encoding="utf-8")


def _peaks(output: dict) -> list[int]:
    found = []
    for beat in output.get("beats") or []:
        leads = beat.get("leads") if isinstance(beat, dict) else None
        if not isinstance(leads, dict):
            continue
        for fid in leads.values():
            if isinstance(fid, dict) and fid.get("R_peaks") is not None:
                found.append(int(fid["R_peaks"]))
    return found


def test_openecg_beats_come_from_fill_and_follow_the_signal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.experiment_run import confirm_experiment
    from ecgpipeline import paths as pathmod
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir
    from delineation.openecg_pin import loaded_openecg_provenance
    from evaluation.setup import build_experiment_setup
    from evaluation.splits import save_split
    from tests.evaluation.test_sta375_foundation import _graph

    _install_openecg(tmp_path / "pkg", b"fixture-onnx-not-weights", monkeypatch)
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _signal(datasets, "rec1", 120, [{"id": "dx", "label": "N"}])
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    from app.evaluation_job import put_setup

    base = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    actual = loaded_openecg_provenance()
    assert actual["source"] == "https://github.com/vitaldb/openecg"
    assert actual["licence"] == "Apache-2.0"
    assert actual["resource"] == "models/codec_v6_int8.onnx"
    import openecg.layered as layered
    assert layered.LOADED == []
    pin = {**actual, "verified": True, "model_path": r"C:\checkout\codec.onnx"}
    other = {**actual, "verified": True, "model_path": "/other/checkout/codec.onnx"}
    shared = dict(
        kb_hash=base["kb_hash"], kb_locator=base["kb_locator"], kb_label=base.get("kb_label") or "",
        label_map_digest=base["label_map_digest"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard",
    )
    left = build_experiment_setup(**shared, delineator={
        "strategy": "OpenEcg", "version": "OpenEcg", "package_version": actual["package"],
        "adapter_revision": ENGINE_REVISIONS["delineation_adapter"], "provenance": pin,
    })
    right = build_experiment_setup(**shared, delineator={
        "strategy": "OpenEcg", "version": "OpenEcg", "package_version": actual["package"],
        "adapter_revision": ENGINE_REVISIONS["delineation_adapter"], "provenance": other,
    })
    assert left["setup_id"] == right["setup_id"]
    assert "model_path" not in left["delineator"]["provenance"]

    root = pathmod.GENERATED_ROOT / "evaluation_setups"
    fields = {key: shared[key] for key in (
        "kb_locator", "kb_label", "dataset_namespace", "import_fingerprint", "split_id",
        "split_fingerprint", "cohort_record_ids", "agents", "mode", "preclose",
    )}
    pinned = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], delineator=left["delineator"],
        execution_profile="standard", transport=base.get("transport"),
        captured_config=base.get("captured_config"), **fields,
    )
    calls = {"n": 0}
    real = __import__("symptom_detection.delineation_runtime", fromlist=["get_delineator"]).get_delineator

    def counting(name):
        calls["n"] += 1
        return real(name)

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", counting)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    first = _run(tmp_path, pinned, [{"signal_id": "dataset:synth/rec1", "step": "delineation"}])
    assert first["tests"][0]["status"] == "complete", first["tests"][0].get("failure")
    from delineation import openecg_pin as pinmod
    from delineation.openecg_pin import bundled_model_path
    assert layered.LOADED == []
    assert pinmod._TEST_SESSION_BYTES["bytes"] == (tmp_path / "pkg" / "openecg" / "models" / "codec_v6_int8.onnx").read_bytes()
    assert actual["model_sha256"] == hashlib.sha256(Path(bundled_model_path()).read_bytes()).hexdigest()
    assert calls["n"] >= 1
    attempt = record_dir(root, pinned["setup_digest"], dataset_namespace="synth", record_id="dataset:synth/rec1")
    selected = read_json(attempt / "index.json")
    stored = read_json(attempt / "attempts" / selected["selected_attempt"] / "result.json")
    output = stored["result"]["stages"]["delineation"]["output"]
    assert output["used_strategy"] == "OpenEcg"
    assert output["provenance"]["model_sha256"] == actual["model_sha256"]
    assert output["provenance"]["package"] == "0.11.0"
    first_peaks = _peaks(output)
    assert first_peaks
    assert first_peaks != [8]

    _signal(datasets, "rec1", 420, [{"id": "dx", "label": "N"}])
    forced = _run(tmp_path, pinned, [{"signal_id": "dataset:synth/rec1", "step": "delineation", "force": True}])
    assert forced["tests"][0]["status"] == "complete", forced["tests"][0].get("failure")
    selected = read_json(attempt / "index.json")
    stored = read_json(attempt / "attempts" / selected["selected_attempt"] / "result.json")
    second_peaks = _peaks(stored["result"]["stages"]["delineation"]["output"])
    assert second_peaks and second_peaks != first_peaks


def test_openecg_fallback_and_wrong_hash_refuse_before_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.experiment_run import confirm_experiment
    from ecgpipeline import paths as pathmod
    from delineation.openecg_pin import loaded_openecg_provenance
    from evaluation.splits import save_split
    from symptom_detection.delineation_cache import CACHE
    from tests.evaluation.test_sta375_foundation import _graph

    CACHE.clear()

    _install_openecg(tmp_path / "pkg", b"fixture-onnx-not-weights", monkeypatch)
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _signal(datasets, "rec1", 120, [{"id": "dx", "label": "N"}])
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    from app.evaluation_job import put_setup

    base = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    actual = loaded_openecg_provenance()
    bad = dict(actual)
    bad["model_sha256"] = "0" * 64
    bad["verified"] = True
    root = pathmod.GENERATED_ROOT / "evaluation_setups"
    refused = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard", transport=base.get("transport"),
        captured_config=base.get("captured_config"),
        delineator={"strategy": "OpenEcg", "version": "OpenEcg", "package_version": actual["package"],
                    "adapter_revision": ENGINE_REVISIONS["delineation_adapter"], "provenance": bad},
    )
    calls = {"n": 0}
    chats: list[str] = []

    def counting(name):
        calls["n"] += 1
        raise AssertionError(name)

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", counting)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: chats.append("x"))
    outcome = _run(tmp_path, refused, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    assert outcome["tests"][0]["status"] == "incomplete"
    assert "does not match" in str(outcome["tests"][0].get("failure") or "")
    assert calls["n"] == 0
    assert chats == []

    import openecg.layered as layered

    def boom(*_a, **_k):
        raise RuntimeError("encoder failed")

    monkeypatch.setattr(layered, "encode_stream", boom)
    good = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard",
        delineator={"strategy": "OpenEcg", "version": "OpenEcg", "package_version": actual["package"],
                    "adapter_revision": ENGINE_REVISIONS["delineation_adapter"], "provenance": {**actual, "verified": True}},
    )

    def real_factory(name):
        calls["n"] += 1
        from symptom_detection.delineation_runtime import _instantiate
        return _instantiate(name), name

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", real_factory)
    fallback = _run(tmp_path, good, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    assert fallback["tests"][0]["status"] == "incomplete"
    assert "encoder failed" in str(fallback["tests"][0].get("failure") or "")
    assert chats == []


def test_two_arms_publish_agreement_through_http_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse
    import io
    import json
    from contextlib import redirect_stdout

    from app.evaluation_job import publish_arm_comparison, put_setup
    from app.experiment_run import confirm_experiment
    from app.routes.evaluation import evaluation_show
    from ecgpipeline import paths as pathmod
    from ecgpipeline.cli_eval import cmd_evaluate_show
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1", "rec2"])
    labels = [{"id": "1", "label": "DxTrue"}, {"id": "2", "label": "DxFalse"}]
    _signal(datasets, "rec1", 80, labels)
    _signal(datasets, "rec2", 200, labels)
    graph = tmp_path / "graphs"
    _rules_graph(graph / "demo.graphml")
    saved = save_split("synth", ["rec1", "rec2"], [])
    base = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1", "dataset:synth/rec2"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    root = pathmod.GENERATED_ROOT / "evaluation_setups"
    dwt = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard", transport=base.get("transport"),
        captured_config=base.get("captured_config"),
        delineator={"strategy": "NeurokitDwt", "version": "NeurokitDwt", "package_version": "not-installed",
                    "adapter_revision": ENGINE_REVISIONS["delineation_adapter"]},
    )

    class _Beat:
        def __init__(self, peaks: list[int]) -> None:
            self.peaks = peaks

        def delineate(self, signal):
            beats = [
                HeartbeatRecord(beat_id=index + 1, boundary=BeatBoundary(start=max(0, peak - 10), end=peak + 10), leads={"II": {"R_peaks": peak}})
                for index, peak in enumerate(self.peaks)
            ]
            return signal, beats

    def factory(name):
        peaks = [80] if name == "GroundTruthLudb" else [200]
        return _Beat(peaks), name

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", factory)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    cells = [
        {"signal_id": "dataset:synth/rec1", "step": "rules"},
        {"signal_id": "dataset:synth/rec2", "step": "rules"},
    ]
    gt = _run(tmp_path, base, cells)
    other = _run(tmp_path, dwt, cells)
    assert gt["tests"][0]["status"] == "complete", gt["tests"][0].get("failure")
    assert other["tests"][0]["status"] == "complete", other["tests"][0].get("failure")
    agreement = _inside_evaluation(monkeypatch, tmp_path, "agreement")
    summary = publish_arm_comparison(root, [base, dwt], run_dir=agreement)
    assert summary["status"] == "done", summary
    assert summary["totals"]["delineator_identity_refusal"] is None
    rows = {(row["diagnosis"], row["mode"]): row for row in summary["totals"]["agreement_by_diagnosis"]}
    assert rows[("DxTrue", "rules_only")]["both_present"] == 2
    assert rows[("DxFalse", "rules_only")]["both_absent"] == 2
    assert all(row["identity_flag"] is None for row in summary["totals"]["agreement_by_diagnosis"])
    assert summary["totals"]["attempt_ids"][base["setup_id"]]["dataset:synth/rec1"]
    assert summary["totals"]["attempt_ids"][dwt["setup_id"]]["dataset:synth/rec2"]
    shown = evaluation_show(folder=str(agreement))
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        assert cmd_evaluate_show(argparse.Namespace(folder=str(agreement), json=True)) == 0
    cli = json.loads(buffer.getvalue())
    assert cli["totals"]["agreement_by_diagnosis"] == shown["totals"]["agreement_by_diagnosis"]
    assert cli["totals"]["attempt_ids"] == shown["totals"]["attempt_ids"]


def test_two_kb_delta_names_the_changed_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import publish_kb_comparison, put_setup
    from app.routes.evaluation import evaluation_show
    from ecgpipeline.cli_eval import cmd_evaluate_show
    from evaluation.diagnosis_metrics import compare_kb
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _signal(datasets, "rec1", 80, [{"id": "1", "label": "DxTrue"}])
    saved = save_split("synth", ["rec1"], [])
    graph = tmp_path / "graphs"
    graph.mkdir()

    class _Beat:
        def delineate(self, signal):
            beat = HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=40), leads={"II": {"R_peaks": 80}})
            return signal, [beat]

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Beat(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())

    def run_formula(name: str, formula: str):
        _rules_graph(graph / name, true_formula=formula)
        setup = put_setup(
            _agents(), kb=name, graph_root=graph, delineator="GroundTruthLudb",
            reasoning=False, preclose_enabled=False, dataset_namespace="synth",
            cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
            signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
        )
        from app.evaluation_job import start_job
        outcome = start_job(
            [{"signal_id": "dataset:synth/rec1", "step": "rules"}],
            setup_id=setup["setup_id"], delineator=None, cost_limit_usd=1.0, splits={},
            kb=name, graph_root=graph, signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded", pinned_setup=setup,
        )
        assert outcome["tests"][0]["status"] == "complete", outcome["tests"][0].get("failure")
        return outcome

    left = run_formula("left.graphml", "1 > 0")
    right = run_formula("right.graphml", "1 > 2")
    compared = compare_kb(left, right)
    assert compared["status"] == "compared", compared
    assert any(row["rule_name"] == "rule_true" for row in compared["changed_rules"]), compared
    assert any(
        row.get("id") == "DxTrue" and row.get("left_strict_tp") != row.get("right_strict_tp")
        for row in compared["deltas"]
    ), compared
    delta = _inside_evaluation(monkeypatch, tmp_path, "delta")
    published = publish_kb_comparison(left, right, run_dir=delta)
    shown = evaluation_show(folder=str(delta))
    assert shown["totals"]["kb_delta"]["changed_rules"] == published["totals"]["kb_delta"]["changed_rules"]
    shifted = json.loads(json.dumps(right))
    shifted["metadata"]["delineator"]["package_version"] = "other"
    identity = shifted["metadata"].get("delineator_identity")
    if isinstance(identity, dict):
        identity["package_version"] = "other"
        identity.pop("digest", None)
    assert compare_kb(left, shifted)["status"] == "refused"
    shifted = json.loads(json.dumps(right))
    shifted["metadata"]["mode"] = "reasoning"
    assert compare_kb(left, shifted)["status"] == "refused"


def test_reasoning_inputs_do_not_include_labels_or_fiducials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup
    from app.experiment_run import confirm_experiment
    from ecgpipeline import paths as pathmod
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _signal(datasets, "rec1", 80, [{"id": "1", "label": SECRET}])
    graph = tmp_path / "graphs"
    _rules_graph(graph / "demo.graphml")
    saved = save_split("synth", ["rec1"], [])
    base = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=True, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    manifest = confirm_experiment(
        pathmod.GENERATED_ROOT / "evaluation_setups",
        actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="reasoning",
        preclose=base["preclose"], execution_profile="standard", transport=base.get("transport"),
        captured_config=base.get("captured_config"),
        delineator={"strategy": "NeurokitDwt", "version": "NeurokitDwt", "package_version": "not-installed",
                    "adapter_revision": ENGINE_REVISIONS["delineation_adapter"]},
    )
    seen: list[str] = []
    models: list[ScriptedChatModel] = []

    class _Beat:
        def delineate(self, signal):
            return signal, [HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=40), leads={"II": {"R_peaks": 80}})]

    def recording_chat(*_args, **_kwargs):
        model = ScriptedChatModel(responses=[
            ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
            ai_tool_call("inspect_beat_signal", {"lead": "II", "beat_id": 1}, call_id="b"),
            ai_stop("done"),
        ])
        models.append(model)
        return model

    from app.evaluation_service import _run_v5_reasoning

    def recording_reason(*args, **kwargs):
        seen.append(json.dumps({
            "documents": kwargs.get("documents"),
            "patient_values": kwargs.get("patient_values"),
            "mapping_bundle": kwargs.get("mapping_bundle"),
            "selected_delineation": kwargs.get("selected_delineation"),
        }, default=str))
        return _run_v5_reasoning(*args, **kwargs)

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Beat(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", recording_chat)
    monkeypatch.setattr("app.evaluation_service._run_v5_reasoning", recording_reason)
    outcome = _run(tmp_path, manifest, [{"signal_id": "dataset:synth/rec1", "step": "reasoning"}])
    assert outcome["tests"][0]["status"] == "complete", outcome["tests"][0].get("failure")
    assert models
    assert any(model.captured_messages for model in models)
    tool_blob = json.dumps([model.captured_messages for model in models], default=str)
    assert "read_document" in tool_blob or "inspect_beat_signal" in tool_blob
    assert any("tool" in tool_blob.lower() for _ in [0])
    blob = tool_blob + "\n" + "\n".join(seen)
    assert SECRET not in blob
    assert MARKER not in blob


def _confirmed(root, base: dict, *, model_sha: str, reasoning_model: str):
    from app.experiment_run import confirm_experiment

    agents = json.loads(json.dumps(base["agents"]))
    agents["reasoning"]["model"] = reasoning_model
    return confirm_experiment(
        root,
        actual_kb_hash=base["kb_hash"],
        kb_locator=base["kb_locator"],
        kb_label=base.get("kb_label") or "",
        dataset_namespace=base["dataset_namespace"],
        import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"],
        split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]),
        agents=agents,
        mode="rules_only",
        preclose=base["preclose"],
        execution_profile="standard",
        transport=base.get("transport"),
        captured_config=base.get("captured_config"),
        delineator={
            "strategy": "GroundTruthLudb",
            "version": "GroundTruthLudb",
            "package_version": "fixture",
            "adapter_revision": ENGINE_REVISIONS["delineation_adapter"],
            "model_checksum": model_sha,
        },
    )


def _show_agreement(folder: Path) -> tuple[dict, dict, str]:
    import io
    from contextlib import redirect_stdout

    from app.routes.evaluation import evaluation_show
    from ecgpipeline.cli_eval import cmd_evaluate_show

    shown = evaluation_show(folder=str(folder))
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        assert cmd_evaluate_show(argparse.Namespace(folder=str(folder), json=True)) == 0
    text = io.StringIO()
    with redirect_stdout(text):
        assert cmd_evaluate_show(argparse.Namespace(folder=str(folder), json=False)) == 0
    return shown, json.loads(buffer.getvalue()), text.getvalue()


def test_compare_kb_refuses_when_only_the_model_sha_differs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup
    from ecgpipeline import paths as pathmod
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir
    from evaluation.diagnosis_metrics import compare_kb
    from evaluation.splits import save_split
    from symptom_detection.delineation_cache import CACHE

    CACHE.clear()
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1"])
    _signal(datasets, "rec1", 80, [{"id": "1", "label": "DxTrue"}])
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
    left_setup = _confirmed(root, base, model_sha="a" * 64, reasoning_model="frozen-reason")
    right_setup = _confirmed(root, base, model_sha="b" * 64, reasoning_model="frozen-reason")

    class _Beat:
        def delineate(self, signal):
            return signal, [HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=40), leads={"II": {"R_peaks": 80}})]

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Beat(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    cells = [{"signal_id": "dataset:synth/rec1", "step": "rules"}]
    left = _run(tmp_path, left_setup, cells)
    right = _run(tmp_path, right_setup, cells)
    same = _run(tmp_path, left_setup, cells)
    assert left["tests"][0]["status"] == "complete", left["tests"][0].get("failure")
    assert right["tests"][0]["status"] == "complete", right["tests"][0].get("failure")
    attempt = record_dir(root, left_setup["setup_digest"], dataset_namespace="synth", record_id="dataset:synth/rec1")
    selected = read_json(attempt / "index.json")
    stored = read_json(attempt / "attempts" / selected["selected_attempt"] / "result.json")
    stamped = stored["result"]["stages"]["delineation"]["output"]["delineator_identity"]
    assert stamped["digest"] == left["metadata"]["delineator_identity"]["digest"]
    # Ground truth reads annotations. A model checksum is not part of its identity.
    assert "model_sha256" not in stamped
    assert left["metadata"]["delineator_identity"]["digest"] == right["metadata"]["delineator_identity"]["digest"]
    matched_gt = compare_kb(left, right)
    assert matched_gt["status"] == "compared", matched_gt
    assert matched_gt.get("refusal") is None
    from delineation.delineator_identity import identity_refusal
    from delineation.openecg_pin import current_identity, set_pin_override

    set_pin_override(None)
    open_left = current_identity("OpenEcg")
    open_right = dict(open_left)
    open_right["model_sha256"] = "b" * 64
    refused = identity_refusal(
        {"metadata": {"delineator_identity": open_left}},
        {"metadata": {"delineator_identity": open_right}},
    )
    assert refused is not None
    assert refused.differing_fields == ["model_sha256"]
    assert refused.left_identity["digest"] != refused.right_identity["digest"]
    assert refused.left_identity["model_sha256"] == open_left["model_sha256"]
    assert refused.right_identity["model_sha256"] == "b" * 64
    assert refused.left_identity["strategy"] == refused.right_identity["strategy"]
    assert refused.left_identity["package_version"] == refused.right_identity["package_version"]
    assert refused.left_identity["pin_sha"] == refused.right_identity["pin_sha"]
    matched = compare_kb(left, same)
    assert matched["status"] == "compared", matched
    assert matched.get("refusal") is None


def test_within_arm_stamp_mismatch_flags_only_that_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import publish_arm_comparison, put_setup
    from app.experiment_run import confirm_experiment
    from ecgpipeline import paths as pathmod
    from ecgpipeline.store_writer import read_json, write_json
    from evaluation.attempt_store import record_dir
    from evaluation.splits import save_split
    from symptom_detection.delineation_cache import CACHE

    CACHE.clear()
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
    dwt = confirm_experiment(
        root, actual_kb_hash=base["kb_hash"], kb_locator=base["kb_locator"],
        dataset_namespace=base["dataset_namespace"], import_fingerprint=base["import_fingerprint"],
        split_id=base["split_id"], split_fingerprint=base["split_fingerprint"],
        cohort_record_ids=list(base["cohort_record_ids"]), agents=base["agents"], mode="rules_only",
        preclose=base["preclose"], execution_profile="standard", transport=base.get("transport"),
        captured_config=base.get("captured_config"),
        delineator={"strategy": "NeurokitDwt", "version": "NeurokitDwt", "package_version": "not-installed",
                    "adapter_revision": ENGINE_REVISIONS["delineation_adapter"], "model_checksum": "c" * 64},
    )

    class _Beat:
        def delineate(self, signal):
            return signal, [HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=40), leads={"II": {"R_peaks": 80}})]

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Beat(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _mapper())
    outcome = _run(tmp_path, base, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    other = _run(tmp_path, dwt, [{"signal_id": "dataset:synth/rec1", "step": "rules"}])
    assert outcome["tests"][0]["status"] == "complete", outcome["tests"][0].get("failure")
    assert other["tests"][0]["status"] == "complete", other["tests"][0].get("failure")
    clean = publish_arm_comparison(root, [base, dwt], run_dir=tmp_path / "clean-arms")
    assert clean["status"] == "done", clean
    assert clean["totals"]["delineator_identity_refusal"] is None
    assert all(row["identity_flag"] is None for row in clean["totals"]["agreement_by_diagnosis"])

    attempt = record_dir(root, dwt["setup_digest"], dataset_namespace="synth", record_id="dataset:synth/rec1")
    selected = read_json(attempt / "index.json")
    result_path = attempt / "attempts" / selected["selected_attempt"] / "result.json"
    stored = read_json(result_path)
    stamp = stored["result"]["stages"]["delineation"]["output"]["delineator_identity"]
    stamp["numpy_version"] = "9.9.9"
    write_json(result_path, stored)
    flagged_dir = _inside_evaluation(monkeypatch, tmp_path, "flagged-arms")
    flagged = publish_arm_comparison(root, [base, dwt], run_dir=flagged_dir)
    assert flagged["status"] == "done"
    rows = flagged["totals"]["agreement_by_diagnosis"]
    assert rows
    assert all(row["arm"] == "NeurokitDwt" for row in rows)
    assert all(row["identity_flag"]["type"] == "delineator_identity_mismatch" for row in rows)
    assert all(row["identity_flag"]["setup_id"] == dwt["setup_id"] for row in rows)
    shown, cli, text = _show_agreement(flagged_dir)
    assert cli["totals"]["agreement_by_diagnosis"] == shown["totals"]["agreement_by_diagnosis"]
    assert "identity_flag" in text
    assert "numpy_version" in text


def test_pin_sha_changes_the_delineation_key() -> None:
    from evaluation.setup import delineation_dependencies, stage_key

    common = dict(
        waveform_digest="wave", fs=500, lead_order=["II"], units="mV",
        window_policy="full", strategy="OpenEcg", package_version="0.11.0",
        adapter_revision=ENGINE_REVISIONS["delineation_adapter"],
    )
    first = stage_key(delineation_dependencies(**common, model_checksum="a" * 64))
    second = stage_key(delineation_dependencies(**common, model_checksum="b" * 64))
    assert first != second


def _rules_graph(path: Path, true_formula: str = "1 > 0", *, per_beat: bool = False) -> None:
    import networkx as nx

    graph = nx.DiGraph()
    graph.add_node("age", type="Patient", datatype="number", Name="Age")
    graph.add_node("missing_lab", type="Patient", datatype="number", Name="Missing")
    graph.add_node("rule_true", type="Rule", formula=true_formula)
    graph.add_node("rule_false", type="Rule", formula="1 < 0")
    graph.add_node("rule_unknown", type="Rule", formula="missing_lab > 0")
    graph.add_node("rule_or_true", type="Rule", formula="1 > 0")
    graph.add_node("rule_or_false", type="Rule", formula="1 < 0")
    for name in ("DxTrue", "DxFalse", "DxUnknown", "DxOr"):
        graph.add_node(name, type="Diagnosis", Name=name)
    for rule, diagnosis in (
        ("rule_true", "DxTrue"),
        ("rule_false", "DxFalse"),
        ("rule_unknown", "DxUnknown"),
        ("rule_or_true", "DxOr"),
        ("rule_or_false", "DxOr"),
    ):
        graph.add_edge(rule, diagnosis, relationship="results_in")
    if per_beat:
        graph.add_node("beat_mixed", type="ECG", feature_script="ecg_features/beat_mixed.py", feature_scope="beat")
        graph.add_node("beat_or", type="ECG", feature_script="ecg_features/beat_or.py", feature_scope="beat")
        graph.add_node("rule_beat_mixed", type="Rule", formula="beat_mixed == True")
        graph.add_node("rule_beat_or", type="Rule", formula="beat_or == True")
        graph.add_node("DxBeatMixed", type="Diagnosis", Name="DxBeatMixed")
        graph.add_node("DxBeatOr", type="Diagnosis", Name="DxBeatOr")
        graph.add_edge("beat_mixed", "rule_beat_mixed", relationship="triggers")
        graph.add_edge("beat_or", "rule_beat_or", relationship="triggers")
        graph.add_edge("rule_beat_mixed", "DxBeatMixed", relationship="results_in")
        graph.add_edge("rule_beat_or", "DxBeatOr", relationship="results_in")
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, path)
    features = path.parent / "ecg_features"
    features.mkdir(exist_ok=True)
    (features / "age.py").write_text("VALUE = 1\n", encoding="utf-8")
    if per_beat:
        (features / "beat_mixed.py").write_text(
            "def compute(ecg):\n"
            "    beats = list(ecg.beats)\n"
            "    if not beats:\n"
            "        return {}\n"
            "    return {beats[0].beat_id: False}\n",
            encoding="utf-8",
        )
        (features / "beat_or.py").write_text(
            "def compute(ecg):\n"
            "    beats = list(ecg.beats)\n"
            "    found = {}\n"
            "    if beats:\n"
            "        found[beats[0].beat_id] = False\n"
            "    if len(beats) > 1:\n"
            "        found[beats[1].beat_id] = True\n"
            "    return found\n",
            encoding="utf-8",
        )


def test_real_rules_stage_feeds_true_false_unknown_and_or(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_job import put_setup
    from app.routes.evaluation import evaluation_runs, evaluation_show
    from evaluation.splits import save_split

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    _catalog(datasets, ["rec1", "rec2"])
    labels = [
        {"id": "1", "label": "DxTrue"},
        {"id": "2", "label": "DxFalse"},
        {"id": "3", "label": "DxUnknown"},
        {"id": "4", "label": "DxOr"},
    ]
    _signal(datasets, "rec1", 80, labels)
    _signal(datasets, "rec2", 90, [{"id": "1", "label": "DxTrue"}], text="rec2-marker " + QUOTE)
    graph = tmp_path / "graphs"
    _rules_graph(graph / "demo.graphml")
    saved = save_split("synth", ["rec1", "rec2"], [])
    manifest = put_setup(
        _agents(), kb="demo.graphml", graph_root=graph, delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="synth",
        cohort_record_ids=["dataset:synth/rec1", "dataset:synth/rec2"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )

    class _Beat:
        def delineate(self, signal):
            return signal, [
                HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=40), leads={"II": {"R_peaks": 80}}),
                HeartbeatRecord(beat_id=2, boundary=BeatBoundary(start=40, end=80), leads={"II": {"R_peaks": 200}}),
            ]

    class _Boom(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if any("rec2-marker" in str(getattr(message, "content", "") or "") for message in messages):
                raise RuntimeError("mapper failed")
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Beat(), name))
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _Boom(responses=[
        ai_tool_call("read_document", {"doc": "context", "page": 1}, call_id="r"),
        ai_tool_call("submit_value", {"node": "age", "value": 70, "polarity": "asserted", "quotes": [QUOTE]}, call_id="s"),
        ai_stop("done"),
    ]))
    outcome = _run(tmp_path, manifest, [
        {"signal_id": "dataset:synth/rec1", "step": "rules"},
        {"signal_id": "dataset:synth/rec2", "step": "rules"},
    ])
    assert outcome["tests"][0]["status"] == "complete", outcome["tests"][0].get("failure")
    assert outcome["tests"][1]["status"] == "incomplete"
    quality = {row["id"]: row for row in outcome["totals"]["kb_quality"]["diagnoses"]}
    assert quality["DxTrue"]["strict"]["tp"] >= 1
    assert quality["DxTrue"]["lenient"]["tp"] >= 1
    assert quality["DxFalse"]["strict"]["fn"] >= 1
    assert quality["DxUnknown"]["strict"]["unknown_prediction"] >= 1
    assert quality["DxUnknown"]["strict"]["fn"] == 0
    assert quality["DxOr"]["strict"]["tp"] >= 1
    assert quality["DxTrue"]["errors"] >= 1
    assert quality["DxTrue"]["cohort"] == 2
    by_name = {row["diagnosis"]: row for row in outcome["tests"][0]["kb_observations"]}
    assert by_name["DxTrue"]["prediction"] == "present"
    assert by_name["DxFalse"]["prediction"] == "absent"
    assert by_name["DxUnknown"]["prediction"] == "unknown"
    assert by_name["DxOr"]["prediction"] == "present"
    from ecgpipeline import paths as pathmod
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir
    from symptom_detection.AnomalyDetector import AnomalyDetector

    assert AnomalyDetector.reduce_stored_rule_value(float("nan")) is True
    assert AnomalyDetector._value_is_true(float("nan")) is True
    assert AnomalyDetector.reduce_stored_rule_value([False, None]) is None
    assert AnomalyDetector.reduce_stored_rule_value([False, True]) is True
    attempt = record_dir(
        pathmod.GENERATED_ROOT / "evaluation_setups", manifest["setup_digest"],
        dataset_namespace="synth", record_id="dataset:synth/rec1",
    )
    selected = read_json(attempt / "index.json")
    stored = read_json(attempt / "attempts" / selected["selected_attempt"] / "result.json")
    rules_output = stored["result"]["stages"]["rules"]["output"]
    fired = set(rules_output["rules"].get("resulting_diagnoses") or [])
    import networkx as nx
    import numpy as np
    from symptom_detection.beat_ir import build_ir_from_heartbeat_records

    per_beat = nx.DiGraph()
    per_beat.add_node("amp", type="ECG", ecg_feature={"name": "r_amplitude", "lead": "II"})
    per_beat.add_node("rule_high", type="Rule", formula="amp > 0.5")
    per_beat.add_node("DxHigh", type="Diagnosis", Name="DxHigh")
    per_beat.add_edge("amp", "rule_high", relationship="triggers")
    per_beat.add_edge("rule_high", "DxHigh", relationship="results_in")
    signal = np.zeros(800)
    signal[80] = 1.0
    signal[400] = 0.1
    per_ir = build_ir_from_heartbeat_records(
        [
            HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=200), leads={"II": {"R_peaks": 80}}),
            HeartbeatRecord(beat_id=2, boundary=BeatBoundary(start=200, end=600), leads={"II": {"R_peaks": 400}}),
        ],
        fs=500,
        lead_names=["II"],
        signal_length=800,
    )
    per_result = AnomalyDetector(per_beat).evaluate_rules({"II": signal}, 500, per_ir, include_trace=True)
    per_trace = {row["rule_name"]: row for row in per_result["trace"]["rules"]}
    per_value = list(per_trace["rule_high"]["value"])
    assert False in [bool(item) if item is not None else None for item in per_value]
    assert True in [bool(item) if item is not None else None for item in per_value]
    reduced = AnomalyDetector.reduce_stored_rule_value(per_value)
    assert ("DxHigh" in set(per_result["resulting_diagnoses"])) is (reduced is True)
    for row in outcome["tests"][0]["kb_observations"]:
        if row["prediction"] == "present":
            assert row["diagnosis"] in fired
        if row["prediction"] == "absent":
            assert row["diagnosis"] not in fired
    shown = evaluation_show(folder=outcome["folder"])
    listed = evaluation_runs(kb=str(outcome["kb"]))
    match = next(item for item in listed["evaluations"] if item.get("folder") == outcome["folder"])
    assert match["totals"]["kb_quality"]["diagnoses"]
    assert shown["totals"]["kb_quality"]["diagnoses"]

