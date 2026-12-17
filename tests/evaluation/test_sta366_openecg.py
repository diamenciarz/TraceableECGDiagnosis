"""STA-366: one OpenECG default, fail closed, identity in the cache and the run."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from delineation.cpu_class import cpu_class
from delineation.errors import DelineatorInferenceError, DelineatorUnavailable, DelineatorUnverified
from delineation.delineator_identity import COMPARISON_FIELDS, delineator_identity, identity_refusal
from delineation.openecg_pin import load_committed_pin, set_pin_override

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _bad_pin() -> dict:
    pin = dict(load_committed_pin())
    pin["model_sha256"] = "0" * 64
    return pin


def test_strategies_route_and_delineate_refuse_a_bad_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    from delineation.delineation_models.NeurokitProminence import NeuroKitProminenceDelineator

    built = {"n": 0}
    real = NeuroKitProminenceDelineator.__init__

    def counting(self, *args, **kwargs):
        built["n"] += 1
        return real(self, *args, **kwargs)

    monkeypatch.setattr(NeuroKitProminenceDelineator, "__init__", counting)
    set_pin_override(_bad_pin())
    try:
        from app.main import app

        client = TestClient(app)
        listed = client.get("/api/delineation/strategies")
        assert listed.status_code == 200
        body = listed.json()
        assert body["default_strategy"] == "OpenEcg"
        assert "active_strategy" not in body
        row = next(item for item in body["statuses"] if item["strategy"] == "OpenEcg")
        assert row["status"] == "unverified"
        assert row["reason"]
        refused = client.post(
            "/api/signals/delineate",
            json={"signal_id": "uploaded:none/none", "delineation_strategy": ""},
        )
        assert refused.status_code == 409
        payload = refused.json()
        assert set(payload) >= {"strategy", "status", "reason"}
        assert payload["status"] == "unverified"
        assert payload["strategy"] == "OpenEcg"
        assert built["n"] == 0
    finally:
        set_pin_override(None)


def test_removed_env_fails_cli_and_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEFAULT_DELINEATION_STRATEGY", "NeurokitProminence")
    from ecgpipeline.cli import main

    code = main([])
    assert code == 1
    from app.main import app

    with pytest.raises(DelineatorUnavailable, match="removed"):
        with TestClient(app):
            pass


def test_fill_propagates_load_refusal_and_all_zero_frames_cache_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delineation.delineation_models.OpenEcg import OpenEcgDelineator, reset_openecg_model
    from openecg.layered import LayeredCodec
    from symptom_detection.delineation_cache import CACHE_DIR, SignalDelineationCache
    from symptom_detection.signal_eval import fill_delineation

    reset_openecg_model()
    set_pin_override(None)
    monkeypatch.setattr(
        "delineation.delineation_models.OpenEcg.read_bundled_onnx_bytes",
        lambda: (_ for _ in ()).throw(FileNotFoundError("missing onnx")),
    )
    signal = {"sampling_rate": 500, "channels": {"II": np.sin(np.linspace(0, 40, 500)).astype(np.float32)}}

    class _Loaded:
        labels: dict = {}
        signal_id = "uploaded:sta366/load"
        source_kind = "uploaded"
        sampling_rate = 500

    with pytest.raises(DelineatorUnavailable):
        OpenEcgDelineator()
    cache = SignalDelineationCache(n_samples=500)
    with pytest.raises(DelineatorUnavailable):
        fill_delineation(
            cache=cache,
            delineator=OpenEcgDelineator(),
            selected_strategy="OpenEcg",
            loaded_signal=_Loaded(),
            full_channels=signal["channels"],
            start=0,
            end=500,
            n_samples=500,
            fs=500,
            source_path=None,
            signal_id="uploaded:sta366/load",
            persist=True,
            include_expert_locator=False,
        )
    assert cache.beats == []

    reset_openecg_model()
    monkeypatch.undo()

    def zeros(series, fs, model):
        del model
        count = int(np.asarray(series).size)
        return LayeredCodec(fs=int(fs), channels=np.zeros((3, count), dtype=np.uint8))

    monkeypatch.setattr("openecg.layered.encode_stream", zeros)
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", cache_dir)
    fresh = SignalDelineationCache(n_samples=500)
    filled = fill_delineation(
        cache=fresh,
        delineator=OpenEcgDelineator(),
        selected_strategy="OpenEcg",
        loaded_signal=_Loaded(),
        full_channels={"II": np.sin(np.linspace(0, 40, 500)).astype(np.float32)},
        start=0,
        end=500,
        n_samples=500,
        fs=500,
        source_path=None,
        signal_id="uploaded:sta366/zeros",
        persist=True,
        include_expert_locator=False,
    )
    assert filled is False
    assert fresh.beats == []
    assert fresh.inference_reason
    assert not cache_dir.exists() or list(cache_dir.rglob("*")) == []
    import symptom_detection.delineation_cache as cache_mod

    assert cache_mod.CACHE_DIR == cache_dir
    reset_openecg_model()


def test_identity_changes_delineation_key_and_not_patient_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.cache_resolve import delineation_key_for
    from symptom_detection.delineation_cache import cache_key, clear_cache, get_cache, save_cache
    from symptom_detection.rule_cache import _rule_key, patient_values_key

    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "delin")
    clear_cache()
    signal_id = "uploaded:sta366/key"
    first = delineation_key_for(signal_id, "OpenEcg")
    values = patient_values_key({"age": 70})
    rule_first = _rule_key(signal_id, "Graph.graphml", "OpenEcg", "scripts", values)
    set_pin_override(_bad_pin())
    try:
        second = delineation_key_for(signal_id, "OpenEcg")
        rule_second = _rule_key(signal_id, "Graph.graphml", "OpenEcg", "scripts", values)
    finally:
        set_pin_override(None)
    assert first != second
    assert rule_first != rule_second
    assert patient_values_key({"age": 70}) == values
    path_a = cache_key(signal_id, "OpenEcg", content_hash="sh1:abc", identity_digest="digest-a")
    path_b = cache_key(signal_id, "OpenEcg", content_hash="sh1:abc", identity_digest="digest-b")
    assert path_a != path_b
    from symptom_detection.delineation_cache import SignalDelineationCache

    entry = SignalDelineationCache(n_samples=8, beats=[])
    entry.covered_ranges = [(0, 8)]
    entry.identity_digest = "digest-a"
    save_cache(signal_id, "OpenEcg", entry, content_hash="sh1:abc", identity_digest="digest-a")
    hit = get_cache(signal_id, "OpenEcg", content_hash="sh1:abc", identity_digest="digest-a", n_samples=8)
    miss = get_cache(signal_id, "OpenEcg", content_hash="sh1:abc", identity_digest="digest-b", n_samples=8)
    assert hit.covered_ranges == [(0, 8)]
    assert miss.covered_ranges == []


def test_confirm_then_start_job_refuses_identity_and_used_strategy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.evaluation.test_sta375_foundation import _agents, _graph, _isolate, _write_record

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text="Age is 70 years.")
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    from evaluation.splits import save_split
    from app.evaluation_job import put_setup, start_job

    saved = save_split("synth", ["rec1"], [])
    manifest = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator=None,
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=[signal_id],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    assert manifest["delineator"]["strategy"] == "OpenEcg"
    assert manifest["delineator"]["cpu_class"] == cpu_class()
    assert manifest["delineator"]["graph_optimization_level"] == "ORT_ENABLE_BASIC"
    assert manifest["delineator"]["thread_count"] == "1"
    from app.experiment_run import confirm_experiment
    from ecgpipeline.paths import GENERATED_ROOT

    shifted_block = json.loads(json.dumps(manifest["delineator"]))
    shifted_block["cpu_class"] = "arm64+neon"
    shifted_block["provenance"]["cpu_class"] = "arm64+neon"
    shifted = confirm_experiment(
        GENERATED_ROOT / "evaluation_setups",
        actual_kb_hash=manifest["kb_hash"],
        kb_locator=manifest["kb_locator"],
        dataset_namespace=manifest["dataset_namespace"],
        import_fingerprint=manifest["import_fingerprint"],
        split_id=manifest["split_id"],
        split_fingerprint=manifest["split_fingerprint"],
        cohort_record_ids=list(manifest["cohort_record_ids"]),
        agents=manifest["agents"],
        mode=manifest["mode"],
        preclose=manifest["preclose"],
        execution_profile=manifest["execution_profile"],
        transport=manifest.get("transport"),
        captured_config=manifest.get("captured_config"),
        delineator=shifted_block,
    )
    refused = start_job(
        [{"signal_id": signal_id, "step": "delineation"}],
        setup_id=manifest["setup_id"],
        delineator=None,
        cost_limit_usd=None,
        splits={},
        kb="demo.graphml",
        graph_root=graph,
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        pinned_setup=shifted,
        background=False,
    )
    failure = str(refused["tests"][0].get("failure") or refused["tests"][0].get("status"))
    assert "cpu_class" in failure
    assert "rules" not in (refused["tests"][0].get("stages") or {})

    empty_block = json.loads(json.dumps(manifest["delineator"]))
    empty_block["model_checksum"] = ""
    empty_block["model_sha256"] = ""
    empty_block["provenance"]["verified"] = False
    empty_block["provenance"]["model_sha256"] = ""
    empty = confirm_experiment(
        GENERATED_ROOT / "evaluation_setups",
        actual_kb_hash=manifest["kb_hash"],
        kb_locator=manifest["kb_locator"],
        dataset_namespace=manifest["dataset_namespace"],
        import_fingerprint=manifest["import_fingerprint"],
        split_id=manifest["split_id"],
        split_fingerprint=manifest["split_fingerprint"],
        cohort_record_ids=list(manifest["cohort_record_ids"]),
        agents=manifest["agents"],
        mode=manifest["mode"],
        preclose=manifest["preclose"],
        execution_profile=manifest["execution_profile"],
        transport=manifest.get("transport"),
        captured_config=manifest.get("captured_config"),
        delineator=empty_block,
    )
    unverified = start_job(
        [{"signal_id": signal_id, "step": "delineation"}],
        setup_id=manifest["setup_id"],
        delineator=None,
        cost_limit_usd=None,
        splits={},
        kb="demo.graphml",
        graph_root=graph,
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        pinned_setup=empty,
        background=False,
    )
    text = str(unverified["tests"][0].get("failure") or "")
    assert "not verified" in text


def test_recorded_reader_ignores_other_strategy_and_missing_identity() -> None:
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.delineation_cache import (
        NotRecorded,
        clear_cache,
        get_cache,
        recorded_delineation,
    )
    from symptom_detection.delineation_runtime import get_delineator

    clear_cache()
    other = get_cache("uploaded:sta366/rec", "NeurokitProminence", identity_digest="other", n_samples=20)
    other.beats = [HeartbeatRecord(beat_id=0, boundary=BeatBoundary(0, 20), leads={"II": {"R_peaks": 10}})]
    other.covered_ranges = [(0, 20)]
    wanted = get_cache("uploaded:sta366/rec", "OpenEcg", identity_digest="open-1", n_samples=20)
    wanted.covered_ranges = [(0, 20)]
    wanted.identity_digest = "open-1"
    found = recorded_delineation({
        "signal_id": "uploaded:sta366/rec",
        "delineation_strategy": "OpenEcg",
        "delineator_identity_digest": "open-1",
    })
    assert not isinstance(found, NotRecorded)
    assert found.identity_digest == "open-1"
    assert found is wanted
    missing = recorded_delineation({"signal_id": "uploaded:sta366/rec"})
    assert isinstance(missing, NotRecorded)
    called = {"n": 0}
    real = get_delineator

    def spy(name=None):
        called["n"] += 1
        return real(name)

    import symptom_detection.delineation_runtime as runtime

    runtime.get_delineator = spy
    try:
        again = recorded_delineation({"signal_id": "uploaded:sta366/bare"})
    finally:
        runtime.get_delineator = real
    assert isinstance(again, NotRecorded)
    assert called["n"] == 0


def test_reasoning_cache_becomes_legacy_when_identity_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.reasoning_cache import ReasoningCacheEntry, get_reasoning_cache

    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", tmp_path / "reasoning")
    import app.reasoning_cache as cache_mod

    cache_mod.clear_reasoning_cache()
    monkeypatch.setattr(
        "app.cache_resolve.delineation_key_for",
        lambda signal_id, strategy, identity_digest=None: "old-key",
    )
    old = get_reasoning_cache("uploaded:sta366/reason", "kb", 0.0, None, "OpenEcg", "V10")
    old.diagnoses = {"dx": cache_mod.DiagnosisReasoning()}
    assert old.inputs.get("delineation_key") == "old-key"
    monkeypatch.setattr(
        "app.cache_resolve.delineation_key_for",
        lambda signal_id, strategy, identity_digest=None: "new-key",
    )
    current = get_reasoning_cache("uploaded:sta366/reason", "kb", 0.0, None, "OpenEcg", "V10")
    assert current.inputs.get("delineation_key") == "new-key"
    assert not current.diagnoses
    # The old key's entry is neither the exact key nor reachable through the run-key alias.
    assert current is not old
    assert isinstance(ReasoningCacheEntry(), ReasoningCacheEntry)


def test_demo_fixture_e_loads_with_zero_model_calls(tmp_path: Path) -> None:
    import onnxruntime as ort
    from ecgpipeline.demo_fixture import EXPECTED_KB_HASH, load_demo_fixture
    from ecgpipeline.paths import REPO_ROOT
    from symptom_detection.delineation_cache import NotRecorded, recorded_delineation

    fixture = REPO_ROOT / "data" / "demo" / "E"
    signal = fixture / "uploaded" / "Demo_patient_E" / "ecg_2026-11-02_1144" / "signal.npy"
    before = hashlib.sha256(signal.read_bytes()).hexdigest()
    scope_path = (
        fixture / "generated" / "reasoning_runs" / "run_20261028_175641_sex_enum"
        / "uploaded" / "Demo_patient_E" / "ecg_2026-11-02_1144-run-d4cd9032" / "V8" / "run_scope.json"
    )
    scope_before = scope_path.read_bytes()
    calls = {"n": 0}
    real = ort.InferenceSession

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    ort.InferenceSession = wrapped
    try:
        load_demo_fixture(
            active_kb_hash=EXPECTED_KB_HASH,
            uploaded_root=tmp_path / "uploaded",
            generated_root=tmp_path / "generated",
            repo_root=REPO_ROOT,
        )
    finally:
        ort.InferenceSession = real
    assert calls["n"] == 0
    assert hashlib.sha256(signal.read_bytes()).hexdigest() == before
    assert scope_path.read_bytes() == scope_before
    scope = json.loads(scope_before)
    found = recorded_delineation(scope)
    assert isinstance(found, NotRecorded)


_ONNX_SUBPROCESS_TIMEOUT_S = 180.0


def _run_onnx_subprocess(script: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=_ONNX_SUBPROCESS_TIMEOUT_S,
        stdin=subprocess.DEVNULL,
    )


def test_repeat_process_matches_and_matches_single_thread_onnxcodec() -> None:
    from delineation.delineation_models.OpenEcg import PinnedOnnxCodec, build_openecg_session, read_bundled_onnx_bytes
    from openecg.deploy import OnnxCodec

    script = (
        "import hashlib, numpy as np\n"
        "from delineation.delineation_models.OpenEcg import PinnedOnnxCodec, build_openecg_session, read_bundled_onnx_bytes\n"
        "series = np.zeros(5000, dtype=np.float32)\n"
        "width = np.arange(-20, 21, dtype=np.float32)\n"
        "pulse = np.exp(-0.5 * (width / 4.0) ** 2).astype(np.float32)\n"
        "for center in range(250, 5000 - 21, 400):\n"
        "    series[center - 20:center + 21] += pulse\n"
        "assert float(series.max()) > float(series.min())\n"
        "codec = PinnedOnnxCodec(build_openecg_session(read_bundled_onnx_bytes()))\n"
        "frame = np.asarray(codec.encode(series, fs=500).frame)\n"
        "assert float(frame.max()) != float(frame.min())\n"
        "print(hashlib.sha256(frame.tobytes()).hexdigest())\n"
    )
    env = os.environ.copy()
    root = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    first = _run_onnx_subprocess(script, env)
    second = _run_onnx_subprocess(script, env)
    assert first.stdout.strip() == second.stdout.strip()
    series = np.zeros(5000, dtype=np.float32)
    width = np.arange(-20, 21, dtype=np.float32)
    pulse = np.exp(-0.5 * (width / 4.0) ** 2).astype(np.float32)
    for center in range(250, 5000 - 21, 400):
        series[center - 20:center + 21] += pulse
    assert float(series.max()) > float(series.min())
    session = build_openecg_session(read_bundled_onnx_bytes())
    ours = np.asarray(PinnedOnnxCodec(session).encode(series, fs=500).frame)
    codec = OnnxCodec.__new__(OnnxCodec)
    codec._sess = session
    codec._inp = session.get_inputs()[0].name
    names = [item.name for item in session.get_outputs()]
    codec._idx = {head: next(index for index, name in enumerate(names) if head in name) for head in ("frame", "beat", "rhythm")}
    codec.SEQ = 5000
    theirs = np.asarray(codec.encode(series, fs=500).frame)
    assert float(np.max(ours)) != float(np.min(ours))
    assert np.array_equal(ours, theirs)


def test_comparisons_name_cpu_class_and_ort_version(monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluation.arm_agreement import _same_strategy_identity_flag, compare_selected_arms
    from evaluation.diagnosis_metrics import compare_kb
    from delineation.openecg_pin import current_identity

    base = current_identity("OpenEcg")
    other = dict(base)
    other["cpu_class"] = "arm64+neon"
    other["onnxruntime_version"] = "1.20.1"
    left = {"metadata": {"delineator_identity": base}, "dataset_namespace": "ludb", "import_fingerprint": "a", "split_fingerprint": "b", "mode": "rules_only", "label_policy": "one"}
    right = {"metadata": {"delineator_identity": other}, "dataset_namespace": "ludb", "import_fingerprint": "a", "split_fingerprint": "b", "mode": "rules_only", "label_policy": "one"}
    refused = compare_kb(left, right)
    assert refused["status"] == "refused"
    fields = refused["refusal"]["differing_fields"]
    assert "cpu_class" in fields
    assert "onnxruntime_version" in fields
    shared = {
        "dataset_namespace": "ludb",
        "cohort_record_ids": ["dataset:ludb/1"],
        "import_fingerprint": "a",
        "split_fingerprint": "b",
        "kb_hash": "kb",
        "mode": "rules_only",
        "agents": {},
        "preclose": {},
        "execution_profile": "standard",
    }
    expert = {**shared, "setup_id": "gt", "arm": "GroundTruthLudb", "delineator": {"strategy": "GroundTruthLudb"}}
    one = {**shared, "setup_id": "a", "arm": "OpenEcg", "delineator": {**base, "strategy": "OpenEcg"}}
    two = {**shared, "setup_id": "b", "arm": "OpenEcg", "delineator": {**other, "strategy": "OpenEcg"}}
    flag = _same_strategy_identity_flag(two, [one, two])
    assert flag is not None
    assert "cpu_class" in flag["differing_fields"]
    monkeypatch.setattr("evaluation.attempt_store.selected_attempt", lambda *_args, **_kwargs: None)
    compared = compare_selected_arms(Path("/tmp/sta366-no-attempts"), [expert, one, two])
    named = []
    for item in compared.get("identity_flags") or []:
        named.extend(item.get("differing_fields") or [])
    assert "cpu_class" in named
    assert "onnxruntime_version" in named
    assert "cpu_class" in COMPARISON_FIELDS
    mismatch = identity_refusal(delineator_identity(base), delineator_identity(other))
    assert mismatch is not None
    assert "cpu_class" in mismatch.differing_fields


def test_session_is_basic_and_single_threaded(monkeypatch: pytest.MonkeyPatch) -> None:
    import onnxruntime as ort
    from delineation.delineation_models.OpenEcg import build_openecg_session, read_bundled_onnx_bytes

    seen = {}
    real = ort.InferenceSession

    def wrapped(model, sess_options=None, providers=None):
        seen["intra"] = sess_options.intra_op_num_threads
        seen["inter"] = sess_options.inter_op_num_threads
        seen["level"] = sess_options.graph_optimization_level
        seen["mode"] = sess_options.execution_mode
        seen["providers"] = list(providers or [])
        return real(model, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(ort, "InferenceSession", wrapped)
    build_openecg_session(read_bundled_onnx_bytes())
    assert seen["intra"] == 1
    assert seen["inter"] == 1
    assert seen["level"] == ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    assert seen["providers"] == ["CPUExecutionProvider"]
    assert seen["mode"] == ort.ExecutionMode.ORT_SEQUENTIAL


def test_cpu_class_is_architecture_plus_tier() -> None:
    label = cpu_class()
    assert "+" in label
    assert "Intel" not in label
    assert "AMD" not in label
    arch, _tier = label.split("+", 1)
    assert arch in {"x86_64", "amd64", "aarch64", "arm64"}


def test_no_report_call_and_one_session_constructor() -> None:
    root = Path(__file__).resolve().parents[2] / "src"
    report_hits = []
    session_hits = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "openecg.report(" in text or "report(" in text and "openecg" in text and "def report" not in text:
            if "openecg.report" in text:
                report_hits.append(str(path))
        if "InferenceSession(" in text:
            session_hits.append(path.relative_to(root).as_posix())
    assert report_hits == []
    assert session_hits == ["delineation/delineation_models/OpenEcg.py"]


def test_prominence_heart_rate_does_not_load_openecg(monkeypatch: pytest.MonkeyPatch) -> None:
    from delineation.delineation_models.NeurokitProminence import NeuroKitProminenceDelineator
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.evaluate_recording import evaluate_recording
    from reasoning.report_measurements import collect_measurement_rows

    calls = {"verified": 0, "delineator": 0}

    def verified(*args, **kwargs):
        calls["verified"] += 1
        raise AssertionError("require_verified")

    def delineator(*args, **kwargs):
        calls["delineator"] += 1
        raise AssertionError("get_delineator")

    monkeypatch.setattr("delineation.openecg_pin.require_verified", verified)
    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", delineator)
    set_pin_override(_bad_pin())
    try:
        n = 2500
        series = np.zeros(n, dtype=np.float32)
        for center in range(200, n - 3, 500):
            series[center - 2:center + 3] = np.array([0.2, 0.8, 1.2, 0.8, 0.2], dtype=np.float32)
        signal = {"sampling_rate": 500, "channels": {lead: series.copy() for lead in LEADS}}
        result = evaluate_recording(
            signal,
            delineator=NeuroKitProminenceDelineator(),
            requested_metrics=[("II", "heart_rate")],
        )
        number = result["metrics"][("II", "heart_rate")]["number"]
        assert number is not None and float(number) > 0
        beats = [
            HeartbeatRecord(0, BeatBoundary(0, 500), {"II": {"R_peaks": 100}}, anchor=100),
            HeartbeatRecord(1, BeatBoundary(500, 1000), {"II": {"R_peaks": 600}}, anchor=600),
        ]
        rows = collect_measurement_rows(
            {
                "signal_id": "uploaded:sta366/prominence",
                "delineation_strategy": "NeurokitProminence",
                "delineator_identity_digest": "recorded-prominence",
            },
            signal={"sampling_rate": 500, "channels": {"II": np.zeros(1000, dtype=np.float32)}},
            heartbeats=beats,
        )
        heart = next(row for row in rows if row.get("id") == "rate")
        assert heart.get("value") is not None and float(heart["value"]) > 0
        assert calls == {"verified": 0, "delineator": 0}
    finally:
        set_pin_override(None)


def test_caches_for_ignores_prominence_store_and_other_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    from reasoning.long_signal import _caches_for
    from symptom_detection.delineation_cache import identity_digest_for
    from symptom_detection.rule_cache import clear_rule_cache, get_rule_cache

    monkeypatch.setattr("reasoning.long_signal.load_rerun_window", lambda state: None)
    clear_rule_cache()
    signal_id = "uploaded:sta366/rules"
    prominence = get_rule_cache(signal_id, "Graph.graphml", 0.0, None, "NeurokitProminence")
    prominence.store.snapshots["0"] = {"rules": {"prominence": True}}
    current = get_rule_cache(signal_id, "Graph.graphml", 0.0, None, "OpenEcg")
    current.store.snapshots["0"] = {"rules": {"openecg": True}}
    current_digest = identity_digest_for("OpenEcg", None)

    class _Read:
        def payload(self, _store):
            return self.case

    class _State:
        run_dir = Path("/tmp/sta366-not-a-run")

        def __init__(self, case):
            self._read = _Read()
            self._read.case = case

        def read(self):
            return self._read

    def case(digest: str) -> dict:
        return {
            "signal_id": signal_id,
            "run_scope": {
                "signal_id": signal_id,
                "delineation_strategy": "OpenEcg",
                "delineator_identity_digest": digest,
            },
        }

    other = _caches_for(_State(case("digest-not-current")))
    assert other["rule_store"] is None
    matched = _caches_for(_State(case(current_digest)))
    assert matched["rule_store"] is current.store
    assert matched["rule_store"] is not prominence.store
    clear_rule_cache()


def test_load_recording_slice_uses_recorded_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    from reasoning.long_signal import _load_recording_slice
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

    seen: list[object] = []

    class _Delineator:
        def _clean_signal(self, signal):
            return signal

    def spy(strategy=None):
        seen.append(strategy)
        return _Delineator(), strategy

    class _Loaded:
        sampling_rate = 500
        signal = {"II": np.ones(80, dtype=np.float32)}

    class _Settings:
        signal_root_resolved = Path("/tmp")
        uploaded_signal_root_resolved = Path("/tmp")

    monkeypatch.setattr("symptom_detection.signal_eval.get_delineator", spy)
    monkeypatch.setattr("symptom_detection.signal_eval.load_agent_signal", lambda *args, **kwargs: _Loaded())
    monkeypatch.setattr("reasoning.seed._settings", lambda: _Settings())

    class _Read:
        def payload(self, _store):
            return {
                "signal_id": "uploaded:sta366/slice",
                "delineation_stamp": {
                    "signal_id": "uploaded:sta366/slice",
                    "delineation_strategy": "NeurokitProminence",
                    "delineator_identity_digest": "recorded-digest",
                },
            }

    class _State:
        run_dir = Path("/tmp/sta366-slice")

        def read(self):
            return _Read()

    record = HeartbeatRecord(0, BeatBoundary(0, 40), {"II": {"R_peaks": 10}})
    _load_recording_slice(_State(), "II", record)
    assert seen == ["NeurokitProminence"]
    assert None not in seen
    assert "" not in seen


def test_equal_unknown_cpu_class_is_a_caveat_not_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluation.diagnosis_metrics import compare_kb
    from delineation.openecg_pin import current_identity

    monkeypatch.setattr("delineation.cpu_class.cpu_class", lambda: "x86_64+unknown")
    set_pin_override(None)
    ident = current_identity("OpenEcg")
    assert ident["cpu_class"] == "x86_64+unknown"
    assert ident["cpu_class_scheme"] == "mlas-1.31.1"
    assert identity_refusal(ident, dict(ident)) is None
    shared = {
        "dataset_namespace": "ludb",
        "import_fingerprint": "a",
        "split_fingerprint": "b",
        "mode": "rules_only",
        "label_policy": "one",
    }
    left = {**shared, "metadata": {"delineator_identity": ident}}
    right = {**shared, "metadata": {"delineator_identity": dict(ident)}}
    compared = compare_kb(left, right)
    assert compared["status"] == "compared"
    assert compared.get("flags") == ["cpu_class_unmeasured"]


def test_dispatch_class_folds_amx_and_names_windows_and_apple_silicon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import platform

    base = {
        "avx2": True,
        "fma3": True,
        "avx512f": True,
        "avx512vnni": True,
        "avx_vnni": False,
    }
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        "delineation.cpu_class._linux_dispatch_features",
        lambda: {**base, "amx_int8": True},
    )
    with_amx = cpu_class()
    monkeypatch.setattr(
        "delineation.cpu_class._linux_dispatch_features",
        lambda: {**base, "amx_int8": False},
    )
    without_amx = cpu_class()
    assert with_amx == without_amx == "x86_64+avx512-vnni"

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(
        "delineation.cpu_class._windows_dispatch_features",
        lambda: {
            "avx2": True,
            "fma3": True,
            "avx512f": False,
            "avx512vnni": False,
            "avx_vnni": False,
            "amx_int8": False,
        },
    )
    assert cpu_class() == "x86_64+avx2"

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    assert cpu_class() == "arm64+neon+unknown"


def test_windows_avx2_setup_runs_fresh_then_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import platform

    from app.evaluation_job import put_setup
    from app.experiment_run import run_record
    from evaluation.splits import save_split
    import ecgpipeline.paths as paths
    from tests.evaluation.test_sta375_foundation import _agents, _graph, _isolate, _write_record

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(
        "delineation.cpu_class._windows_dispatch_features",
        lambda: {
            "avx2": True,
            "fma3": True,
            "avx512f": False,
            "avx512vnni": False,
            "avx_vnni": False,
            "amx_int8": False,
        },
    )
    set_pin_override(None)
    assert cpu_class() == "x86_64+avx2"
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text="Age is 70 years.")
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    manifest = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator=None,
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=[signal_id],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    assert manifest["delineator"]["cpu_class"] == "x86_64+avx2"
    calls = {"n": 0}
    pin = manifest["delineator"].get("provenance") or {}

    def produce(**_kwargs):
        calls["n"] += 1
        return {
            "status": "complete",
            "strategy": "OpenEcg",
            "used_strategy": "OpenEcg",
            "provenance": dict(pin),
            "delineator_identity": delineator_identity(manifest),
        }

    kwargs = dict(
        dataset_namespace="synth",
        record_id=signal_id,
        actual_kb_hash=str(manifest["kb_hash"]),
        waveform_digest="wave-366-win",
        fs=500,
        lead_order=list(LEADS),
        produce_delineation=produce,
        requested_stages=["delineation"],
    )
    root = paths.GENERATED_ROOT / "evaluation_setups"
    fresh = run_record(root, manifest, **kwargs, labels_digest="lb1:test")
    reused = run_record(root, manifest, **kwargs, labels_digest="lb1:test")
    assert calls["n"] == 1
    for outcome in (fresh, reused):
        detail = outcome.get("result") if isinstance(outcome.get("result"), dict) else {}
        assert outcome["status"] == "complete", detail.get("failure")
        assert not detail.get("failure")


def test_rule_cache_save_and_read_share_the_identity_digest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.cache_resolve  # noqa: F401
    from symptom_detection.rule_cache import RULE_MEM, get_rule_cache, save_rule_cache

    monkeypatch.setattr("symptom_detection.rule_cache.CACHE_DIR", tmp_path)
    RULE_MEM.clear()
    digest = "n19-digest"
    signal = "uploaded:n19/rec"
    entry = get_rule_cache(signal, "kb.graphml", 1.0, None, "OpenEcg", identity_digest=digest)
    entry.store.store(0, {"hr": 1}, 0, 10, [4])
    save_rule_cache(signal, "kb", entry)
    RULE_MEM.clear()
    hit = get_rule_cache(signal, "kb.graphml", 1.0, None, "OpenEcg", identity_digest=digest)
    assert hit.store.lookup(0) is not None
    assert hit.store.lookup(0)["rules"] == {"hr": 1}
    miss = get_rule_cache(signal, "kb.graphml", 1.0, None, "OpenEcg", identity_digest="other-digest")
    assert miss.store.lookup(0) is None


def test_unknown_exception_token_is_not_an_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.cache_resolve import scope_delineation_key
    from reasoning.run_scope import delineation_stamp_from_cache
    from symptom_detection.delineation_cache import (
        CACHE,
        NotRecorded,
        SignalDelineationCache,
        get_cache,
        recorded_identity,
        save_cache,
    )

    assert isinstance(
        recorded_identity(
            {
                "signal_id": "uploaded:n20/rec",
                "delineation_strategy": "OpenEcg",
                "delineator_identity_digest": "unknown:OSError",
            }
        ),
        NotRecorded,
    )
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path)
    CACHE.clear()
    stored = SignalDelineationCache(n_samples=8, inference_reason="stored", identity_digest="unknown:OSError")
    save_cache("uploaded:n20/rec", "OpenEcg", stored, content_hash="abc", identity_digest="unknown:OSError")
    loaded = get_cache(
        "uploaded:n20/rec",
        "OpenEcg",
        n_samples=8,
        content_hash="abc",
        identity_digest="unknown:OSError",
    )
    assert loaded.inference_reason == ""
    assert loaded.beats == []

    def boom(*_args, **_kwargs):
        raise OSError("disk")

    plain = SignalDelineationCache(n_samples=8, identity_digest="recorded-digest")
    monkeypatch.setattr("app.cache_resolve.delineation_key_for", boom)
    assert scope_delineation_key("uploaded:n20/rec", "OpenEcg", plain) == ""
    assert scope_delineation_key("uploaded:n20/rec", "OpenEcg", stored) == ""

    monkeypatch.setattr("delineation.cpu_class.cpu_class", boom)
    stamp = delineation_stamp_from_cache(
        stored,
        signal_id="uploaded:n20/rec",
        strategy="OpenEcg",
        delineation_key="unknown:OSError",
    )
    assert not str(stamp["cpu_class"]).startswith("unknown:")
    assert not str(stamp["delineator_identity_digest"]).startswith("unknown:")
    assert not str(stamp["delineation_key"]).startswith("unknown:")


def test_delineation_runtime_imports_exist() -> None:
    import ast
    import json

    from symptom_detection import delineation_runtime

    root = Path(__file__).resolve().parents[2]
    files: list[Path] = []
    for folder in ("src", "tests", "scripts", "notebooks"):
        base = root / folder
        if not base.is_dir():
            continue
        files.extend(base.rglob("*.py"))
        files.extend(base.rglob("*.ipynb"))
    missing: list[str] = []
    for path in files:
        if any(part in {".git", "node_modules", "__pycache__", "data"} for part in path.parts):
            continue
        sources: list[str] = []
        if path.suffix == ".py":
            sources.append(path.read_text(encoding="utf-8"))
        else:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            for cell in notebook.get("cells") or []:
                if cell.get("cell_type") != "code":
                    continue
                raw = cell.get("source") or ""
                sources.append("".join(raw) if isinstance(raw, list) else str(raw))
        for source in sources:
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if not node.module or not node.module.endswith("delineation_runtime"):
                    continue
                for alias in node.names:
                    if alias.name != "*" and not hasattr(delineation_runtime, alias.name):
                        missing.append(f"{path}:{alias.name}")
    assert missing == []


def test_strategies_ready_and_409_shapes_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from delineation.errors import DelineatorRefusal
    from app.main import app
    from tests.evaluation.test_sta375_foundation import _agents, _graph, _isolate, _write_record

    set_pin_override(None)
    client = TestClient(app)
    ready = client.get("/api/delineation/strategies")
    assert ready.status_code == 200
    row = next(item for item in ready.json()["statuses"] if item["strategy"] == "OpenEcg")
    assert row["status"] == "ready"
    set_pin_override(_bad_pin())
    try:
        refused = client.post(
            "/api/signals/delineate",
            json={"signal_id": "uploaded:none/none", "delineation_strategy": ""},
        )
        assert refused.status_code == 409
        datasets = tmp_path / "datasets"
        _isolate(monkeypatch, tmp_path, datasets)
        signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text="Age is 70 years.")
        graph = tmp_path / "graphs"
        graph.mkdir()
        _graph(graph)
        from evaluation.splits import save_split
        from app.evaluation_job import put_setup

        saved = save_split("synth", ["rec1"], [])
        with pytest.raises(DelineatorRefusal) as caught:
            put_setup(
                _agents(),
                kb="demo.graphml",
                graph_root=graph,
                delineator=None,
                reasoning=False,
                preclose_enabled=False,
                dataset_namespace="synth",
                cohort_record_ids=[signal_id],
                split_id=saved["version"],
                signal_root=tmp_path / "signals",
                uploaded_root=tmp_path / "uploaded",
            )
        assert set(caught.value.as_dict()) == set(refused.json())
        assert set(refused.json()) == {"strategy", "status", "reason"}
        listed = client.get("/api/delineation/strategies")
        bad = next(item for item in listed.json()["statuses"] if item["strategy"] == "OpenEcg")
        assert bad["status"] == "unverified"
    finally:
        set_pin_override(None)
    restored = client.get("/api/delineation/strategies")
    again = next(item for item in restored.json()["statuses"] if item["strategy"] == "OpenEcg")
    assert again["status"] == "ready"


def test_direct_openecg_construction_checks_the_pin() -> None:
    from delineation.delineation_models.OpenEcg import OpenEcgDelineator

    set_pin_override(_bad_pin())
    try:
        with pytest.raises(DelineatorUnverified):
            OpenEcgDelineator()
    finally:
        set_pin_override(None)


def test_seeded_prominence_artifact_is_rejected_on_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.evaluation.test_sta375_foundation import _agents, _graph, _isolate, _write_record
    from app.evaluation_job import put_setup
    from app.experiment_run import _save_shared_stage, run_record
    from evaluation.setup import artifact_digest, delineation_dependencies, stage_key
    from evaluation.splits import save_split
    import ecgpipeline.paths as paths

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets, fs=500, diagnoses=[{"id": "dx", "label": "N"}], text="Age is 70 years.")
    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    manifest = put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator=None,
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=[signal_id],
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )
    block = manifest["delineator"]
    pin = block.get("provenance") if isinstance(block.get("provenance"), dict) else {}
    checksum = str(pin.get("model_sha256") or block.get("model_checksum") or "")
    deps = delineation_dependencies(
        waveform_digest="wave-366",
        fs=500,
        lead_order=list(LEADS),
        units="mV",
        window_policy="native",
        strategy=str(block.get("strategy") or ""),
        package_version=str(block.get("package_version") or ""),
        adapter_revision=str(block.get("adapter_revision") or ""),
        model_checksum=checksum,
        identity_digest=str(delineator_identity(manifest).get("digest") or ""),
    )
    key = stage_key(deps)
    root = paths.GENERATED_ROOT / "evaluation_setups"
    prominence = {
        "status": "complete",
        "strategy": "OpenEcg",
        "used_strategy": "NeurokitProminence",
        "provenance": dict(pin),
        "delineator_identity": delineator_identity(manifest),
    }
    _save_shared_stage(root, key, prominence, artifact_digest(prominence))
    calls = {"n": 0}

    def produce(**kwargs):
        calls["n"] += 1
        return {"status": "complete", "used_strategy": "OpenEcg"}

    refused = run_record(
        root,
        manifest,
        dataset_namespace="synth",
        record_id=signal_id,
        actual_kb_hash=str(manifest["kb_hash"]),
        waveform_digest="wave-366",
        fs=500,
        lead_order=list(LEADS),
        produce_delineation=produce,
        requested_stages=["delineation"],
        labels_digest="lb1:test",
    )
    detail = refused.get("result") if isinstance(refused.get("result"), dict) else {}
    assert calls["n"] == 0
    assert "fallback" in str(detail.get("failure") or refused.get("status") or ""), (
        refused.get("status"),
        detail.get("failure"),
        refused.get("stage_keys"),
    )
    stored_identity = delineator_identity(manifest)
    stored_identity["cpu_class"] = "arm64+neon"
    live_stamp = {
        "status": "complete",
        "strategy": "OpenEcg",
        "used_strategy": "OpenEcg",
        "provenance": dict(pin),
        "delineator_identity": stored_identity,
    }
    _save_shared_stage(root, key, live_stamp, artifact_digest(live_stamp))
    shifted = run_record(
        root,
        manifest,
        dataset_namespace="synth",
        record_id=signal_id,
        actual_kb_hash=str(manifest["kb_hash"]),
        waveform_digest="wave-366",
        fs=500,
        lead_order=list(LEADS),
        produce_delineation=produce,
        requested_stages=["delineation"],
        labels_digest="lb1:test",
    )
    shifted_detail = shifted.get("result") if isinstance(shifted.get("result"), dict) else {}
    assert calls["n"] == 0
    assert "cpu_class" in str(shifted_detail.get("failure") or ""), (
        shifted.get("status"),
        shifted_detail.get("failure"),
    )
