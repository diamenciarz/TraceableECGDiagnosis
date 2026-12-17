"""STA-387: an es2 job runs the setup's pinned mapping version.

The pin is ``agents.patient_values.version``. It is the mapping agent name and
the prompt version. A blank pin, a name missing from the patient-values
registry, or a registered name whose listed files are not all on disk is
unavailable. The job refuses that pin before any model call.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from ecgpipeline.atomic_io import replace_text, write_path_atomic
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call

QUOTE = "Age is 70 years."
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
# Snapshot of the V2 mapping stage key for this fixture (model frozen-map,
# version V2, the age node, the quote above, and graph demo.graphml).
# Both call sites must match it.
V2_MAPPING_KEY = "ck2:5319a589e6bae1a610c15d36a18ec9d338e07ec818adcd9ed3b8498da0a176a7"


def _agents(version: str = "V2") -> dict:
    return {
        "patient_values": {"version": version, "model": "frozen-map"},
        "reasoning": {"version": "V9", "model": "frozen-reason"},
        "judge": {"version": "v1", "model": "frozen-judge"},
    }


def _write_record(root: Path) -> str:
    record = root / "synth" / "records" / "rec1"
    record.mkdir(parents=True, exist_ok=True)
    replace_text(root / "synth" / "records.csv", "record_id\nrec1\n")
    replace_text(root / "synth" / "dataset.json", '{"name": "synth"}\n')
    write_path_atomic(
        record / "signal.npy",
        lambda tmp: np.save(tmp, np.zeros((12, 40), dtype=np.float32)),
        suffix=".npy",
    )
    replace_text(
        record / "label.json",
        json.dumps(
            {"fs": 500, "n_samples": 40, "channels": LEADS, "dataset": "synth", "record_id": "rec1"}
        ),
    )
    replace_text(record / "context.txt", QUOTE + "\n")
    return "dataset:synth/rec1"


def _graph(root: Path) -> None:
    import networkx as nx

    graph = nx.DiGraph()
    graph.add_node("age", type="Patient", datatype="number", Name="Age")
    features = root / "ecg_features"
    features.mkdir(parents=True, exist_ok=True)
    write_path_atomic(root / "demo.graphml", lambda tmp: nx.write_graphml(graph, tmp))
    replace_text(features / "age.py", "VALUE = 1\n")


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, datasets: Path) -> None:
    import ecgpipeline.paths as paths
    import mapping.paths as mapping_paths
    import symptom_detection.signal_eval as signal_eval
    from app.mapping_service import set_artifact_root
    from app.signal_sources import source_for
    from evaluation.datasets import DatasetSignalSource, DatasetStore
    from symptom_detection.delineation_cache import CACHE

    import app.reasoning_cache as reasoning_cache

    generated = tmp_path / "generated"
    monkeypatch.setattr(paths, "GENERATED_ROOT", generated)
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", generated / "reasoning_cache")
    monkeypatch.setattr("symptom_detection.delineation_cache.CACHE_DIR", tmp_path / "delin-cache")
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
        del sid, kwargs
        return DatasetSignalSource(store)

    monkeypatch.setattr(signal_eval, "_SOURCE_FOR", _source)
    monkeypatch.setattr("app.signal_sources.source_for", source_for)


def _confirm(tmp_path: Path, signal_id: str):
    from app.evaluation_job import put_setup
    from evaluation.splits import save_split

    graph = tmp_path / "graphs"
    graph.mkdir()
    _graph(graph)
    saved = save_split("synth", ["rec1"], [])
    return put_setup(
        _agents("V2"),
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


def _repin(manifest: dict, version: str) -> dict:
    """Publish a copy whose patient-values pin is ``version``.

    Confirm only accepts V2. Reload does not repeat that gate, so a fixture
    can pin V1 or a name whose package is missing.
    """
    from ecgpipeline.paths import GENERATED_ROOT
    from evaluation.attempt_store import publish_setup
    from evaluation.setup import SETUP_PREFIX, identity_digest

    body = copy.deepcopy(manifest)
    body["agents"]["patient_values"]["version"] = version
    digest = identity_digest(body)
    body["setup_digest"] = digest
    body["setup_id"] = f"{SETUP_PREFIX}{digest}"
    return publish_setup(
        GENERATED_ROOT / "evaluation_setups",
        body,
        actual_kb_hash=str(body["kb_hash"]),
    )


BLANK_PIN_MESSAGE = "the setup pins no mapping version"


def _unregistered_package_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Package tree on disk whose name is not in the patient-values registry."""
    import shutil

    import mapping.paths as mapping_paths
    from ecgpipeline.paths import REPO_ROOT

    name = "UNREG"
    agents_root = tmp_path / "mapping_agents"
    shutil.copytree(REPO_ROOT / "data" / "mapping_agents" / "V2", agents_root / name)
    monkeypatch.setattr(mapping_paths, "MAPPING_AGENTS_ROOT", agents_root)
    return name


def _registry_with_missing_package(tmp_path: Path) -> Path:
    """Registry that lists V9 and points it at a file that is not on disk.

    ``guard_setup`` only checks that the name is registered. The missing file
    is what makes the pin unavailable at the mapping call.
    """
    from ecgpipeline.paths import AGENT_VERSIONS_PATH

    payload = json.loads(AGENT_VERSIONS_PATH.read_text(encoding="utf-8"))
    missing = {"files": ["data/mapping_agents/V9/config.yaml"]}
    payload["patient_values"]["V9"] = missing
    payload["mapping"]["V9"] = missing
    path = tmp_path / "agent_versions.json"
    replace_text(path, json.dumps(payload, indent=2) + "\n")
    return path


def _worker() -> ScriptedChatModel:
    return ScriptedChatModel(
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


def _install_model(monkeypatch: pytest.MonkeyPatch) -> dict:
    seen: dict = {"models": [], "factory_models": [], "generations": 0}
    original = ScriptedChatModel._generate

    def tracking_generate(self, messages, stop=None, run_manager=None, **kwargs):
        seen["generations"] += 1
        return original(self, messages, stop=stop, run_manager=run_manager, **kwargs)

    def chat_openai(*_args, **kwargs):
        seen["factory_models"].append(str(kwargs.get("model") or ""))
        model = _worker()
        seen["models"].append(model)
        return model

    monkeypatch.setattr(ScriptedChatModel, "_generate", tracking_generate)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)
    return seen


def _message_text(message: object) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "\n".join(parts)
    return str(content or "")


def _captured_identity(models: list[ScriptedChatModel]) -> tuple[str, str]:
    """Agent name and prompt version of the package whose worker prompt was sent."""
    from mapping.paths import load_package_config, package_dir
    from mapping.spec import MAPPING_WORKER_SPEC

    blob = "\n".join(
        _message_text(message)
        for model in models
        for batch in model.captured_messages
        for message in batch
    )
    hits: list[str] = []
    for name in ("V1", "V2", "V3"):
        prompt = MAPPING_WORKER_SPEC.system_prompt_text(package_dir(name))
        if prompt and prompt in blob:
            hits.append(name)
    assert hits, blob[:1200]
    assert hits == [hits[0]], hits
    name = hits[0]
    agent_name = str(load_package_config(name).get("agent_name") or "")
    return agent_name, name


def _attempt_result(manifest: dict, signal_id: str, attempt_id: str) -> dict:
    from ecgpipeline.paths import GENERATED_ROOT
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir

    attempt_root = record_dir(
        GENERATED_ROOT / "evaluation_setups",
        manifest["setup_digest"],
        dataset_namespace="synth",
        record_id=signal_id,
    )
    return read_json(attempt_root / "attempts" / str(attempt_id) / "result.json")


def _start(manifest: dict, signal_id: str, tmp_path: Path) -> dict:
    from app.evaluation_job import start_job

    return start_job(
        [{"signal_id": signal_id, "step": "mapping"}],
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


def _prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, dict]:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets)
    return signal_id, _confirm(tmp_path, signal_id)


def _cleanup() -> None:
    from app.evaluation_agents import set_agent_versions_path
    from app.evaluation_job import reset_job_state
    from app.mapping_service import set_artifact_root

    set_agent_versions_path(None)
    set_artifact_root(None)
    reset_job_state()


def test_v1_pinned_job_runs_the_v1_mapping_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    signal_id, manifest = _prepare(tmp_path, monkeypatch)
    pinned = _repin(manifest, "V1")
    seen = _install_model(monkeypatch)
    try:
        published = _start(pinned, signal_id, tmp_path)
        row = published["tests"][0]
        assert row["status"] == "complete", row.get("failure")
        assert seen["factory_models"] == ["frozen-map"]
        assert seen["generations"] > 0
        stage = _attempt_result(pinned, signal_id, row["attempt_id"])["result"]["stages"]["mapping"]
        output = stage["output"]
        assert output["version"] == "V1"
        assert output["rules_projection"]["values"]["age"] == 70
        assert _captured_identity(seen["models"]) == ("V1", "V1")
        assert str(stage["key"]).startswith("ck2:")
        assert stage["key"] != V2_MAPPING_KEY
    finally:
        _cleanup()


def test_missing_mapping_version_job_refuses_before_any_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.evaluation_agents import set_agent_versions_path
    from fastapi import HTTPException

    signal_id, manifest = _prepare(tmp_path, monkeypatch)
    set_agent_versions_path(_registry_with_missing_package(tmp_path))
    pinned = _repin(manifest, "V9")
    seen = _install_model(monkeypatch)
    try:
        with pytest.raises(HTTPException) as exc:
            _start(pinned, signal_id, tmp_path)
        assert exc.value.detail == "mapping version V9 is unavailable"
        assert seen["factory_models"] == []
        assert seen["generations"] == 0
    finally:
        _cleanup()


def test_v1_pinned_compute_rules_runs_the_v1_mapping_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.evaluation_cost import job_budget
    from app.evaluation_job import compute_rules
    from app.mapping_service import artifact_for_signal

    signal_id, manifest = _prepare(tmp_path, monkeypatch)
    pinned = _repin(manifest, "V1")
    seen = _install_model(monkeypatch)
    try:
        with job_budget(1.0, run_path=tmp_path / "budget"):
            compute_rules(
                kb="demo.graphml",
                signal_id=signal_id,
                graph_root=tmp_path / "graphs",
                signal_root=tmp_path / "signals",
                uploaded_root=tmp_path / "uploaded",
                strategy="GroundTruthLudb",
                setup=pinned,
            )
        saved = artifact_for_signal(signal_id)
        assert saved is not None
        assert saved["version"] == "V1"
        assert saved["rules_projection"]["values"]["age"] == 70
        assert seen["factory_models"] == ["frozen-map"]
        assert _captured_identity(seen["models"]) == ("V1", "V1")
    finally:
        _cleanup()


def test_blank_mapping_pin_job_refuses_before_any_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signal_id, manifest = _prepare(tmp_path, monkeypatch)
    pinned = _repin(manifest, "")
    seen = _install_model(monkeypatch)
    try:
        published = _start(pinned, signal_id, tmp_path)
        row = published["tests"][0]
        assert row["status"] == "incomplete"
        assert row["failure"] == BLANK_PIN_MESSAGE
        assert seen["factory_models"] == []
        assert seen["generations"] == 0
        stored = _attempt_result(pinned, signal_id, row["attempt_id"])
        assert stored["result"]["failure"] == BLANK_PIN_MESSAGE
        assert stored["result"]["provider_calls"] == {}
    finally:
        _cleanup()


def test_blank_mapping_pin_compute_rules_refuses_before_any_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.evaluation_cost import job_budget
    from app.evaluation_job import compute_rules
    from app.mapping_service import MappingVersionUnavailable

    signal_id, manifest = _prepare(tmp_path, monkeypatch)
    pinned = _repin(manifest, "")
    seen = _install_model(monkeypatch)
    try:
        with job_budget(1.0, run_path=tmp_path / "budget"):
            with pytest.raises(MappingVersionUnavailable, match=BLANK_PIN_MESSAGE):
                compute_rules(
                    kb="demo.graphml",
                    signal_id=signal_id,
                    graph_root=tmp_path / "graphs",
                    signal_root=tmp_path / "signals",
                    uploaded_root=tmp_path / "uploaded",
                    strategy="GroundTruthLudb",
                    setup=pinned,
                )
        assert seen["factory_models"] == []
        assert seen["generations"] == 0
    finally:
        _cleanup()


def test_unregistered_mapping_pin_with_package_on_disk_job_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    name = _unregistered_package_on_disk(tmp_path, monkeypatch)
    signal_id, manifest = _prepare(tmp_path, monkeypatch)
    pinned = _repin(manifest, name)
    seen = _install_model(monkeypatch)
    try:
        with pytest.raises(HTTPException) as exc:
            _start(pinned, signal_id, tmp_path)
        assert exc.value.detail == f"mapping version {name} is unavailable"
        assert seen["factory_models"] == []
        assert seen["generations"] == 0
    finally:
        _cleanup()


def test_unregistered_mapping_pin_with_package_on_disk_compute_rules_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.evaluation_cost import job_budget
    from app.evaluation_job import compute_rules
    from app.mapping_service import MappingVersionUnavailable

    name = _unregistered_package_on_disk(tmp_path, monkeypatch)
    signal_id, manifest = _prepare(tmp_path, monkeypatch)
    pinned = _repin(manifest, name)
    seen = _install_model(monkeypatch)
    try:
        with job_budget(1.0, run_path=tmp_path / "budget"):
            with pytest.raises(MappingVersionUnavailable, match=f"mapping version {name} is unavailable"):
                compute_rules(
                    kb="demo.graphml",
                    signal_id=signal_id,
                    graph_root=tmp_path / "graphs",
                    signal_root=tmp_path / "signals",
                    uploaded_root=tmp_path / "uploaded",
                    strategy="GroundTruthLudb",
                    setup=pinned,
                )
        assert seen["factory_models"] == []
        assert seen["generations"] == 0
    finally:
        _cleanup()


def test_missing_mapping_version_compute_rules_refuses_before_any_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.evaluation_agents import set_agent_versions_path
    from app.evaluation_cost import job_budget
    from app.evaluation_job import compute_rules
    from app.mapping_service import MappingVersionUnavailable

    signal_id, manifest = _prepare(tmp_path, monkeypatch)
    set_agent_versions_path(_registry_with_missing_package(tmp_path))
    pinned = _repin(manifest, "V9")
    seen = _install_model(monkeypatch)
    try:
        with job_budget(1.0, run_path=tmp_path / "budget"):
            with pytest.raises(MappingVersionUnavailable, match="mapping version V9 is unavailable"):
                compute_rules(
                    kb="demo.graphml",
                    signal_id=signal_id,
                    graph_root=tmp_path / "graphs",
                    signal_root=tmp_path / "signals",
                    uploaded_root=tmp_path / "uploaded",
                    strategy="GroundTruthLudb",
                    setup=pinned,
                )
        assert seen["factory_models"] == []
        assert seen["generations"] == 0
    finally:
        _cleanup()


def test_v2_mapping_cache_key_stays_the_golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.evaluation_cost import job_budget
    from app.evaluation_job import compute_rules
    from app.mapping_service import artifact_for_signal

    signal_id, manifest = _prepare(tmp_path, monkeypatch)
    assert manifest["agents"]["patient_values"]["version"] == "V2"
    seen = _install_model(monkeypatch)
    try:
        published = _start(manifest, signal_id, tmp_path)
        row = published["tests"][0]
        assert row["status"] == "complete", row.get("failure")
        stage = _attempt_result(manifest, signal_id, row["attempt_id"])["result"]["stages"]["mapping"]
        assert stage["output"]["version"] == "V2"
        assert stage["key"] == V2_MAPPING_KEY
        assert _captured_identity(seen["models"]) == ("V2", "V2")

        from app.mapping_service import set_artifact_root

        # A fresh artifact root so this call computes its own key. A hit on the
        # job's artifact would make the assertion true without running this site.
        set_artifact_root(tmp_path / "artifacts-rules")
        with job_budget(1.0, run_path=tmp_path / "budget-rules"):
            compute_rules(
                kb="demo.graphml",
                signal_id=signal_id,
                graph_root=tmp_path / "graphs",
                signal_root=tmp_path / "signals",
                uploaded_root=tmp_path / "uploaded",
                strategy="GroundTruthLudb",
                setup=manifest,
            )
        saved = artifact_for_signal(signal_id)
        assert saved is not None
        assert saved["version"] == "V2"
        assert saved["request_key"] == V2_MAPPING_KEY
    finally:
        _cleanup()
