"""STA-404: mapping reuse, the cost gate, and public run identity.

A rule-script edit reuses the mapping artifact. A mapping-version change does
not. A positive limit spent on the first record refuses the second with
``cost_limit``. Comparisons keep ``kb_hash`` so the Results list can show
them, and a run id that matches more than one kind is refused.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ecgpipeline.atomic_io import replace_text, write_path_atomic
from ecgpipeline.store_writer import read_json, write_json
from reasoning.harness import ScriptedChatModel
from tests.evaluation.test_datasets import write_tiny_dataset
from tests.evaluation.test_sta387_mapping_version import (
    QUOTE,
    _agents,
    _attempt_result,
    _cleanup,
    _confirm,
    _install_model,
    _isolate,
    _message_text,
    _repin,
    _worker,
    _write_record,
)

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CALL_USD = 0.5
# Three scripted mapping sends on record 1. The limit equals that spend, so
# record 1 finishes and record 2 is refused before a model is built.
RECORD_LIMIT_USD = 1.5
KB_HASH = "kb1:" + ("ab" * 32)
OTHER_HASH = "kb1:" + ("cd" * 32)
SECOND_QUOTE = "Age is 81 years."


def _stage_files(root: Path) -> set[Path]:
    """Real stage store: ``<root>/stages/<digest[:2]>/<digest>.json``."""
    stages = root / "stages"
    if not stages.is_dir():
        return set()
    found: set[Path] = set()
    for path in stages.rglob("*.json"):
        digest = path.stem
        assert len(digest) == 64 and all(char in "0123456789abcdef" for char in digest)
        assert path.parent.name == digest[:2]
        found.add(path.resolve())
    return found


def _clear_worker_cache(tmp_path: Path) -> None:
    """Drop extraction and resolution caches so a later send is an artifact miss."""
    for name in ("extract", "resolve"):
        path = tmp_path / name
        if path.exists():
            shutil.rmtree(path)


def _install_delineation(monkeypatch: pytest.MonkeyPatch) -> None:
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

    def fill_delineation(**kwargs):
        cache = kwargs["cache"]
        beat = HeartbeatRecord(
            beat_id=1,
            boundary=BeatBoundary(start=0, end=20),
            leads={"II": {"R_peaks": 10}},
        )
        cache.add_beats([beat], 0, 40)

    monkeypatch.setattr("symptom_detection.signal_eval.fill_delineation", fill_delineation)
    monkeypatch.setattr(
        "symptom_detection.delineation_runtime.get_delineator",
        lambda name: (object(), name),
    )


def _with_diagnosis(datasets: Path, record_id: str) -> None:
    path = datasets / "synth" / "records" / record_id / "label.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["diagnoses"] = [{"id": "dx", "label": "N"}]
    replace_text(path, json.dumps(body))


def _put(tmp_path: Path, signal_ids: list[str], *, records: list[str]):
    from app.evaluation_job import put_setup
    from evaluation.splits import save_split

    saved = save_split("synth", records, [])
    return put_setup(
        _agents("V2"),
        kb="demo.graphml",
        graph_root=tmp_path / "graphs",
        delineator="GroundTruthLudb",
        reasoning=False,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=signal_ids,
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )


def _start(manifest: dict, cells: list[dict], tmp_path: Path, *, limit: float) -> dict:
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


def _mapping_stage(manifest: dict, signal_id: str, row: dict) -> dict:
    return _attempt_result(manifest, signal_id, row["attempt_id"])["result"]["stages"]["mapping"]


def _captured_blob(models: list[ScriptedChatModel]) -> str:
    return "\n".join(
        _message_text(message)
        for model in models
        for batch in model.captured_messages
        for message in batch
    )


def _es2_summary(folder: Path, *, kb_hash: str, signal_id: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_json(
        folder / "evaluation.json",
        {
            "schema_version": "es2",
            "kb": "demo/Graph.graphml",
            "kb_hash": kb_hash,
            "tests": [{"signal_id": signal_id}],
            "metadata": {},
        },
    )


def _repo_generated_paths() -> set[Path]:
    from ecgpipeline.paths import REPO_ROOT

    root = REPO_ROOT / "data" / "generated"
    if not root.is_dir():
        return set()
    return {path.resolve() for path in root.rglob("*") if path.is_file()}


def _listed_folders(client: TestClient, kb_hash: str) -> list[str]:
    listed = client.get("/api/evaluation/runs", params={"kb_hash": kb_hash})
    assert listed.status_code == 200, listed.text
    return [row["folder"] for row in listed.json()["evaluations"]]


def _registry_with_twin_packages(tmp_path: Path, *names: str) -> Path:
    from ecgpipeline.paths import AGENT_VERSIONS_PATH

    payload = json.loads(AGENT_VERSIONS_PATH.read_text(encoding="utf-8"))
    v2_files = list(payload["patient_values"]["V2"]["files"])
    for name in names:
        payload["patient_values"][name] = {"files": v2_files}
        payload["mapping"][name] = {"files": v2_files}
    path = tmp_path / "agent_versions_twin.json"
    replace_text(path, json.dumps(payload, indent=2) + "\n")
    return path


def _install_twin_mapping_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """Two registered packages whose ``config.yaml`` matches V2 byte-for-byte."""
    import mapping.paths as mapping_paths
    from app.evaluation_agents import set_agent_versions_path
    from ecgpipeline.paths import REPO_ROOT
    from mapping.paths import load_package_config
    from mapping.projection import config_digest

    first = "CFG_A"
    second = "CFG_B"
    agents_root = tmp_path / "mapping_agents"
    source = REPO_ROOT / "data" / "mapping_agents" / "V2"
    for name in ("V2", first, second):
        shutil.copytree(source, agents_root / name)
    config_bytes = (agents_root / first / "config.yaml").read_bytes()
    assert (agents_root / second / "config.yaml").read_bytes() == config_bytes
    monkeypatch.setattr(mapping_paths, "MAPPING_AGENTS_ROOT", agents_root)
    set_agent_versions_path(_registry_with_twin_packages(tmp_path, first, second))
    assert config_digest(load_package_config(first)) == config_digest(load_package_config(second))
    assert config_digest(load_package_config("V2")) == config_digest(load_package_config(second))
    return first, second


def test_isolate_keeps_rule_and_reasoning_caches_out_of_repo_generated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both caches resolve under tmp, and the real data root does not change."""
    import app.reasoning_cache as reasoning_cache
    import symptom_detection.rule_cache as rule_cache
    from tests.conftest import REAL_GENERATED, snapshot_real_caches

    before = snapshot_real_caches()
    paths_before = _repo_generated_paths()
    _isolate(monkeypatch, tmp_path, tmp_path / "datasets")
    for module in (rule_cache, reasoning_cache):
        cache_dir = Path(module.CACHE_DIR).resolve()
        assert not cache_dir.is_relative_to(REAL_GENERATED.resolve()), cache_dir
        assert cache_dir.is_relative_to(tmp_path.resolve()), cache_dir
        probe = cache_dir / "leak_probe" / "touch.txt"
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok\n", encoding="utf-8")
        assert probe.is_file()
    assert snapshot_real_caches() == before
    assert _repo_generated_paths() == paths_before


def test_identical_config_digest_mapping_version_change_misses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    first_name, second_name = _install_twin_mapping_packages(tmp_path, monkeypatch)
    signal_id = _write_record(datasets)
    _with_diagnosis(datasets, "rec1")
    manifest = _confirm(tmp_path, signal_id)
    seen = _install_model(monkeypatch)
    _install_delineation(monkeypatch)
    cells = [{"signal_id": signal_id, "step": "rules"}]
    try:
        pinned_a = _repin(manifest, first_name)
        first = _start(pinned_a, cells, tmp_path, limit=1.0)
        row = first["tests"][0]
        assert row["status"] == "complete", row.get("failure")
        stage = _mapping_stage(pinned_a, signal_id, row)
        assert stage["output"]["cache_hit"] is not True
        assert seen["generations"] > 0
        sends = seen["generations"]
        key = stage["key"]
        _clear_worker_cache(tmp_path)
        pinned_b = _repin(pinned_a, second_name)
        second = _start(pinned_b, cells, tmp_path, limit=1.0)
        again = second["tests"][0]
        assert again["status"] == "complete", again.get("failure")
        changed = _mapping_stage(pinned_b, signal_id, again)
        assert seen["generations"] > sends
        assert changed["key"] != key
        assert changed["output"]["cache_hit"] is not True
        assert changed["output"]["version"] == second_name
    finally:
        _cleanup()


def test_rule_script_change_reuses_mapping_and_version_change_misses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    signal_id = _write_record(datasets)
    _with_diagnosis(datasets, "rec1")
    manifest = _confirm(tmp_path, signal_id)
    seen = _install_model(monkeypatch)
    _install_delineation(monkeypatch)
    cells = [{"signal_id": signal_id, "step": "rules"}]
    try:
        first = _start(manifest, cells, tmp_path, limit=1.0)
        row = first["tests"][0]
        assert row["status"] == "complete", row.get("failure")
        stage = _mapping_stage(manifest, signal_id, row)
        assert stage["output"]["cache_hit"] is not True
        assert seen["generations"] > 0
        sends = seen["generations"]
        key = stage["key"]
        from ecgpipeline.paths import GENERATED_ROOT

        store = GENERATED_ROOT / "evaluation_setups"
        before = _stage_files(store)
        assert before, "the rules job writes the stage store"

        _clear_worker_cache(tmp_path)
        script = tmp_path / "graphs" / "ecg_features" / "age.py"
        replace_text(script, "VALUE = 2\n")
        revised = _put(tmp_path, [signal_id], records=["rec1"])
        assert revised["kb_hash"] != manifest["kb_hash"]
        second = _start(revised, cells, tmp_path, limit=1.0)
        again = second["tests"][0]
        assert again["status"] == "complete", again.get("failure")
        reused = _mapping_stage(revised, signal_id, again)
        assert seen["generations"] == sends
        assert reused["key"] == key
        assert reused["output"]["cache_hit"] is True
        after = _stage_files(store)
        assert after - before

        _clear_worker_cache(tmp_path)
        pinned = _repin(revised, "V1")
        third = _start(pinned, cells, tmp_path, limit=1.0)
        missed = third["tests"][0]
        assert missed["status"] == "complete", missed.get("failure")
        changed = _mapping_stage(pinned, signal_id, missed)
        assert seen["generations"] > sends
        assert changed["key"] != key
        assert changed["output"]["cache_hit"] is not True
        assert changed["output"]["version"] == "V1"
    finally:
        _cleanup()


def _priced_model(monkeypatch: pytest.MonkeyPatch) -> dict:
    seen: dict = {"models": [], "factory_models": [], "generations": 0}
    original = ScriptedChatModel._generate

    def tracking_generate(self, messages, stop=None, run_manager=None, **kwargs):
        seen["generations"] += 1
        return original(self, messages, stop=stop, run_manager=run_manager, **kwargs)

    class Priced(ScriptedChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
            usage = result.llm_output["token_usage"]
            usage["cost"] = CALL_USD
            message = result.generations[0].message
            message.usage_metadata = {
                "input_tokens": 8,
                "output_tokens": 2,
                "total_tokens": 10,
                "cost": CALL_USD,
            }
            return result

    def chat_openai(*_args, **kwargs):
        seen["factory_models"].append(str(kwargs.get("model") or ""))
        model = Priced(responses=_worker().responses)
        seen["models"].append(model)
        return model

    monkeypatch.setattr(ScriptedChatModel, "_generate", tracking_generate)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat_openai)
    return seen


def _write_pair(root: Path) -> tuple[str, str]:
    first = _write_record(root)
    second_dir = root / "synth" / "records" / "rec2"
    second_dir.mkdir(parents=True, exist_ok=True)
    replace_text(root / "synth" / "records.csv", "record_id\nrec1\nrec2\n")
    write_path_atomic(
        second_dir / "signal.npy",
        lambda tmp: np.save(tmp, np.zeros((12, 40), dtype=np.float32)),
        suffix=".npy",
    )
    replace_text(
        second_dir / "label.json",
        json.dumps(
            {"fs": 500, "n_samples": 40, "channels": LEADS, "dataset": "synth", "record_id": "rec2"}
        ),
    )
    replace_text(second_dir / "context.txt", SECOND_QUOTE + "\n")
    return first, "dataset:synth/rec2"


def test_positive_cost_limit_spent_on_record_one_refuses_record_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    first_id, second_id = _write_pair(datasets)
    from tests.evaluation.test_sta387_mapping_version import _graph

    graph = tmp_path / "graphs"
    graph.mkdir(parents=True, exist_ok=True)
    _graph(graph)
    manifest = _put(tmp_path, [first_id, second_id], records=["rec1", "rec2"])
    seen = _priced_model(monkeypatch)
    try:
        published = _start(
            manifest,
            [
                {"signal_id": first_id, "step": "mapping"},
                {"signal_id": second_id, "step": "mapping"},
            ],
            tmp_path,
            limit=RECORD_LIMIT_USD,
        )
        rows = published["tests"]
        assert [row["signal_id"] for row in rows] == [first_id, second_id]
        assert rows[0]["status"] == "complete", (rows[0].get("failure"), seen)
        assert rows[1]["status"] == "stopped_cost_cap", (rows[1].get("failure"), seen)
        assert rows[1]["cells"]["mapping"]["status"] == "stopped"
        stored = _mapping_stage(manifest, second_id, rows[1])
        assert stored["output"]["stopped_reason"] == "cost_limit"
        assert seen["factory_models"] == ["frozen-map"], seen
        assert SECOND_QUOTE not in _captured_blob(seen["models"])
        assert seen["generations"] > 0
    finally:
        _cleanup()


def test_runs_test_opens_an_absolute_es2_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.evaluation_service import test_dir_name as folder_for_signal
    from app.main import app

    datasets = tmp_path / "datasets"
    write_tiny_dataset(datasets)
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    eval_root = tmp_path / "evaluation"
    generated = tmp_path / "generated"
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", eval_root)
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    signal_id = "dataset:tiny/rec-a"
    run_dir = generated / "evaluation_setups" / "runs" / "job-1"
    test_dir = run_dir / "tests" / folder_for_signal(signal_id)
    test_dir.mkdir(parents=True)
    write_json(
        run_dir / "evaluation.json",
        {"schema_version": "es2", "tests": [{"signal_id": signal_id}]},
    )
    write_json(test_dir / "free.json", {"verdict": "pass"})
    write_json(test_dir / "expected.json", {"diagnoses": ["STEMI"]})

    opened = TestClient(app).get(
        "/api/evaluation/runs/test",
        params={"folder": str(run_dir.resolve()), "signal_id": signal_id},
    )
    assert opened.status_code == 200, opened.text
    payload = opened.json()
    assert payload["free"]["verdict"] == "pass"
    assert payload["expected"]["diagnoses"] == ["STEMI"]
    assert "sex: M" in payload["context_text"]
    assert payload["metadata"]["age"]["known"] is True


def test_runs_test_refuses_an_absolute_folder_outside_the_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.main import app

    eval_root = tmp_path / "evaluation"
    generated = tmp_path / "generated"
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", eval_root)
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    outside = tmp_path / "abs-run"
    outside.mkdir()
    write_json(outside / "evaluation.json", {"schema_version": "es2", "tests": []})
    opened = TestClient(app).get(
        "/api/evaluation/runs/test",
        params={"folder": str(outside.resolve()), "signal_id": "dataset:tiny/rec-a"},
    )
    assert opened.status_code == 400, opened.text
    assert opened.json()["detail"] == "Evaluation folder is outside the allowed folders."


def test_results_list_shows_a_new_comparison_by_kb_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.evaluation_job import publish_arm_comparison
    from app.main import app

    eval_root = tmp_path / "evaluation"
    generated = tmp_path / "generated"
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", eval_root)
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    _es2_summary(eval_root / "left", kb_hash=KB_HASH, signal_id="dataset:tiny/r1")
    _es2_summary(eval_root / "right", kb_hash=KB_HASH, signal_id="dataset:tiny/r1")
    client = TestClient(app)
    created = client.post(
        "/api/evaluation/compare-kb",
        json={"left": "left", "right": "right", "out_dir": "kb-cmp"},
    )
    assert created.status_code == 200, created.text
    written = read_json(eval_root / "comparisons" / "kb-cmp" / "evaluation.json")
    assert written["kb_hash"] == KB_HASH
    assert "comparisons/kb-cmp" in _listed_folders(client, KB_HASH)

    shared = {
        "kb_hash": KB_HASH,
        "kb_locator": "demo/Graph.graphml",
        "mode": "rules",
        "dataset_namespace": "synth",
        "cohort_record_ids": ["dataset:synth/rec1"],
        "delineator": {"strategy": "OpenECG"},
    }
    left_arm = {**shared, "setup_id": "es2-left", "setup_digest": "a" * 64}
    right_arm = {**shared, "setup_id": "es2-right", "setup_digest": "b" * 64}
    publish_arm_comparison(
        generated / "evaluation_setups",
        [left_arm, right_arm],
        run_dir=eval_root / "comparisons" / "arm-cmp",
    )
    arm_file = read_json(eval_root / "comparisons" / "arm-cmp" / "evaluation.json")
    assert arm_file["kb_hash"] == KB_HASH
    folders = _listed_folders(client, KB_HASH)
    assert "comparisons/kb-cmp" in folders
    assert "comparisons/arm-cmp" in folders
    assert _listed_folders(client, OTHER_HASH) == []


def test_kb_comparison_kb_hash_is_the_left_hash_when_sides_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.main import app

    eval_root = tmp_path / "evaluation"
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", eval_root)
    _es2_summary(eval_root / "left", kb_hash=KB_HASH, signal_id="dataset:tiny/l")
    _es2_summary(eval_root / "right", kb_hash=OTHER_HASH, signal_id="dataset:tiny/r")
    client = TestClient(app)
    created = client.post(
        "/api/evaluation/compare-kb",
        json={"left": "left", "right": "right", "out_dir": "kb-side"},
    )
    assert created.status_code == 200, created.text
    written = read_json(eval_root / "comparisons" / "kb-side" / "evaluation.json")
    assert written["kb_hash"] == KB_HASH
    assert "comparisons/kb-side" in _listed_folders(client, KB_HASH)
    assert _listed_folders(client, OTHER_HASH) == []


def test_show_opens_comparison_when_cwd_is_eval_data_and_folder_is_qualified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.main import app

    eval_root = tmp_path / "evaluation"
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", eval_root)
    _es2_summary(eval_root / "left", kb_hash=KB_HASH, signal_id="dataset:tiny/r1")
    _es2_summary(eval_root / "right", kb_hash=KB_HASH, signal_id="dataset:tiny/r1")
    client = TestClient(app)
    created = client.post(
        "/api/evaluation/compare-kb",
        json={"left": "left", "right": "right", "out_dir": "eval-cwd"},
    )
    assert created.status_code == 200, created.text
    monkeypatch.chdir(eval_root)
    shown = client.get("/api/evaluation/runs/show", params={"folder": "comparisons/eval-cwd"})
    assert shown.status_code == 200, shown.text
    body = shown.json()
    assert body.get("kind") == "comparison"
    assert body["folder"] == "comparisons/eval-cwd"


def test_show_opens_when_comparison_and_cwd_folder_are_the_same_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.main import app

    eval_root = tmp_path / "evaluation"
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", eval_root)
    _es2_summary(eval_root / "left", kb_hash=KB_HASH, signal_id="dataset:tiny/r1")
    _es2_summary(eval_root / "right", kb_hash=KB_HASH, signal_id="dataset:tiny/r1")
    client = TestClient(app)
    created = client.post(
        "/api/evaluation/compare-kb",
        json={"left": "left", "right": "right", "out_dir": "shared"},
    )
    assert created.status_code == 200, created.text
    shown = client.get("/api/evaluation/runs/show", params={"folder": "shared"})
    assert shown.status_code == 200, shown.text
    body = shown.json()
    assert body.get("kind") == "comparison"
    assert body["folder"] == "comparisons/shared"


def test_show_refuses_an_id_that_matches_a_comparison_and_a_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.main import app

    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    eval_root = tmp_path / "evaluation"
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", eval_root)
    signal_id = _write_record(datasets)
    manifest = _confirm(tmp_path, signal_id)
    digest = str(manifest["setup_digest"])
    assert len(digest) == 64
    client = TestClient(app)
    try:
        unique = client.get("/api/evaluation/runs/show", params={"folder": digest})
        assert unique.status_code == 200, unique.text
        assert "setup" in unique.json()

        _es2_summary(eval_root / "left", kb_hash=KB_HASH, signal_id=signal_id)
        _es2_summary(eval_root / "right", kb_hash=KB_HASH, signal_id=signal_id)
        created = client.post(
            "/api/evaluation/compare-kb",
            json={"left": "left", "right": "right", "out_dir": digest},
        )
        assert created.status_code == 200, created.text
        shadowed = client.get("/api/evaluation/runs/show", params={"folder": digest})
        assert shadowed.status_code == 400, shadowed.text
        detail = shadowed.json()["detail"]
        assert "ambiguous" in detail
        assert "comparison" in detail
        assert "setup" in detail
        assert digest in detail
    finally:
        _cleanup()


def test_show_refuses_an_id_that_matches_a_comparison_and_a_cwd_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.main import app

    eval_root = tmp_path / "evaluation"
    generated = tmp_path / "generated"
    monkeypatch.setattr("ecgpipeline.paths.EVAL_DATA", eval_root)
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    write_json(
        eval_root / "only" / "evaluation.json",
        {
            "schema_version": "es2",
            "tests": [{"signal_id": "dataset:tiny/only"}],
            "marker": "unique-folder",
        },
    )
    client = TestClient(app)
    unique = client.get("/api/evaluation/runs/show", params={"folder": "only"})
    assert unique.status_code == 200, unique.text
    assert unique.json()["marker"] == "unique-folder"

    _es2_summary(eval_root / "left", kb_hash=KB_HASH, signal_id="dataset:tiny/r1")
    _es2_summary(eval_root / "right", kb_hash=KB_HASH, signal_id="dataset:tiny/r1")
    created = client.post(
        "/api/evaluation/compare-kb",
        json={"left": "left", "right": "right", "out_dir": "shadow"},
    )
    assert created.status_code == 200, created.text
    write_json(
        eval_root / "shadow" / "evaluation.json",
        {
            "schema_version": "es2",
            "tests": [{"signal_id": "dataset:tiny/shadow"}],
            "marker": "eval-folder",
        },
    )
    shadowed = client.get("/api/evaluation/runs/show", params={"folder": "shadow"})
    assert shadowed.status_code == 400, shadowed.text
    detail = shadowed.json()["detail"]
    assert "ambiguous" in detail
    assert "comparison" in detail
    assert "folder" in detail
    assert "shadow" in detail

    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    write_json(
        cwd / "only-here" / "evaluation.json",
        {
            "schema_version": "es2",
            "tests": [{"signal_id": "dataset:tiny/cwd"}],
            "marker": "cwd-folder",
        },
    )
    missed = client.get("/api/evaluation/runs/show", params={"folder": "only-here"})
    assert missed.status_code == 404, missed.text
