"""STA-291: expert fiducials move the delineation keys. Real GT loaders, scripted LLM only."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from tests.evaluation.test_sta375_foundation import QUOTE, _agents, _isolate
from tests.evaluation.test_sta377_378 import _mapper, _run
from tests.evaluation.label_map_support import entry, install_map
from tests.evaluation.test_sta377_378_fix import _rules_graph

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SIGNAL_ID = "dataset:ludb/96"
N = 800


def _block(onset: int = 70) -> dict:
    lead = {
        "R_onsets": [onset],
        "R_peaks": [80],
        "R_offsets": [90],
        "T_onsets": [120],
        "T_peaks": [140],
        "T_offsets": [160],
    }
    return {name: dict(lead) for name in ("II", "V1")}


def _write_ludb(root: Path, block: object, *, name: str = "96", extra: dict | None = None) -> Path:
    record = root / "ludb" / "records" / name
    record.mkdir(parents=True, exist_ok=True)
    matrix = np.zeros((12, N), dtype=np.float32)
    matrix[:, 80] = 1.0
    np.save(record / "signal.npy", matrix)
    payload = {
        "fs": 500,
        "n_samples": N,
        "channels": LEADS,
        "dataset": "ludb",
        "record_id": name,
        "diagnoses": [{"id": "1", "label": "DxTrue"}],
    }
    if block is not None:
        payload["delineation"] = block
    payload.update(extra or {})
    (record / "label.json").write_text(json.dumps(payload), encoding="utf-8")
    (record / "context.txt").write_text(QUOTE, encoding="utf-8")
    return record / "label.json"


class _Env:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strategy: str) -> None:
        from app.evaluation_job import put_setup
        from ecgpipeline import paths as pathmod
        from evaluation.splits import save_split
        from symptom_detection.delineation_cache import CACHE

        CACHE.clear()
        self.tmp_path = tmp_path
        self.datasets = tmp_path / "datasets"
        _isolate(monkeypatch, tmp_path, self.datasets)
        (self.datasets / "ludb").mkdir(parents=True, exist_ok=True)
        (self.datasets / "ludb" / "records.csv").write_text("record_id\n96\nbare\n", encoding="utf-8")
        (self.datasets / "ludb" / "dataset.json").write_text('{"name": "ludb"}\n', encoding="utf-8")
        self.label = _write_ludb(self.datasets, _block())
        graph = tmp_path / "graphs"
        _rules_graph(graph / "demo.graphml")
        # These records are LUDB's, so the scorer needs a label map written for this synthetic KB.
        install_map(
            monkeypatch, tmp_path / "label-maps", graph / "demo.graphml",
            entries=[entry("ludb", "Ischemia", "anterior wall", "DxTrue", "broader")],
        )
        saved = save_split("ludb", ["96"], [])
        self.setup = put_setup(
            _agents(), kb="demo.graphml", graph_root=graph, delineator=strategy,
            reasoning=False, preclose_enabled=False, dataset_namespace="ludb",
            cohort_record_ids=[SIGNAL_ID], split_id=saved["version"],
            signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
        )
        self.root = pathmod.GENERATED_ROOT / "evaluation_setups"
        self.delineations = 0
        self.model_calls = 0
        self.stage_keys: list = []
        self.monkeypatch = monkeypatch

        from delineation.delineation_models.GroundTruthLudb import GroundTruthLudbDelineator
        from symptom_detection.delineation_runtime import reset_delineator_cache
        import app.experiment_run as experiment_run

        original = GroundTruthLudbDelineator.delineate
        env = self

        def counting(inst, signal):
            env.delineations += 1
            return original(inst, signal)

        monkeypatch.setattr(GroundTruthLudbDelineator, "delineate", counting)
        reset_delineator_cache()
        factored = experiment_run.delineation_stage_key

        def recording(**kwargs):
            found = factored(**kwargs)
            env.stage_keys.append((kwargs, found))
            return found

        monkeypatch.setattr(experiment_run, "delineation_stage_key", recording)

        def chat(*_args, **_kwargs):
            env.model_calls += 1
            return _mapper()

        monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat)

    def run(self) -> dict:
        outcome = _run(self.tmp_path, self.setup, [{"signal_id": SIGNAL_ID, "step": "rules"}])
        return outcome["tests"][0]

    def delineation_output(self) -> dict:
        from ecgpipeline.store_writer import read_json
        from evaluation.attempt_store import record_dir

        folder = record_dir(self.root, self.setup["setup_digest"], dataset_namespace="ludb", record_id=SIGNAL_ID)
        index = read_json(folder / "index.json")
        stored = read_json(folder / "attempts" / index["selected_attempt"] / "result.json")
        return stored["result"]["stages"]["delineation"]["output"]


def _onsets(output: dict, lead: str = "II") -> list[int]:
    found = []
    for beat in output.get("beats") or []:
        feats = (beat.get("leads") or {}).get(lead) or {}
        value = feats.get("R_onsets")
        if value is not None:
            found.extend(value if isinstance(value, list) else [value])
    return found


STRATEGIES = ["GroundTruthLudb", "ground_truth"]


def _set_label(env: _Env, block: object, **extra: object) -> None:
    _write_ludb(env.datasets, block, extra=dict(extra))


def _record_get_cache(env: _Env) -> list[dict]:
    """Every ``get_cache`` call the producer makes, as (kwargs, per-signal key)."""
    import symptom_detection.delineation_cache as dc

    seen: list[dict] = []
    original = dc.get_cache

    def recording(signal_id, strategy, **kwargs):
        key = dc.cache_key(
            signal_id,
            strategy,
            content_hash=kwargs.get("content_hash", ""),
            ground_truth_block=kwargs.get("ground_truth_block"),
            identity_digest=kwargs.get("identity_digest"),
            source_for=kwargs.get("source_for"),
        )[0]
        seen.append({"kwargs": kwargs, "key": key})
        return original(signal_id, strategy, **kwargs)

    env.monkeypatch.setattr(dc, "get_cache", recording)
    return seen


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_unchanged_fiducials_hit_everything(tmp_path, monkeypatch, strategy):
    from evaluation.ground_truth import expert_fiducials

    env = _Env(tmp_path, monkeypatch, strategy)
    assert env.setup["delineator"]["strategy"] == "GroundTruthLudb"
    first = env.run()
    assert first["status"] == "complete", first.get("failure")
    deps = env.stage_keys[0][1].dependencies
    assert deps["expert_fiducial_hash"] == expert_fiducials(env.label.parent)[1] != ""
    assert env.delineations == 1 and env.model_calls >= 1
    delineations, models = env.delineations, env.model_calls
    second = env.run()
    assert second["status"] == "complete"
    assert (env.delineations, env.model_calls) == (delineations, models)
    assert env.stage_keys[0][1].key == env.stage_keys[1][1].key


def test_moved_onset_moves_every_delineation_key(tmp_path, monkeypatch):
    env = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    gets = _record_get_cache(env)
    assert env.run()["status"] == "complete"
    assert _onsets(env.delineation_output()) == [70]
    _set_label(env, _block(71))
    assert env.run()["status"] == "complete"
    assert env.delineations == 2
    assert env.stage_keys[0][1].key != env.stage_keys[1][1].key
    assert gets[0]["key"] != gets[1]["key"]
    assert gets[0]["kwargs"]["content_hash"] != gets[1]["kwargs"]["content_hash"]
    assert _onsets(env.delineation_output()) == [71]


def _stage_file(env: _Env, key: str) -> Path:
    from app.experiment_run import _stage_file as stage_file

    return stage_file(env.root, key)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_planted_old_entries_are_not_served(tmp_path, monkeypatch, strategy):
    from app.experiment_run import _save_shared_stage
    from ecgpipeline.portable_paths import full_digest
    from ecgpipeline.store_writer import write_json
    from evaluation.setup import (
        artifact_digest,
        delineation_dependencies,
        master_delineation_dependencies,
        stage_key,
    )

    env = _Env(tmp_path, monkeypatch, strategy)
    gets = _record_get_cache(env)
    assert env.run()["status"] == "complete"
    clean = env.delineation_output()
    kwargs, found = env.stage_keys[0]
    models = env.model_calls
    # Remove the new stage result, keep the per-signal cache, plant both old forms.
    _stage_file(env, found.key).unlink()
    old_kwargs = {key: value for key, value in kwargs.items() if key != "expert_fiducial_hash"}
    old_kwargs["model_checksum"] = ""
    pre_v11 = delineation_dependencies(**old_kwargs)
    pre_v11.pop("expert_fiducial_hash", None)
    master = master_delineation_dependencies(
        **{key: value for key, value in old_kwargs.items() if key != "identity_digest"}
    )
    master.pop("expert_fiducial_hash", None)
    blind = {"status": "complete", "beats": [], "marker": "fiducial-blind", "strategy": "GroundTruthLudb",
             "used_strategy": "GroundTruthLudb", "usage": {"usd": 0.0, "calls": 0, "usd_known": True}}
    _save_shared_stage(env.root, stage_key(pre_v11), blind, artifact_digest(blind))
    write_json(_stage_file(env, stage_key(master)), {
        "key": stage_key(master), "output": blind, "digest": full_digest(blind), "status": "complete",
    })
    again = env.run()
    assert again["status"] == "complete", again.get("failure")
    served = env.delineation_output()
    assert served.get("marker") is None and _onsets(served) == [70]
    assert len(gets) == 2  # the producer ran once more
    assert artifact_digest({k: v for k, v in served.items() if k != "cache_hit"}) == artifact_digest(
        {k: v for k, v in clean.items() if k != "cache_hit"}
    )
    assert env.model_calls == models  # later stages hit


def test_block_missing_or_empty_has_one_stable_key(tmp_path, monkeypatch):
    from ecgpipeline.content_hash import ground_truth_delineation_hash

    env = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    _set_label(env, None)
    row = env.run()
    assert row["status"] == "complete", row.get("failure")
    first = env.stage_keys[0][1]
    assert first.dependencies["expert_fiducial_hash"] == ground_truth_delineation_hash({})
    for form in ({}, None, []):
        _set_label(env, None, delineation=form)
        assert env.run()["status"] == "complete"
        assert env.stage_keys[-1][1].key == first.key


def _delete_label_after_identity(env: _Env, monkeypatch, name: str = "96") -> None:
    """The label vanishes after the job read it for the signal identity, before es2 keys on it."""
    import symptom_detection.signal_eval as signal_eval

    real = signal_eval.agent_labels_digest_for

    def deleting(signal_id, *args, **kwargs):
        found = real(signal_id, *args, **kwargs)
        if signal_id.endswith("/" + name):
            (env.datasets / "ludb" / "records" / name / "label.json").unlink(missing_ok=True)
        return found

    monkeypatch.setattr(signal_eval, "agent_labels_digest_for", deleting)


def test_missing_label_in_a_job_is_incomplete_and_the_next_record_runs(tmp_path, monkeypatch):
    from app.evaluation_job import put_setup
    from evaluation.splits import save_split

    env = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    _write_ludb(env.datasets, _block(), name="97")
    saved = save_split("ludb", ["96", "97"], [])
    env.setup = put_setup(
        _agents(), kb="demo.graphml", graph_root=tmp_path / "graphs", delineator="GroundTruthLudb",
        reasoning=False, preclose_enabled=False, dataset_namespace="ludb",
        cohort_record_ids=[SIGNAL_ID, "dataset:ludb/97"], split_id=saved["version"],
        signal_root=tmp_path / "signals", uploaded_root=tmp_path / "uploaded",
    )
    _delete_label_after_identity(env, monkeypatch)
    outcome = _run(
        tmp_path,
        env.setup,
        [{"signal_id": SIGNAL_ID, "step": "rules"}, {"signal_id": "dataset:ludb/97", "step": "rules"}],
    )
    rows = {row["signal_id"]: row for row in outcome["tests"]}
    assert rows[SIGNAL_ID]["status"] == "incomplete"
    assert "expert fiducials could not be loaded" in str(rows[SIGNAL_ID]["failure"])
    assert rows[SIGNAL_ID]["cells"] == {}
    assert rows["dataset:ludb/97"]["status"] == "complete"


def test_run_record_raises_a_record_error_before_the_key(tmp_path, monkeypatch):
    from app.experiment_run import ExperimentRunError, run_record
    from evaluation.ground_truth import ExpertFiducialsError

    env = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    outcome = run_record(
        env.root,
        env.setup,
        dataset_namespace="ludb",
        record_id=SIGNAL_ID,
        actual_kb_hash=env.setup["kb_hash"],
        waveform_digest="w",
        fs=500,
        lead_order=LEADS,
        requested_stages=["delineation"],
        expert_fiducial_error=ExpertFiducialsError("missing"),
    )
    assert outcome["status"] == "incomplete"
    assert "expert fiducials could not be loaded" in str(outcome["result"]["failure"])
    assert outcome["result"]["stages"] == {}
    assert env.stage_keys == []
    assert ExperimentRunError  # raised inside the try, so it never escapes


def test_job_root_label_only_and_label_race_never_read_settings_root(tmp_path, monkeypatch):
    from ecgpipeline import paths as pathmod

    env = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    settings = tmp_path / "settings-data"
    monkeypatch.setattr(pathmod, "DATASETS_ROOT", settings)
    monkeypatch.setattr(pathmod, "UPLOADED_ROOT", settings / "uploaded")
    # A decoy under the settings root with other fiducials. It must never be read.
    _write_ludb(settings, _block(5))
    _set_label(env, _block(71))
    reads: list[str] = []
    original = Path.read_text

    def spy(self, *args, **kwargs):
        if str(self).startswith(str(settings)):
            reads.append(str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    assert env.run()["status"] == "complete"
    assert _onsets(env.delineation_output()) == [71]
    assert reads == []


def test_blocks_travel_per_call_on_a_shared_instance(tmp_path, monkeypatch):
    from delineation.delineation_models.GroundTruthLudb import GroundTruthLudbDelineator
    from delineation.delineation_utils import EXPERT_BLOCK_KEY
    from symptom_detection.delineation_runtime import get_delineator, reset_delineator_cache

    env = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    reset_delineator_cache()
    instance, _name = get_delineator("GroundTruthLudb")
    assert get_delineator("GroundTruthLudb")[0] is instance
    before = dict(vars(instance))
    barrier = threading.Barrier(2, timeout=10)
    original = GroundTruthLudbDelineator._features_from_label

    def meet(self, *args, **kwargs):
        barrier.wait()
        return original(self, *args, **kwargs)

    monkeypatch.setattr(GroundTruthLudbDelineator, "_features_from_label", meet)
    record = env.label.parent
    out: dict[str, list[int]] = {}

    def call(name: str, block: dict) -> None:
        matrix = np.zeros((12, N), dtype=np.float32)
        matrix[:, 80] = 1.0
        signal = {
            "sampling_rate": 500,
            "channels": {lead: matrix[i] for i, lead in enumerate(LEADS)},
            "metadata": {
                "dataset": "ludb", "record_id": "96", "source_path": str(record / "signal.npy"),
                "window_start_sample": 0, EXPERT_BLOCK_KEY: block,
            },
        }
        _clean, beats = instance.delineate(signal)
        out[name] = [int(b.leads["II"]["R_onsets"]) for b in beats if "R_onsets" in b.leads.get("II", {})]

    threads = [
        threading.Thread(target=call, args=("A", _block(70))),
        threading.Thread(target=call, args=("B", _block(75))),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert out == {"A": [70], "B": [75]}
    assert vars(instance) == before


def test_labels_changed_between_the_two_reads_fails_the_stage(tmp_path, monkeypatch):
    import app.evaluation_job as job

    env = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    real = job.expert_fiducials
    calls: list[int] = []

    def racing(path):
        found = real(path)
        calls.append(1)
        if len(calls) == 1:
            _set_label(env, _block(72))
        return found

    monkeypatch.setattr(job, "expert_fiducials", racing)
    row = env.run()
    assert row["status"] == "incomplete"
    from ecgpipeline.store_writer import read_json

    stored = read_json(Path(row["folder"]) / "result.json")
    assert "labels changed during the run" in json.dumps(stored["result"]["stages"]["delineation"]["output"])
    assert env.delineations == 0


def test_non_gt_arm_without_a_label_behaves_as_master(tmp_path, monkeypatch):
    from evaluation.setup import delineation_dependencies, stage_key

    env = _Env(tmp_path, monkeypatch, "NeurokitProminence")
    import app.evaluation_job as job

    def boom(*_a, **_k):
        raise AssertionError("expert_fiducials must not be called")

    monkeypatch.setattr(job, "expert_fiducials", boom)
    _delete_label_after_identity(env, monkeypatch)

    class _Beat:
        def delineate(self, signal):
            from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

            return signal, [HeartbeatRecord(beat_id=1, boundary=BeatBoundary(start=0, end=40), leads={"II": {"R_peaks": 80}})]

    monkeypatch.setattr("symptom_detection.delineation_runtime.get_delineator", lambda name: (_Beat(), name))
    row = env.run()
    assert row["status"] in {"complete", "incomplete"}
    assert "expert fiducials" not in str(row.get("failure") or "")
    kwargs, found = env.stage_keys[0]
    master_kwargs = {k: v for k, v in kwargs.items() if k != "expert_fiducial_hash"}
    assert "expert_fiducial_hash" not in found.dependencies
    assert found.key == stage_key(delineation_dependencies(**master_kwargs))


def test_other_label_edits_change_no_score(tmp_path, monkeypatch):
    from ecgpipeline.store_writer import read_json
    from evaluation.attempt_store import record_dir

    env = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    assert env.run()["status"] == "complete"

    def stages() -> dict:
        folder = record_dir(env.root, env.setup["setup_digest"], dataset_namespace="ludb", record_id=SIGNAL_ID)
        index = read_json(folder / "index.json")
        return read_json(folder / "attempts" / index["selected_attempt"] / "result.json")["result"]["stages"]

    before = stages()
    delineations = env.delineations
    for edit in (
        {"regions": [{"start": 1, "end": 5}]},
        {"events": [{"sample": 3, "label": "x"}]},
        {"territories": [{"name": "t"}]},
        {"ground_truth": {"note": "edited"}},
    ):
        _set_label(env, _block(), **edit)
        assert env.run()["status"] == "complete"
        after = stages()
        assert after["scores"]["key"] == before["scores"]["key"]
        assert after["delineation"]["key"] == before["delineation"]["key"]
        assert after["scores"]["output"].get("score") == before["scores"]["output"].get("score")
    assert env.delineations == delineations


def test_es2_passes_the_keyed_block_per_call_to_delineate_and_get_cache(tmp_path, monkeypatch):
    """Real es2 path: the Signal and get_cache both carry the keyed block, not the fallback one."""
    from ecgpipeline import paths as pathmod
    from delineation.delineation_models.GroundTruthLudb import GroundTruthLudbDelineator
    from delineation.delineation_utils import EXPERT_BLOCK_KEY
    from evaluation.ground_truth import expert_fiducials
    import symptom_detection.delineation_cache as dc

    env = _Env(tmp_path, monkeypatch, "GroundTruthLudb")
    settings = tmp_path / "settings-data"
    monkeypatch.setattr(pathmod, "DATASETS_ROOT", settings)
    monkeypatch.setattr(pathmod, "UPLOADED_ROOT", settings / "uploaded")
    # The fallback lookup (no per-call block) resolves this decoy: other fiducials, other bytes.
    decoy = _write_ludb(settings, _block(5))
    _set_label(env, _block(71))
    keyed, _digest = expert_fiducials(env.label.parent)
    fallback, _ = expert_fiducials(decoy.parent)
    assert keyed != fallback

    seen: list[dict] = []
    counted = GroundTruthLudbDelineator.delineate

    def spy(inst, signal):
        seen.append(dict(signal.get("metadata") or {}))
        return counted(inst, signal)

    monkeypatch.setattr(GroundTruthLudbDelineator, "delineate", spy)
    calls = _record_get_cache(env)
    assert env.run()["status"] == "complete"

    assert seen, "es2 never reached delineate"
    for meta in seen:
        assert meta.get(EXPERT_BLOCK_KEY) == keyed
    assert calls, "es2 never called get_cache"
    for call in calls:
        assert call["kwargs"].get("ground_truth_block") == keyed
        keyed_key = dc.cache_key(
            SIGNAL_ID, "GroundTruthLudb", content_hash=call["kwargs"].get("content_hash", ""),
            ground_truth_block=keyed, identity_digest=call["kwargs"].get("identity_digest"),
        )[0]
        fallback_key = dc.cache_key(
            SIGNAL_ID, "GroundTruthLudb", content_hash=call["kwargs"].get("content_hash", ""),
            ground_truth_block=fallback, identity_digest=call["kwargs"].get("identity_digest"),
        )[0]
        assert call["key"] == keyed_key != fallback_key
