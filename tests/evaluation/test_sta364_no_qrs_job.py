"""STA-364: no_qrs survives the es2 job, and the inner cache key includes the revision."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ecgpipeline.content_hash import BEAT_POLICY, NO_QRS_STATUS
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from tests.evaluation.test_sta375_foundation import (
    _agents,
    _graph,
    _isolate,
    _worker,
)


class _SwitchingDelineator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def _clean_signal(self, signal):
        return signal

    def delineate(self, signal):
        # Non-ground-truth jobs hide record_id. The fixture waveform starts at
        # the sum of the record name's code points, which is how the two records differ.
        channels = signal.get("channels") if isinstance(signal, dict) else {}
        first = float(next(iter(channels.values()))[0]) if channels else -1.0
        record_id = ""
        for name in ("noqrs", "beat"):
            if abs(first - float(sum(ord(ch) for ch in name))) < 1e-3:
                record_id = name
                break
        self.calls.append(record_id)
        cleaned = {
            "sampling_rate": signal["sampling_rate"],
            "channels": signal["channels"],
            "metadata": {
                "beat_policy": BEAT_POLICY,
                "produced_fiducials": ["R_peaks"],
                "lead_status": {lead: "delineated" for lead in signal["channels"]},
            },
        }
        if record_id == "noqrs":
            cleaned["metadata"]["delineation_status"] = NO_QRS_STATUS
            return cleaned, []
        beat = HeartbeatRecord(
            beat_id=0,
            boundary=BeatBoundary(0, 20),
            leads={"II": {"R_peaks": 10}},
            anchor=10,
        )
        return cleaned, [beat]


def _write_named(root: Path, record_id: str, *, flat: bool) -> str:
    record = root / "synth" / "records" / record_id
    record.mkdir(parents=True, exist_ok=True)
    samples = 500
    if flat:
        matrix = np.zeros((12, samples), dtype=np.float32)
    else:
        # Distinct bytes per record. The delineation cache is content-addressed,
        # so two ids with the same waveform share one entry.
        offset = float(sum(ord(ch) for ch in record_id))
        matrix = np.tile(np.linspace(offset, offset + 1, samples, dtype=np.float32), (12, 1))
    np.save(record / "signal.npy", matrix)
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    body = {
        "fs": 500,
        "n_samples": samples,
        "channels": leads,
        "dataset": "synth",
        "record_id": record_id,
        "diagnoses": [{"id": "dx", "label": "N"}],
    }
    (record / "label.json").write_text(__import__("json").dumps(body), encoding="utf-8")
    (record / "context.txt").write_text("Age is 70 years.\n", encoding="utf-8")
    return f"dataset:synth/{record_id}"


def _confirm(tmp_path: Path, datasets: Path, signal_ids: list[str], *, reasoning: bool):
    from app.evaluation_job import put_setup
    from evaluation.splits import save_split

    graph = tmp_path / "graphs"
    graph.mkdir(exist_ok=True)
    if not (graph / "demo.graphml").is_file():
        _graph(graph)
    names = [item.split("/")[-1] for item in signal_ids]
    saved = save_split("synth", names, [])
    return put_setup(
        _agents(),
        kb="demo.graphml",
        graph_root=graph,
        delineator="NeurokitDwt",
        reasoning=reasoning,
        preclose_enabled=False,
        dataset_namespace="synth",
        cohort_record_ids=signal_ids,
        split_id=saved["version"],
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
    )


def _job(manifest, cells, *, tmp_path: Path, datasets: Path):
    from app.evaluation_job import start_job

    return start_job(
        cells,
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


def _stages(manifest, signal_id: str):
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
    return result["result"]["stages"]


@pytest.fixture
def _jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import symptom_detection.signal_eval as signal_eval
    from app import mapping_service

    # _isolate assigns these globals directly. Record the previous values so
    # later tests in the same process still load uploaded signals.
    monkeypatch.setattr(signal_eval, "_SOURCE_FOR", signal_eval._SOURCE_FOR)
    monkeypatch.setattr(mapping_service, "_ARTIFACT_ROOT", mapping_service._ARTIFACT_ROOT)
    datasets = tmp_path / "datasets"
    _isolate(monkeypatch, tmp_path, datasets)
    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", lambda *_a, **_k: _worker())
    delineator = _SwitchingDelineator()
    monkeypatch.setattr(
        "symptom_detection.delineation_runtime.get_delineator",
        lambda name=None: (delineator, name or "NeurokitDwt"),
    )
    from app import evaluation_job
    from symptom_detection import delineation_cache

    delineation_cache.CACHE.clear()
    delineation_cache._SIGNAL_FOR_KEY.clear()
    evaluation_job._ACTIVE_JOB = None
    yield tmp_path, datasets, delineator
    delineation_cache.CACHE.clear()
    delineation_cache._SIGNAL_FOR_KEY.clear()
    evaluation_job._ACTIVE_JOB = None


def test_start_job_no_qrs_is_not_scored(_jobs) -> None:
    tmp_path, datasets, delineator = _jobs
    (datasets / "synth").mkdir(parents=True, exist_ok=True)
    (datasets / "synth" / "records.csv").write_text("record_id\nnoqrs\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    signal_id = _write_named(datasets, "noqrs", flat=False)
    manifest = _confirm(tmp_path, datasets, [signal_id], reasoning=True)
    outcome = _job(
        manifest,
        [
            {"signal_id": signal_id, "step": "delineation"},
            {"signal_id": signal_id, "step": "rules"},
            {"signal_id": signal_id, "step": "reasoning"},
            {"signal_id": signal_id, "step": "scores"},
        ],
        tmp_path=tmp_path,
        datasets=datasets,
    )
    row = outcome["tests"][0]
    assert row["status"] == "complete", row.get("failure")
    assert row["free"]["verdict"] == "not_evaluable"
    assert row["reasoning"]["verdict"] == "not_evaluable"
    stored = _stages(manifest, signal_id)
    assert stored["delineation"]["output"]["status"] == "not_evaluable"
    assert stored["delineation"]["output"]["delineation_status"] == NO_QRS_STATUS
    assert stored["delineation"]["output"]["beat_policy"] == BEAT_POLICY
    assert stored["delineation"]["output"]["beat_count"] == 0
    assert "rules" not in stored
    assert "reasoning" not in stored
    assert "scores" not in stored
    assert outcome["totals"]["free_not_evaluable"] == 1
    assert outcome["totals"]["free_fail"] == 0
    assert outcome["totals"]["reasoning_not_evaluable"] == 1
    assert delineator.calls == ["noqrs"]


def test_two_record_job_counts_one_scored_and_one_not_evaluable(_jobs, monkeypatch) -> None:
    tmp_path, datasets, delineator = _jobs
    (datasets / "synth").mkdir(parents=True, exist_ok=True)
    (datasets / "synth" / "records.csv").write_text("record_id\nbeat\nnoqrs\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    beat_id = _write_named(datasets, "beat", flat=False)
    noqrs_id = _write_named(datasets, "noqrs", flat=False)
    reasoned: list[str] = []

    def fake_reasoning(**kwargs):
        reasoned.append(str(kwargs.get("signal_id") or ""))
        return {
            "status": "complete",
            "report": "",
            "log": {"report": []},
            "usage": {"usd": 0.0, "calls": 0, "usd_known": True},
        }

    monkeypatch.setattr("app.evaluation_job.compute_reasoning", fake_reasoning)

    def run(reasoning: bool):
        delineator.calls.clear()
        reasoned.clear()
        manifest = _confirm(tmp_path, datasets, [beat_id, noqrs_id], reasoning=reasoning)
        steps = ["delineation", "rules", "scores"]
        if reasoning:
            steps.append("reasoning")
        cells = [{"signal_id": signal_id, "step": step} for signal_id in (beat_id, noqrs_id) for step in steps]
        return _job(manifest, cells, tmp_path=tmp_path, datasets=datasets), manifest

    free, free_manifest = run(False)
    by_id = {row["signal_id"]: row for row in free["tests"]}
    assert by_id[noqrs_id]["free"]["verdict"] == "not_evaluable"
    assert by_id[beat_id]["free"]["verdict"] in {"pass", "fail"}
    assert free["totals"]["free_not_evaluable"] == 1
    assert free["totals"]["free_pass"] + free["totals"]["free_fail"] == 1
    assert "rules" in _stages(free_manifest, beat_id)
    assert "rules" not in _stages(free_manifest, noqrs_id)
    assert reasoned == []

    reasoning, reason_manifest = run(True)
    by_id = {row["signal_id"]: row for row in reasoning["tests"]}
    assert by_id[noqrs_id]["free"]["verdict"] == "not_evaluable"
    assert by_id[noqrs_id]["reasoning"]["verdict"] == "not_evaluable"
    assert by_id[beat_id]["free"]["verdict"] in {"pass", "fail"}
    assert reasoning["totals"]["free_not_evaluable"] == 1
    assert reasoning["totals"]["free_pass"] + reasoning["totals"]["free_fail"] == 1
    assert reasoning["totals"]["reasoning_not_evaluable"] == 1
    assert reasoning["totals"]["free_fail"] == (
        1 if by_id[beat_id]["free"]["verdict"] == "fail" else 0
    )
    assert noqrs_id not in reasoned
    assert beat_id in reasoned


def test_adapter_revision_changes_the_inner_cache_key(_jobs) -> None:
    tmp_path, datasets, delineator = _jobs
    (datasets / "synth").mkdir(parents=True, exist_ok=True)
    (datasets / "synth" / "records.csv").write_text("record_id\nbeat\n", encoding="utf-8")
    (datasets / "synth" / "dataset.json").write_text('{"name": "synth"}\n', encoding="utf-8")
    signal_id = _write_named(datasets, "beat", flat=False)
    from evaluation.setup import ENGINE_REVISIONS

    def once(revision: str) -> None:
        ENGINE_REVISIONS["delineation_adapter"] = revision
        manifest = _confirm(tmp_path, datasets, [signal_id], reasoning=False)
        _job(
            manifest,
            [{"signal_id": signal_id, "step": "delineation"}, {"signal_id": signal_id, "step": "rules"}],
            tmp_path=tmp_path,
            datasets=datasets,
        )

    try:
        once("beat-ir-2")
        assert delineator.calls == ["beat"]
        once("beat-ir-2")
        assert delineator.calls == ["beat"]
        once("beat-ir-9")
        assert delineator.calls == ["beat", "beat"]
    finally:
        ENGINE_REVISIONS["delineation_adapter"] = "beat-ir-2"
