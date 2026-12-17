"""STA-169: chunked whole-recording analysis and atomic RAM-cache flush."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import networkx as nx
import numpy as np

from app.analysis_job import (
    analysis_chunk_ranges,
    analysis_status,
    start_analysis_job,
)
from symptom_detection.analysis_window import slot_bounds, slot_span_samples, slots_overlapping
from symptom_detection.delineation_cache import (
    clear_cache,
    disk_path as delineation_disk_path,
    get_cache,
)
from symptom_detection.rule_cache import clear_rule_cache, get_rule_cache
from app.signal_service import evaluate_signal_against_graph
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
STRATEGY = "FakeStrategy"


def test_chunk_order_from_middle_covers_recording_exactly_once():
    n_samples = 1000
    chunk = 300
    span = 100
    ranges = analysis_chunk_ranges(n_samples, chunk, 450, 550, span)
    assert ranges[0] == (400, 700)
    assert ranges[1][0] == 700
    assert ranges[2][1] == 400
    covered: list[int] = []
    for start, end in ranges:
        covered.extend(range(start, end))
    assert sorted(covered) == list(range(n_samples))
    assert len(covered) == n_samples
    starts = [start for start, _end in ranges]
    assert starts == [400, 700, 100, 0]


def test_chunk_order_from_start_and_end_covers_once():
    n_samples = 1000
    chunk = 300
    span = 100
    from_start = analysis_chunk_ranges(n_samples, chunk, 0, 100, span)
    assert from_start[0] == (0, 300)
    assert [pair[0] for pair in from_start[1:]] == [300, 600, 900]
    from_end = analysis_chunk_ranges(n_samples, chunk, 900, 1000, span)
    assert from_end[0] == (900, 1000)
    assert from_end[1:] == [(600, 900), (300, 600), (0, 300)]
    for ranges in (from_start, from_end):
        covered: list[int] = []
        for start, end in ranges:
            covered.extend(range(start, end))
        assert sorted(covered) == list(range(n_samples))
        assert len(covered) == n_samples


def _spiky_matrix(n_samples: int, fs: int, amplitude: float = 1.0) -> np.ndarray:
    channel = np.zeros(n_samples, dtype=np.float64)
    period = max(1, int(fs))
    for sample in range(period // 2, n_samples, period):
        channel[sample] = amplitude
        if sample + 1 < n_samples:
            channel[sample + 1] = amplitude * 0.3
    return np.vstack([channel] * 12)


def _write_recording(
    uploaded_root: Path,
    *,
    dataset: str,
    name: str,
    matrix: np.ndarray,
    fs: int,
) -> tuple[str, Path]:
    folder = uploaded_root / dataset / name
    folder.mkdir(parents=True)
    npy = folder / "signal.npy"
    np.save(npy, matrix)
    (folder / "label.json").write_text(
        json.dumps({"fs": fs, "channels": LEADS, "record_id": name}),
        encoding="utf-8",
    )
    return f"uploaded:{dataset}/{name}", npy


def _write_graph(graph_root: Path, relative: str = "tiny.graphml") -> str:
    graph = nx.DiGraph()
    graph.add_node("DxNode", type="Diagnosis")
    path = graph_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, path)
    return relative


def _isolate_caches(tmp_path: Path, monkeypatch) -> None:
    from symptom_detection import delineation_cache as delin_mod
    from app import reasoning_cache as reason_mod
    from symptom_detection import rule_cache as rule_mod

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "generated" / "delineation")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "generated" / "rules")
    monkeypatch.setattr(reason_mod, "CACHE_DIR", tmp_path / "generated" / "reasoning")
    clear_cache()
    clear_rule_cache()


def _stub_delineator(monkeypatch, calls: list[int] | None = None):
    class _Delineator:
        def delineate(self, payload):
            if calls is not None:
                calls.append(1)
            meta = payload.get("metadata") or {}
            offset = int(meta.get("window_start_sample") or 0)
            channels = payload["channels"]
            n = len(next(iter(channels.values())))
            fs = int(payload["sampling_rate"])
            period = max(1, fs)
            r0 = period // 2
            beats: list[HeartbeatRecord] = []
            beat_id = 0
            sample = r0
            while sample < offset + n:
                if sample >= offset:
                    rel = sample - offset
                    half = period // 2
                    beats.append(
                        HeartbeatRecord(
                            beat_id=beat_id,
                            boundary=BeatBoundary(max(0, rel - half), min(n, rel + half)),
                            leads={"II": {"R_peaks": rel}},
                        )
                    )
                    beat_id += 1
                sample += period
            return payload, beats

    monkeypatch.setattr(
        "app.analysis_job.get_delineator",
        lambda _strategy=None: (_Delineator(), STRATEGY),
    )
    monkeypatch.setattr(
        "app.signal_service.get_delineator",
        lambda _strategy=None: (_Delineator(), STRATEGY),
    )
    monkeypatch.setattr("app.analysis_job.rule_patient", lambda *_args, **_kwargs: ("", {}))
    monkeypatch.setattr("app.signal_service.rule_patient", lambda *_args, **_kwargs: ("", {}))
    return _Delineator


def _start_job(tmp_path: Path, signal_id: str, graph_rel: str, **kwargs):
    return start_analysis_job(
        signal_id=signal_id,
        graph_relative_path=graph_rel,
        graph_root=tmp_path / "graphs",
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        delineation_strategy=STRATEGY,
        flush_interval=0.0,
        synchronous=True,
        **kwargs,
    )


def test_job_matches_window_by_window_for_every_slot(tmp_path: Path, monkeypatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    fs = 100
    n_samples = 5000
    signal_id, npy = _write_recording(
        tmp_path / "uploaded",
        dataset="sta169",
        name="eq",
        matrix=_spiky_matrix(n_samples, fs),
        fs=fs,
    )
    graph_rel = _write_graph(tmp_path / "graphs")
    _stub_delineator(monkeypatch)
    span = slot_span_samples(fs)
    middle = 2 * span
    job = _start_job(
        tmp_path,
        signal_id,
        graph_rel,
        window_start_sample=middle,
        window_end_sample=middle + span,
        chunk_samples=2 * span,
    )
    assert job.done
    assert job.error is None
    source_mtime = float(npy.stat().st_mtime)
    job_cache = get_cache(signal_id, STRATEGY, source_mtime=source_mtime, n_samples=n_samples)
    job_rules = get_rule_cache(signal_id, graph_rel, 0.0, job_cache, STRATEGY)
    job_snaps = {
        slot: dict(job_rules.store.lookup(slot) or {})
        for slot in slots_overlapping(0, n_samples, n_samples, fs)
    }

    clear_cache()
    clear_rule_cache()
    window_snaps: dict[int, dict] = {}
    for slot in slots_overlapping(0, n_samples, n_samples, fs):
        start, end = slot_bounds(slot, n_samples, fs)
        evaluate_signal_against_graph(
            graph_relative_path=graph_rel,
            signal_id=signal_id,
            graph_root=tmp_path / "graphs",
            signal_root=tmp_path / "signals",
            uploaded_root=tmp_path / "uploaded",
            delineation_strategy=STRATEGY,
            window_start_sample=start,
            window_end_sample=end,
            app_reasoning_cache=False,
        )
        cache = get_cache(signal_id, STRATEGY, source_mtime=source_mtime, n_samples=n_samples)
        entry = get_rule_cache(signal_id, graph_rel, 0.0, cache, STRATEGY)
        window_snaps[slot] = dict(entry.store.lookup(slot) or {})

    assert set(job_snaps) == set(window_snaps)
    for slot in job_snaps:
        assert job_snaps[slot].get("r_peaks") == window_snaps[slot].get("r_peaks")
        assert job_snaps[slot].get("start_sample") == window_snaps[slot].get("start_sample")
        assert job_snaps[slot].get("end_sample") == window_snaps[slot].get("end_sample")
        assert job_snaps[slot].get("rules") == window_snaps[slot].get("rules")


def test_flush_is_atomic_tmp_then_rename(tmp_path: Path, monkeypatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    fs = 100
    n_samples = 2000
    signal_id, npy = _write_recording(
        tmp_path / "uploaded",
        dataset="sta169",
        name="flush",
        matrix=_spiky_matrix(n_samples, fs),
        fs=fs,
    )
    graph_rel = _write_graph(tmp_path / "graphs")
    _stub_delineator(monkeypatch)
    job = _start_job(
        tmp_path,
        signal_id,
        graph_rel,
        window_start_sample=0,
        window_end_sample=n_samples,
        chunk_samples=slot_span_samples(fs),
    )
    path = delineation_disk_path(signal_id, STRATEGY)
    assert path.is_file()
    with path.open("rb") as handle:
        original = pickle.load(handle)

    from ecgpipeline import atomic_io

    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def tracking_replace(src, dst):
        replaced.append((Path(src).name, Path(dst).name))
        return real_replace(src, dst)

    monkeypatch.setattr(atomic_io.os, "replace", tracking_replace)
    job._flush()
    assert replaced
    assert all(src.endswith(".tmp") for src, _dst in replaced)
    assert any(dst == path.name and src.startswith(path.name) for src, dst in replaced)
    assert path.is_file()
    assert not list(path.parent.glob("*.tmp"))

    def deny_replace(src, dst):
        raise OSError("killed before rename")

    monkeypatch.setattr(atomic_io.os, "replace", deny_replace)
    monkeypatch.setattr(atomic_io, "_REPLACE_WAIT_S", 0.0)
    job._flush()  # cache write failure is non-fatal
    with path.open("rb") as handle:
        kept = pickle.load(handle)
    assert kept["n_samples"] == original["n_samples"]
    assert kept["covered_ranges"] == original["covered_ranges"]
    tmp_left = list(path.parent.glob("*.pkl.tmp"))
    for leftover in tmp_left:
        leftover.unlink()


def test_complete_cache_reloads_without_delineator(tmp_path: Path, monkeypatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    fs = 100
    n_samples = 2000
    signal_id, npy = _write_recording(
        tmp_path / "uploaded",
        dataset="sta169",
        name="reload",
        matrix=_spiky_matrix(n_samples, fs),
        fs=fs,
    )
    graph_rel = _write_graph(tmp_path / "graphs")
    first_calls: list[int] = []
    _stub_delineator(monkeypatch, first_calls)
    job = _start_job(
        tmp_path,
        signal_id,
        graph_rel,
        window_start_sample=0,
        window_end_sample=slot_span_samples(fs),
        chunk_samples=slot_span_samples(fs),
    )
    assert job.done
    assert first_calls
    assert delineation_disk_path(signal_id, STRATEGY).is_file()
    from symptom_detection import rule_cache as rule_mod

    assert list(rule_mod.CACHE_DIR.glob("*.pkl"))

    clear_cache()
    clear_rule_cache()
    reload_calls: list[int] = []
    chunks: list[tuple[int, int]] = []
    _stub_delineator(monkeypatch, reload_calls)
    again = _start_job(
        tmp_path,
        signal_id,
        graph_rel,
        window_start_sample=0,
        window_end_sample=slot_span_samples(fs),
        chunk_samples=slot_span_samples(fs),
        on_chunk=lambda start, end: chunks.append((start, end)),
    )
    assert again.done
    assert again.error is None
    assert reload_calls == []
    assert chunks
    assert again.covered_ranges
    status = analysis_status(
        signal_id,
        graph_rel,
        STRATEGY,
        tmp_path / "graphs",
        tmp_path / "signals",
        tmp_path / "uploaded",
    )
    assert status["done"] is True
    assert status["covered_ranges"]
