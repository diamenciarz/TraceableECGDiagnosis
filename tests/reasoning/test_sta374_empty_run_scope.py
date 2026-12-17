"""STA-374: an app-written empty run_scope must not hide the case's beats.

The paid V7 run snapshotted covered_ranges [] and n_samples 0 stamps because
the analysis job's cache-complete path never called on_chunk, so CaseSession
ranges stayed empty. Tools then clipped every point away. This file replays
that writer path and the empty-scope reader path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.analysis_job import clear_jobs
from app.case_session import start_case_session
from app import reasoning_service
from reasoning.long_signal import (
    BeatPoint,
    format_feature_series,
    format_inspect_beat_signal,
    format_rule_timeline,
)
from reasoning.run_scope import (
    clip_points_to_scope,
    load_run_scope,
    save_run_scope,
    scoped_ranges,
    snapshot_run_scope,
)
from reasoning.run_state import discard_reasoning_run_state, peek_reasoning_run_state
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.delineation_cache import (
    clear_cache,
    get_cache,
)
from symptom_detection.delineation_runtime import DEFAULT_DELINEATOR as DEFAULT_DELINEATION_STRATEGY
from symptom_detection.rule_cache import clear_rule_cache
from tests.reasoning.test_signal_check import (
    QRS_NODE,
    QRS_RULE,
    _rerun_window,
    _seed_window_run,
)
from tests.viewer.test_analysis_job import (
    STRATEGY,
    _isolate_caches,
    _spiky_matrix,
    _start_job,
    _stub_delineator,
    _write_graph,
    _write_recording,
)
from tests.viewer.test_u7_run_button import _evaluate, _patch_runs
from symptom_detection.analysis_window import slot_span_samples


@pytest.fixture(autouse=True)
def _clear_live_runs():
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()
    yield
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()


def _run_dir(session) -> Path:
    run_id = session.reasoning_run_id
    assert run_id
    return reasoning_service._run_dir_for_id(run_id)


def _empty_app_scope(*, sampling_rate: int) -> dict:
    """Scope body written the way CaseSession.request_run snapshots an empty session."""
    return snapshot_run_scope(
        covered_ranges=[],
        delineation_stamp={"source_mtime": 0.0, "n_samples": 0},
        rule_cache_stamp={
            "graph_mtime": 0.0,
            "scripts_hash": "",
            "patient_values_key": "",
            "n_samples": 0,
            "source_mtime": 0.0,
        },
        sampling_rate=sampling_rate,
    )


def test_empty_app_written_scope_falls_back_to_full_signal(tmp_path: Path) -> None:
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path, window)
    try:
        save_run_scope(state.run_dir, _empty_app_scope(sampling_rate=window.fs))
        loaded = load_run_scope(state.run_dir)
        assert loaded["covered_ranges"] == []
        assert loaded["delineation_stamp"]["n_samples"] == 0
        assert scoped_ranges(state) is None
        series = json.loads(format_feature_series(state, QRS_NODE, lead="V1", graph=window.graph))
        assert series["n"] > 0
        assert series["bins"]
        timeline = json.loads(format_rule_timeline(state, QRS_RULE, graph=window.graph))
        assert timeline.get("kind") != "empty"
        assert timeline.get("n", 1) != 0
        beat = format_inspect_beat_signal(state, "V1", 0, graph=window.graph)
        assert "outside this run's sample range" not in beat
        payload = json.loads(beat)
        assert payload.get("lead") == "V1"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_empty_scope_ranges_keep_points() -> None:
    point = BeatPoint(beat=0, value=1.0, r_peak=5)
    assert clip_points_to_scope([point], None)[0].r_peak == 5
    assert clip_points_to_scope([point], [])[0].r_peak == 5


def test_get_cache_loose_stamp_does_not_wipe_populated_entry(tmp_path: Path, monkeypatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    signal_id = "uploaded:sta374/keep"
    entry = get_cache(signal_id, DEFAULT_DELINEATION_STRATEGY, 2.0, 200)
    entry.covered_ranges = [(0, 200)]
    entry.n_samples = 200
    entry.source_mtime = 2.0
    entry.beats = [
        HeartbeatRecord(
            beat_id=0,
            boundary=BeatBoundary(0, 200),
            leads={"II": {"R_peaks": 100}},
        )
    ]
    looked_up = get_cache(signal_id, DEFAULT_DELINEATION_STRATEGY, 0.0, 0)
    assert looked_up is entry
    assert looked_up.beats
    assert looked_up.n_samples == 200
    assert looked_up.covered_ranges == [(0, 200)]


def test_cache_hit_analysis_job_notifies_session_chunks(tmp_path: Path, monkeypatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    (tmp_path / "signals").mkdir()
    fs = 100
    n_samples = 2000
    signal_id, _npy = _write_recording(
        tmp_path / "uploaded",
        dataset="sta374",
        name="cache-hit",
        matrix=_spiky_matrix(n_samples, fs),
        fs=fs,
    )
    graph_rel = _write_graph(tmp_path / "graphs")
    first_calls: list[int] = []
    _stub_delineator(monkeypatch, first_calls)
    first = _start_job(
        tmp_path,
        signal_id,
        graph_rel,
        window_start_sample=0,
        window_end_sample=slot_span_samples(fs),
        chunk_samples=slot_span_samples(fs),
    )
    assert first.done
    assert first.covered_ranges, first.error
    assert first_calls
    clear_cache()
    clear_rule_cache()
    clear_jobs()
    chunks: list[tuple[int, int]] = []
    reload_calls: list[int] = []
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
    assert chunks[0] == again.covered_ranges[0]


def test_cache_hit_case_session_writes_real_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    _patch_runs(monkeypatch, tmp_path)
    (tmp_path / "signals").mkdir()
    fs = 100
    n_samples = 2000
    signal_id, npy = _write_recording(
        tmp_path / "uploaded",
        dataset="sta374",
        name="session-hit",
        matrix=_spiky_matrix(n_samples, fs),
        fs=fs,
    )
    graph_rel = _write_graph(tmp_path / "graphs")
    _stub_delineator(monkeypatch)
    first = _start_job(
        tmp_path,
        signal_id,
        graph_rel,
        window_start_sample=0,
        window_end_sample=slot_span_samples(fs),
        chunk_samples=slot_span_samples(fs),
    )
    assert first.done
    assert first.covered_ranges, first.error
    populated = get_cache(signal_id, STRATEGY, float(npy.stat().st_mtime), n_samples)
    assert populated.beats
    clear_cache()
    clear_rule_cache()
    clear_jobs()

    session = start_case_session(
        patient_id="p-sta374",
        signal_id=signal_id,
        graph_path=graph_rel,
        graph_root=tmp_path / "graphs",
        signal_root=tmp_path / "signals",
        uploaded_root=tmp_path / "uploaded",
        delineation_strategy=STRATEGY,
        evaluate_fn=_evaluate,
        assign_fn=lambda _session: {"assignments": []},
        patient_records={},
        synchronous=True,
        flush_interval=0.0,
    )
    assert session.covered_ranges
    assert session.run_ready()
    kept = get_cache(signal_id, STRATEGY, 0.0, 0)
    assert kept.beats
    assert kept.n_samples == n_samples

    session.request_run()
    run_dir = _run_dir(session)
    scope = load_run_scope(run_dir)
    assert scope["covered_ranges"]
    assert scope["delineation_stamp"]["n_samples"] == n_samples
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()
    loaded = peek_reasoning_run_state(run_dir)
    if loaded is None:
        from reasoning.run_state import ReasoningRunState

        loaded = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    assert scoped_ranges(loaded)
    discard_reasoning_run_state(run_dir)


def test_request_run_falls_back_to_cache_ranges_when_session_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_caches(tmp_path, monkeypatch)
    _patch_runs(monkeypatch, tmp_path)
    signal_id = "uploaded:sta374/empty-session"
    entry = get_cache(signal_id, DEFAULT_DELINEATION_STRATEGY, 2.0, 200)
    entry.covered_ranges = [(0, 200)]
    entry.n_samples = 200
    entry.source_mtime = 2.0
    entry.beats = [
        HeartbeatRecord(
            beat_id=0,
            boundary=BeatBoundary(0, 200),
            leads={"II": {"R_peaks": 100}},
        )
    ]

    def delineate_fn(_session):
        return
        yield

    session = start_case_session(
        patient_id="p-empty",
        signal_id=signal_id,
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        delineation_strategy=DEFAULT_DELINEATION_STRATEGY,
        load_signal_fn=lambda _session: {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]},
        delineate_fn=delineate_fn,
        evaluate_fn=_evaluate,
        assign_fn=lambda _session: {"assignments": []},
        patient_records={},
        synchronous=True,
    )
    assert session.covered_ranges == []
    assert session.run_ready()
    session.request_run()
    run_dir = _run_dir(session)
    scope = load_run_scope(run_dir)
    assert scope["covered_ranges"] == [{"start_sample": 0, "end_sample": 200}]
    assert scope["delineation_stamp"]["n_samples"] == 200
    assert get_cache(signal_id, DEFAULT_DELINEATION_STRATEGY, 0.0, 0).beats
    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()
    discard_reasoning_run_state(run_dir)
