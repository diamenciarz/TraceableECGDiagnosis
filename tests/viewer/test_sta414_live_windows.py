"""STA-414: one delineation per due window, folded evaluation, auto reasoning.

No paid model calls. OpenECG tests run the pinned local model and fail, rather
than skip, when that pin cannot be verified. Nothing is written under the real
data root.
"""

from __future__ import annotations

import inspect
import json
import threading
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.config import settings
from app.live_session import (
    LiveClock,
    LiveSession,
    ReasoningScheduler,
    clear_sessions,
    events_since,
    set_live_root,
    start_device_session,
    start_replay_session,
)
from symptom_detection.analysis_window import samples_for_seconds
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.delineation_cache import clear_cache
from tests.viewer.sta414_helpers import _firing_graph, _isolate_caches

REPO = Path(__file__).resolve().parents[2]
STAFF_089D = REPO / "data" / "uploaded" / "staff_iii" / "089d"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _isolate(monkeypatch, tmp_path: Path) -> None:
    _isolate_caches(tmp_path, monkeypatch)


def _use_tmp_uploaded(monkeypatch, uploaded: Path) -> None:
    uploaded.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    set_live_root(uploaded / "live")


def _beat(peak: int) -> HeartbeatRecord:
    return HeartbeatRecord(0, BeatBoundary(peak - 2, peak + 2), {"II": {"R_peaks": peak}})


def _device(tmp_path: Path, **kwargs) -> LiveSession:
    root = tmp_path / "live"
    root.mkdir(parents=True, exist_ok=True)
    return start_device_session(root=root, signal_root=tmp_path, uploaded_root=tmp_path, **kwargs)


def _tiny_graph(folder: Path) -> Path:
    graph = nx.DiGraph()
    graph.add_node("DxNode", type="Diagnosis")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "tiny.graphml"
    nx.write_graphml(graph, path)
    return path


def _finish_registered_reasoning_run(run_id: str) -> None:
    """This test replaces ``_spawn_run``, so the worker never settles the registry."""
    from app import reasoning_service

    with reasoning_service._LOCK:
        record = reasoning_service._RUNS.get(run_id)
        thread = record.get("thread") if isinstance(record, dict) else None
    if thread is not None and thread.is_alive():
        thread.join(timeout=5)
    with reasoning_service._LOCK:
        record = reasoning_service._RUNS.get(run_id)
        if isinstance(record, dict) and str(record.get("status") or "") == "running":
            record["status"] = "completed"
            record["thread"] = None
            record["llm"] = None


def _rule_fired(snapshots: list[dict]) -> bool:
    for snap in snapshots:
        rules = snap.get("rules") if isinstance(snap.get("rules"), dict) else {}
        for rule in rules.get("visualization") or []:
            if not isinstance(rule, dict) or rule.get("satisfied") is False:
                continue
            if "Dx" in [str(name) for name in (rule.get("resulting_diagnoses") or [])]:
                return True
    return False


def _zeros(n: int, leads: list[str] | None = None) -> np.ndarray:
    return np.zeros((len(leads or ["II"]), n), dtype=np.float32)


def _excerpt(n_samples: int) -> np.ndarray:
    raw = np.load(STAFF_089D / "signal.npy", mmap_mode="r")
    matrix = np.asarray(raw)
    if matrix.shape[0] != 12 and matrix.shape[1] == 12:
        matrix = matrix.T
    return np.asarray(matrix[:, :n_samples], dtype=np.float32)


def _write_excerpt(uploaded: Path, name: str, samples: int) -> np.ndarray:
    array = _excerpt(samples)
    folder = uploaded / "staff_iii" / name
    folder.mkdir(parents=True)
    np.save(folder / "signal.npy", array)
    label = json.loads((STAFF_089D / "label.json").read_text(encoding="utf-8"))
    label["n_samples"] = int(samples)
    label.pop("content_identity", None)
    (folder / "label.json").write_text(json.dumps(label), encoding="utf-8")
    return array


class _FlatDelineator:
    """Returns the signal unchanged and no beats. A flat input is valid coverage."""

    def __init__(self) -> None:
        self.ranges: list[tuple[int, int]] = []

    def delineate(self, signal: dict) -> tuple[dict, list]:
        channels = signal["channels"]
        width = len(next(iter(channels.values())))
        start = int(signal["metadata"]["window_start_sample"])
        self.ranges.append((start, start + width))
        return signal, []


def _install_delineator(monkeypatch, delineator: _FlatDelineator, name: str = "test") -> None:
    monkeypatch.setattr(
        "symptom_detection.delineation_runtime.get_delineator",
        lambda strategy=None: (delineator, name),
    )


def _due(n: int, fs: int, window_seconds: float) -> int:
    pad = samples_for_seconds(2.0, fs)
    width = samples_for_seconds(window_seconds, fs)
    if n <= pad or width <= 0:
        return 0
    return ((n - pad) // width) * width


class FakeClock(LiveClock):
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


# --- AC2 -----------------------------------------------------------------


def test_ac2_due_boundary_and_one_delineation_per_interior(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    delineator = _FlatDelineator()
    _install_delineator(monkeypatch, delineator)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _device(
            tmp_path,
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            strategy="test",
            reasoning_auto=False,
        )
        session.ingest(_zeros(25))
        assert session.wait_idle()
        assert _due(25, 10, 1.0) == 0
        assert delineator.ranges == []

        session.ingest(_zeros(55))
        assert session.wait_idle()
        assert session.n_samples == 80
        assert _due(80, 10, 1.0) == 60
        assert len(delineator.ranges) == 6
        assert delineator.ranges[0] != delineator.ranges[-1]
        assert all(end - start >= 10 for start, end in delineator.ranges)
    finally:
        clear_sessions()
        set_live_root(None)


# --- AC4 and AC5 ---------------------------------------------------------


def test_ac4_appends_during_a_held_pass_fold_into_the_next_one(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    started = threading.Event()
    release = threading.Event()
    calls: list[tuple[int, int]] = []

    class _Gate(_FlatDelineator):
        def delineate(self, signal: dict) -> tuple[dict, list]:
            start = int(signal["metadata"]["window_start_sample"])
            width = len(next(iter(signal["channels"].values())))
            calls.append((start, start + width))
            if len(calls) == 1:
                started.set()
                assert release.wait(5)
            slot = len(calls) - 1
            peak = slot * 10 + 5
            relative = peak - start
            return signal, [
                HeartbeatRecord(
                    0,
                    BeatBoundary(max(0, relative - 2), relative + 2),
                    {"II": {"R_peaks": relative}},
                )
            ]

    gate = _Gate()
    _install_delineator(monkeypatch, gate)
    graph = _firing_graph(tmp_path / "graphs")
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        import app.signal_service  # noqa: F401  bind the app layer before a real pass

        session = _device(
            tmp_path,
            sampling_rate=10,
            channels=LEADS,
            window_seconds=1.0,
            strategy="test",
            reasoning_auto=False,
            graph_path=str(graph),
            graph_root=tmp_path / "graphs",
        )
        session.ingest(np.zeros((12, 30), dtype=np.float32))
        assert started.wait(5)
        session.ingest(np.zeros((12, 30), dtype=np.float32))
        release.set()
        assert session.wait_idle()
        assert session.n_samples == 60
        interiors = [(index * 10, index * 10 + 10) for index in range(4)]
        assert session.analysed_end == 40
        assert len(calls) == len(interiors)
        results = [event for event in session.events_log if event.get("kind") == "result"]
        assert len(results) == 2
        folded = results[-1]
        assert folded["analysed_end"] == 40
        assert len(session.last_slot_snapshots) == 3
        assert _rule_fired(session.last_slot_snapshots)
        from reasoning.diagnosis_ranking import apply_math_ranking
        from reasoning.diagnosis_timeline import combine_slot_snapshots

        span = (10, 40)
        combined = combine_slot_snapshots(
            session.last_slot_snapshots,
            index_origin=span[0],
        )
        rules = combined["rules"] if isinstance(combined.get("rules"), dict) else {}
        peaks = [int(peak) for peak in combined.get("r_peaks") or []]
        expected = apply_math_ranking(
            rules.get("visualization") or [],
            peaks,
            ["Dx", "Other"],
        )
        assert session.last_ranking == expected
        active = next(item for item in expected if item["name"] == "Dx")
        assert active["active"] is True
        assert 15 in active["active_r_peaks"]
        assert 35 in active["active_r_peaks"]
        assert any(item["name"] == "Other" and item["active"] is False for item in expected)
        assert len([event for event in session.events_log if event.get("kind") == "result" and event.get("seq") == folded["seq"]]) == 1
    finally:
        release.set()
        clear_sessions()
        set_live_root(None)


def test_ac5_failed_window_is_retried_and_later_windows_commit(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    class _Once(_FlatDelineator):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def delineate(self, signal: dict) -> tuple[dict, list]:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("window 0")
            return super().delineate(signal)

    delineator = _Once()
    _install_delineator(monkeypatch, delineator)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _device(
            tmp_path,
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            strategy="test",
            reasoning_auto=False,
        )
        session.ingest(_zeros(50))
        assert session.wait_idle()
        state = session.public_state()
        failed = state["failed_windows"]
        assert failed == [{"start_sample": 0, "end_sample": 10}]
        assert any(item["end_sample"] > 10 for item in state["covered_ranges"])
        shown = [event for event in events_since(session.id, 0) if event.get("kind") == "result"]
        assert shown[-1]["failed_windows"][0]["start_sample"] == 0
        session.ingest(_zeros(10))
        assert session.wait_idle()
        assert session.public_state()["failed_windows"] == []
        assert delineator.calls >= 4
    finally:
        clear_sessions()
        set_live_root(None)


def test_ac5_stop_retries_only_a_failed_flush_then_is_a_noop(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _device(
            tmp_path,
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            strategy="test",
            beat_fn=lambda start, end: [_beat(start + 5)] if end - start > 5 else [],
            evaluate_fn=lambda *_args: {"ranking": [{"name": "Y"}]},
            reasoning_auto=False,
        )
        real = session._flush_npy
        thrown = {"n": 0}

        def once(frozen) -> None:
            thrown["n"] += 1
            if thrown["n"] == 2:
                raise RuntimeError("disk")
            real(frozen)

        session._flush_npy = once
        session.ingest(_zeros(40))
        assert session.wait_idle()
        session.stop()
        assert session.status == "flush_failed"
        assert session.analysed_end == 20
        session.stop()
        assert session.public_state()["status"] == "stopped"
        assert session.analysed_end == 40
        writes = session.npy_writes
        session.stop()
        assert session.npy_writes == writes
        assert session.public_state()["status"] == "stopped"
    finally:
        clear_sessions()
        set_live_root(None)


def test_ac5_stop_during_a_pass_and_a_partial_tail(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    started = threading.Event()
    release = threading.Event()

    def beat_fn(start: int, end: int) -> list[HeartbeatRecord]:
        if not started.is_set():
            started.set()
            assert release.wait(5)
        return [_beat(start + 2)] if end - start > 2 else []

    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _device(
            tmp_path,
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            strategy="test",
            beat_fn=beat_fn,
            evaluate_fn=lambda *_args: {"ranking": []},
            reasoning_auto=False,
        )
        session.ingest(_zeros(35))
        assert started.wait(5)

        def _stop() -> None:
            session.stop()

        stopper = threading.Thread(target=_stop)
        stopper.start()
        time.sleep(0.05)
        release.set()
        stopper.join(timeout=5)
        assert session.public_state()["status"] == "stopped"
        assert session.analysed_end == 35
        assert session.n_samples == 35
    finally:
        release.set()
        clear_sessions()
        set_live_root(None)


def test_ac5_restart_is_a_new_session(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        first = _device(
            tmp_path,
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": []},
            reasoning_auto=False,
        )
        first.ingest(_zeros(40))
        assert first.wait_idle()
        identity = first.content_identity
        first.stop()
        second = _device(
            tmp_path,
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": []},
            reasoning_auto=False,
        )
        assert second.content_identity != identity
        assert second.analysed_end == 0
        assert second.id != first.id
    finally:
        clear_sessions()
        set_live_root(None)


# --- AC6 -----------------------------------------------------------------


def test_ac6_live_identity_is_stable_and_sessions_differ(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    uploaded = tmp_path / "uploaded"
    _use_tmp_uploaded(monkeypatch, uploaded)
    clear_sessions()
    calls: list[tuple[int, int]] = []

    def beat_fn(start: int, end: int) -> list[HeartbeatRecord]:
        calls.append((start, end))
        return []

    try:
        from app.signal_sources import source_for

        first = start_device_session(
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            strategy="test",
            beat_fn=beat_fn,
            evaluate_fn=lambda *_args: {"ranking": []},
            reasoning_auto=False,
            root=uploaded / "live",
        )
        second = start_device_session(
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": []},
            reasoning_auto=False,
            root=uploaded / "live",
        )
        assert first.content_identity.startswith("live1:")
        assert second.content_identity.startswith("live1:")
        assert first.content_identity != second.content_identity
        first.ingest(_zeros(40))
        assert first.wait_idle()
        before = source_for(first.signal_id, uploaded_root=first.uploaded_root).content_hash(first.signal_id)
        assert before == first.content_identity
        done = len(calls)
        assert done == 2
        first.ingest(_zeros(20))
        assert first.wait_idle()
        after = source_for(first.signal_id, uploaded_root=first.uploaded_root).content_hash(first.signal_id)
        assert after == before
        assert calls[done:] == [(20, 30), (30, 40)]
        assert calls[:done] == [(0, 10), (10, 20)]
    finally:
        clear_sessions()
        set_live_root(None)


# --- AC7 -----------------------------------------------------------------


def test_ac7_ingest_does_not_touch_files_and_reconnect_rebuilds(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _device(
            tmp_path,
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            chunk_seconds=1.0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": [{"name": "kept"}]},
            reasoning_auto=False,
            plot_interval_seconds=100.0,
        )
        import app.live_session as live_mod
        from ecgpipeline.paths import UPLOADED_ROOT

        uploaded_root = Path(UPLOADED_ROOT).resolve()
        owned = session.directory.resolve()
        assert uploaded_root not in owned.parents and owned != uploaded_root

        file_calls = {"atomic": 0, "text": 0}
        real_atomic = live_mod.write_atomic
        real_text = live_mod.write_text_atomic

        def _note(path: object, kind: str) -> None:
            resolved = Path(str(path)).resolve()
            if resolved == uploaded_root or uploaded_root in resolved.parents:
                raise AssertionError(f"live test wrote into the data root: {resolved}")
            if resolved == owned or owned in resolved.parents:
                file_calls[kind] += 1

        def atomic(path, *args, **kwargs):
            _note(path, "atomic")
            return real_atomic(path, *args, **kwargs)

        def text(path, *args, **kwargs):
            _note(path, "text")
            return real_text(path, *args, **kwargs)

        monkeypatch.setattr(live_mod, "write_atomic", atomic)
        monkeypatch.setattr(live_mod, "write_text_atomic", text)
        for _ in range(4):
            session.ingest(_zeros(2))
        assert session.wait_idle()
        assert file_calls == {"atomic": 0, "text": 0}
        assert len([event for event in session.events_log if event.get("kind") == "delta"]) == 1
        session.ingest(_zeros(30))
        assert session.wait_idle()
        assert file_calls["atomic"] == 1
        flushed = session.n_flushed
        assert all(
            int(event.get("end_sample") or 0) > flushed
            for event in session.events_log
            if event.get("kind") == "delta"
        )
        # The reconnect snapshot is the committed npy plus deltas past
        # flushed_seq. The worker would flush this tail and prune that delta
        # (end_sample <= n_flushed) while the reads run. Hold the pass so the
        # snapshot does not depend on who is scheduled first.
        started = threading.Event()
        release = threading.Event()
        original_turn = session._turn

        def held_turn() -> None:
            started.set()
            assert release.wait(5)
            original_turn()

        session._turn = held_turn
        try:
            session.plot_interval_seconds = 0
            session.ingest(np.full((1, 4), 3.0, dtype=np.float32))
            assert started.wait(5)
            base = np.load(session.npy_path)
            memory = np.array(session._memory, copy=True)
            flushed_seq = int(session.flushed_seq)
            events = [dict(event) for event in session.events_log]
            rebuilt = np.zeros((1, memory.shape[1]), dtype=np.float32)
            rebuilt[:, : base.shape[1]] = base
            for event in events:
                if event.get("kind") != "delta" or int(event["seq"]) <= flushed_seq:
                    continue
                start = int(event["start_sample"])
                values = event["samples"]["II"]
                rebuilt[0, start:start + len(values)] = np.asarray(values, dtype=np.float32)
            assert np.array_equal(rebuilt, memory)
            again = rebuilt.copy()
            for event in events:
                if event.get("kind") != "delta" or int(event["seq"]) <= flushed_seq:
                    continue
                start = int(event["start_sample"])
                values = event["samples"]["II"]
                again[0, start:start + len(values)] = np.asarray(values, dtype=np.float32)
            assert np.array_equal(again, rebuilt)
            committed = [
                event
                for event in events
                if event.get("kind") == "delta" and int(event.get("seq") or 0) > flushed_seq
            ]
            assert committed
            assert committed[-1]["ranking"] == [{"name": "kept"}]
        finally:
            release.set()
    finally:
        clear_sessions()
        set_live_root(None)


# --- AC8 -----------------------------------------------------------------


def _runner_session(tmp_path: Path, runner, **kwargs) -> LiveSession:
    return _device(
        tmp_path,
        sampling_rate=10,
        channels=["II"],
        window_seconds=1.0,
        strategy="test",
        beat_fn=lambda start, end: [],
        evaluate_fn=lambda *_args: {"ranking": []},
        reasoning_runner=runner,
        **kwargs,
    )


def test_ac8_auto_start_folds_and_does_not_retry_a_failure(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    calls: list[dict] = []

    def runner(request: dict) -> dict:
        calls.append(request)
        return {"id": f"run-{len(calls)}", "status": "running", "tokens": 0}

    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _runner_session(tmp_path, runner, reasoning_auto=True)
        session.ingest(_zeros(20))
        assert session.wait_idle()
        assert calls == []
        session.ingest(_zeros(10))
        assert session.wait_idle()
        assert len(calls) == 1
        assert calls[0]["window"]["end_sample"] == 10
        session.ingest(_zeros(30))
        assert session.wait_idle()
        assert len(calls) == 1
        from app.reasoning_service import _notify_run_finished

        _notify_run_finished("run-1", "completed")
        assert session.wait_idle()
        assert len(calls) == 2
        assert calls[1]["previous_run_id"] == "run-1"
        assert calls[1]["new_range"]["start_sample"] == 10
        assert calls[1]["new_range"]["end_sample"] == session.analysed_end
        _notify_run_finished("run-2", "failed")
        assert session.wait_idle()
        assert len(calls) == 2
        assert session.last_run_end_sample == 10
    finally:
        clear_sessions()
        set_live_root(None)


def test_ac8_switch_cap_stop_and_manual_run(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    calls: list[dict] = []

    def runner(request: dict) -> dict:
        calls.append(request)
        return {"tokens": 1, "status": "completed"}

    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        quiet = _runner_session(tmp_path, runner, reasoning_auto=False)
        quiet.ingest(_zeros(60))
        assert quiet.wait_idle()
        assert calls == []
        quiet.set_reasoning_auto(True)
        assert quiet.wait_idle()
        assert len(calls) == 1
        assert calls[0]["window"]["end_sample"] == quiet.analysed_end
        with pytest.raises(HTTPException) as busy:
            quiet.request_reasoning()
        assert busy.value.status_code == 409

        held: list[dict] = []

        def async_runner(request: dict) -> dict:
            held.append(request)
            return {"id": "live-run", "status": "running", "tokens": 0}

        running = _runner_session(tmp_path, async_runner, reasoning_auto=True)
        running.ingest(_zeros(30))
        assert running.wait_idle()
        assert len(held) == 1
        with pytest.raises(HTTPException):
            running.request_reasoning()
        assert len(held) == 1
        from app.reasoning_service import _notify_run_finished

        _notify_run_finished("live-run", "stopped")
        assert running.wait_idle()
        assert running.reasoning_auto is False

        capped_calls: list[dict] = []

        def capped_runner(request: dict) -> dict:
            capped_calls.append(request)
            return {"id": "cap-run", "status": "running", "tokens": 0}

        monkeypatch.setattr("app.reasoning_service.run_token_total", lambda _run_id: 5)
        capped = _runner_session(tmp_path, capped_runner, reasoning_auto=True, token_cap=5)
        capped.ingest(_zeros(30))
        assert capped.wait_idle()
        assert len(capped_calls) == 1
        _notify_run_finished("cap-run", "completed")
        capped.ingest(_zeros(20))
        assert capped.wait_idle()
        assert len(capped_calls) == 1
        assert capped.public_state()["reasoning_paused"] == "token_cap"
        assert capped.reasoning_auto is True
        capped.set_reasoning_auto(False)
        assert capped.reasoning_auto is True
        assert capped.public_state()["reasoning_paused"] == "token_cap"

        off = _runner_session(tmp_path, runner, reasoning_auto=False, token_cap=0)
        assert off.public_state()["reasoning_paused"] == "token_cap"
        assert off.reasoning_auto is False
    finally:
        clear_sessions()
        set_live_root(None)


def test_foreign_session_key_finish_is_not_attributed_during_our_start(tmp_path: Path, monkeypatch) -> None:
    """While this session is starting a run, a keyed foreign finish is not ours."""
    from app import reasoning_service as reasoning

    _isolate(monkeypatch, tmp_path)
    gate = threading.Event()
    started = threading.Event()

    def runner(_request: dict) -> dict:
        started.set()
        assert gate.wait(5)
        return {"id": "ours", "status": "running", "tokens": 0}

    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _runner_session(tmp_path, runner, reasoning_auto=True)
        session.ingest(_zeros(30))
        assert started.wait(5)
        with session._lock:
            assert session._run_in_flight is True
            before_end = session.last_run_end_sample
        reasoning._RUNS["foreign"] = {
            "id": "foreign",
            "status": "running",
            "session_key": "other-session",
        }
        reasoning._notify_run_finished("foreign", "completed")
        with session._lock:
            assert session.last_run_end_sample == before_end
            assert session.last_reasoning_run_id != "foreign"
            assert session._inflight_run_id != "foreign"
        gate.set()
        assert session.wait_idle()
        assert session._inflight_run_id == "ours"
        reasoning._notify_run_finished("ours", "completed")
        assert session.wait_idle()
        assert session.last_run_end_sample == 10
    finally:
        reasoning._RUNS.pop("foreign", None)
        clear_sessions()
        set_live_root(None)


def test_keyless_finish_is_not_claimed_while_the_inflight_id_is_unset(tmp_path: Path, monkeypatch) -> None:
    """S2: a finish with no session_key is not ours while the inflight id is None.

    The no-key branch claims a run only when that id was already stored for
    this start. Accepting the finish while the id is still None moves the
    watermark to the in-flight end.
    """
    from app import reasoning_service as reasoning

    _isolate(monkeypatch, tmp_path)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _runner_session(tmp_path, lambda _request: {"tokens": 0}, reasoning_auto=False)
        with session._lock:
            session._run_in_flight = True
            session._inflight_run_id = None
            session._inflight_end = 10
            session.last_run_end_sample = 4
        reasoning._RUNS["keyless"] = {"id": "keyless", "status": "running"}
        reasoning._notify_run_finished("keyless", "completed")
        assert session.last_run_end_sample == 4
        assert session.last_reasoning_run_id != "keyless"
        assert session._inflight_run_id is None
        assert session._run_in_flight is True
    finally:
        reasoning._RUNS.pop("keyless", None)
        clear_sessions()
        set_live_root(None)


def test_own_session_key_is_attributed_while_the_inflight_id_is_unset(tmp_path: Path, monkeypatch) -> None:
    """S2: a keyed finish is ours when session_key is this session's id.

    The inflight id is still None during the synchronous start. Matching the
    key against signal_id (or any id other than the session id) leaves the
    watermark where it was.
    """
    from app import reasoning_service as reasoning

    _isolate(monkeypatch, tmp_path)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _runner_session(tmp_path, lambda _request: {"tokens": 0}, reasoning_auto=False)
        with session._lock:
            session._run_in_flight = True
            session._inflight_run_id = None
            session._inflight_end = 10
            session.last_run_end_sample = None
        reasoning._RUNS["own-run"] = {
            "id": "own-run",
            "status": "running",
            "session_key": session.id,
        }
        reasoning._notify_run_finished("own-run", "completed")
        assert session.last_run_end_sample == 10
        assert session.last_reasoning_run_id == "own-run"
        assert session._inflight_run_id == "own-run"
        assert session._run_in_flight is False
    finally:
        reasoning._RUNS.pop("own-run", None)
        clear_sessions()
        set_live_root(None)


def test_session_key_is_recorded_before_the_executor_finishes(tmp_path: Path, monkeypatch) -> None:
    """S3: the default runner's session id is on the run before the executor returns.

    Dropping the ``session_key`` write in ``_mark_running`` (or passing a key
    other than the session id) means a finish inside the executor is not ours:
    the inflight id is still None, so the empty-key path does not claim it.
    """
    from app import reasoning_service as reasoning
    from app.live_session import _default_reasoning_runner

    _isolate(monkeypatch, tmp_path)
    runs = tmp_path / "reasoning_runs"
    runs.mkdir()
    monkeypatch.setattr(reasoning, "REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr(reasoning, "_install_click_case", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(reasoning, "_stamp_run_kb_hash", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(reasoning, "_record_run_inputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("app.mapping_service.artifact_for_signal", lambda *_args, **_kwargs: None)
    graph = tmp_path / "g.graphml"
    graph.write_text("<graphml/>", encoding="utf-8")
    seen: dict[str, str] = {}

    def executor(run_dir, **_kwargs) -> None:
        run_id = reasoning._run_key_from_dir(run_dir)
        seen["id"] = run_id
        seen["key"] = reasoning.run_session_key(run_id)
        reasoning._notify_run_finished(run_id, "completed")

    monkeypatch.setattr(reasoning, "RUN_EXECUTOR", executor)
    with reasoning._LOCK:
        reasoning._RUNS.clear()
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _runner_session(tmp_path, lambda _request: {"tokens": 0}, reasoning_auto=False)
        session.graph_path = str(graph)
        session.analysed_end = 10
        with session._lock:
            session._run_in_flight = True
            session._inflight_run_id = None
            session._inflight_end = 10
            session.last_run_end_sample = None
        _default_reasoning_runner(
            {
                "signal_id": session.signal_id,
                "covered_ranges": [],
                "failed_ranges": [],
                "previous_run_id": "",
            }
        )
        assert seen["key"] == session.id
        assert session.last_run_end_sample == 10
        assert session.last_reasoning_run_id == seen["id"]
        assert session._run_in_flight is False
    finally:
        if seen.get("id"):
            reasoning._RUNS.pop(seen["id"], None)
        clear_sessions()
        set_live_root(None)


def test_ac8_foreign_lock_is_deferred_until_a_run_finishes(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    calls: list[dict] = []
    allow = {"ok": False}

    def runner(request: dict) -> dict:
        if not allow["ok"]:
            raise HTTPException(status_code=409, detail="A reasoning run is already in progress: other")
        calls.append(request)
        return {"id": "ours", "status": "completed", "tokens": 0}

    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _runner_session(tmp_path, runner, reasoning_auto=True)
        session.ingest(_zeros(30))
        assert session.wait_idle()
        assert calls == []
        assert session.reasoning_starts == 0
        allow["ok"] = True
        from app.reasoning_service import _notify_run_finished

        _notify_run_finished("other", "completed")
        assert session.wait_idle()
        assert len(calls) == 1
    finally:
        clear_sessions()
        set_live_root(None)


def test_ac8_stop_leaves_an_in_flight_run_then_one_final_run(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    calls: list[str] = []

    def runner(request: dict) -> dict:
        calls.append(request["window"]["end_sample"])
        return {"id": f"run-{len(calls)}", "status": "running", "tokens": 0}

    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        from app.reasoning_service import _notify_run_finished

        session = _runner_session(tmp_path, runner, reasoning_auto=True)
        session.ingest(_zeros(35))
        assert session.wait_idle()
        assert calls == [10]
        session.stop()
        assert calls == [10]
        _notify_run_finished("run-1", "completed")
        assert session.wait_idle()
        assert calls == [10, 35]
        _notify_run_finished("run-2", "completed")
        assert session.wait_idle()
        assert calls == [10, 35]

        off_calls: list[int] = []

        def off_runner(request: dict) -> dict:
            off_calls.append(1)
            return {"tokens": 1}

        parked = _runner_session(tmp_path, off_runner, reasoning_auto=False)
        parked.ingest(_zeros(40))
        assert parked.wait_idle()
        parked.set_reasoning_auto(False)
        parked.stop()
        assert off_calls == []
    finally:
        clear_sessions()
        set_live_root(None)


def test_ac8_pre_agent_exception_fails_the_run_and_releases_the_lock(tmp_path: Path, monkeypatch, caplog) -> None:
    import logging

    caplog.set_level(logging.ERROR)
    from reasoning.harness import ScriptedChatModel
    from app import reasoning_service as reasoning

    monkeypatch.setattr(reasoning, "LLM_FACTORY", lambda: ScriptedChatModel(responses=[]))
    seen: list[tuple[str, str]] = []

    def _listen(run_id: str, status_text: str) -> None:
        seen.append((run_id, status_text))

    finished = threading.Event()

    def _wrap(run_id: str, status_text: str) -> None:
        _listen(run_id, status_text)
        finished.set()

    reasoning.add_run_finished_listener(_wrap)

    def _raise(*_args, **_kwargs):
        raise RuntimeError("before the agent")

    monkeypatch.setattr("symptom_detection.cache_input_versions.job_for_run", _raise)
    started: list[threading.Thread] = []

    def _spawn(*args, **kwargs) -> None:
        thread = threading.Thread(target=reasoning._execute_run, args=args, kwargs=kwargs, daemon=True)
        started.append(thread)
        thread.start()

    monkeypatch.setattr(reasoning, "RUN_EXECUTOR", _spawn)
    run_dir = tmp_path / "r-pre"
    run_dir.mkdir()
    reasoning._RUNS["r-pre"] = {"id": "r-pre", "status": "running"}
    try:
        reasoning.RUN_EXECUTOR(
            run_dir,
            agent_name="scripted",
            recording_id="uploaded:live/none",
            graph_label="tiny",
            slot_range="0:1",
            operator_goal="",
        )
        assert finished.wait(5)
        assert started and started[0].is_alive() is False or started[0].join(5) is None
        assert reasoning._RUNS["r-pre"]["status"] == "failed"
        assert "before the agent" in str(reasoning._RUNS["r-pre"].get("error") or "")
        assert "before the agent" in caplog.text
        assert reasoning._live() is None
        assert seen == [("r-pre", "failed")]
    finally:
        reasoning._RUNS.pop("r-pre", None)
        reasoning.remove_run_finished_listener(_wrap)


def test_ac8_failing_sync_runs_start_at_most_once_per_commit(tmp_path: Path, monkeypatch) -> None:
    _isolate(monkeypatch, tmp_path)
    calls: list[int] = []

    def runner(request: dict) -> dict:
        calls.append(int(request["window"]["end_sample"]))
        return {"id": f"f-{len(calls)}", "status": "failed", "tokens": 0}

    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _runner_session(tmp_path, runner, reasoning_auto=True)
        for _ in range(3):
            session.ingest(_zeros(30))
            assert session.wait_idle()
        assert len(calls) == 3
        assert session.last_run_end_sample is None
        time.sleep(0.05)
        assert len(calls) == 3
    finally:
        clear_sessions()
        set_live_root(None)


def test_failed_windows_reach_the_run_as_explicit_slots(tmp_path: Path, monkeypatch) -> None:
    """D8f: a recorded failure is not an unexplained gap. D8g: the click scope keeps it."""
    from graph_building.continuation import load_continuation
    from reasoning.run_scope import live_run_ready
    from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state

    assert live_run_ready(
        covered_ranges=[(0, 10)],
        sampling_rate=10,
        last_run_end_sample=None,
        reasoning_running=False,
        analysed_end=20,
        failed_ranges=[(10, 20)],
        window_seconds=1.0,
    ) is True
    assert live_run_ready(
        covered_ranges=[(0, 10)],
        sampling_rate=10,
        last_run_end_sample=None,
        reasoning_running=False,
        analysed_end=20,
        failed_ranges=[],
        window_seconds=1.0,
    ) is False

    from app.reasoning_service import _run_dir_for_id, start_click_time_reasoning_run

    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service._install_click_case", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("app.reasoning_service._spawn_run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("app.reasoning_service._record_run_inputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("app.reasoning_service._stamp_run_kb_hash", lambda *_args, **_kwargs: None)
    result = start_click_time_reasoning_run(
        graph_path="tiny.graphml",
        signal_id="uploaded:live/sess",
        case=None,
        scope={
            "covered_ranges": [{"start_sample": 0, "end_sample": 10}],
            "failed_ranges": [{"start_sample": 10, "end_sample": 20}],
        },
        agent="V8",
        session_key="sess",
    )
    try:
        run_dir = _run_dir_for_id(result["id"])
        extra = (load_continuation(run_dir) or {}).get("extra") or {}
        assert extra.get("slot_range") == "0-20"
        state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
        try:
            case = state.read().payload(CASE_STORE)
        finally:
            discard_reasoning_run_state(run_dir)
        failed = [
            row
            for row in ((case.get("reads") or {}).get("slots") or [])
            if isinstance(row, dict) and row.get("status") == "failed"
        ]
        assert failed == [{"start_sample": 10, "end_sample": 20, "status": "failed"}]
    finally:
        _finish_registered_reasoning_run(str(result["id"]))


def test_ac8_final_run_includes_a_partial_tail_only(tmp_path: Path, monkeypatch) -> None:
    """D8h: after the last full window, stop still starts one run for a short tail."""
    _isolate(monkeypatch, tmp_path)
    calls: list[dict] = []

    def runner(request: dict) -> dict:
        calls.append(request)
        return {"id": f"run-{len(calls)}", "status": "completed", "tokens": 0}

    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _device(
            tmp_path,
            sampling_rate=10,
            channels=["II"],
            window_seconds=3.0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": []},
            reasoning_runner=runner,
            reasoning_auto=True,
        )
        session.ingest(_zeros(50))
        assert session.wait_idle()
        assert [int(call["window"]["end_sample"]) for call in calls] == [30]
        session.stop()
        assert session.wait_idle()
        assert [int(call["window"]["end_sample"]) for call in calls] == [30, 50]
        new_range = calls[-1]["new_range"]
        assert int(new_range["start_sample"]) == 30
        assert int(new_range["end_sample"]) == 50
        assert int(new_range["end_sample"]) - int(new_range["start_sample"]) < samples_for_seconds(3.0, 10)
    finally:
        clear_sessions()
        set_live_root(None)


# --- AC9, AC10, AC11 -----------------------------------------------------


def test_ac9_overlap_margin_and_the_removed_scheduler_are_gone() -> None:
    import app.live_session as live_session
    from symptom_detection.delineation_cache import SignalDelineationCache, get_cache
    from symptom_detection import delineation_cache as cache_mod
    from symptom_detection.signal_eval import append_only_cache_kwargs

    source = Path(live_session.__file__).read_text(encoding="utf-8")
    assert not hasattr(live_session, "OVERLAP_MARGIN_SECONDS")
    assert "delineate_signal_window" not in source
    assert "overlap_margin" not in inspect.signature(get_cache).parameters
    assert "overlap_margin" not in inspect.signature(cache_mod._load_disk_cache).parameters
    assert "overlap_margin" not in inspect.signature(SignalDelineationCache.accept_growth).parameters
    flags = append_only_cache_kwargs(None, 500)
    assert "overlap_margin" not in flags
    assert flags == {"append_only": False}
    assert not hasattr(LiveSession, "_delineate")
    assert not hasattr(LiveSession, "_completed_slot_windows")
    assert "overlap_margin" not in inspect.signature(LiveSession.__init__).parameters
    scheduler = ReasoningScheduler(None, None)
    assert not hasattr(scheduler, "runs")
    assert not hasattr(scheduler, "interval_seconds")
    for name in ("queue", "pending", "observe", "auto_enabled"):
        assert not hasattr(scheduler, name)
        assert not hasattr(ReasoningScheduler, name)


def test_ac10_shutdown_uses_events_and_joins(tmp_path: Path, monkeypatch) -> None:
    import app.live_session as live_session

    source = Path(live_session.__file__).read_text(encoding="utf-8")
    assert "os.fork" not in source
    assert "signal.signal" not in source
    _isolate(monkeypatch, tmp_path)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _device(
            tmp_path,
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": []},
            reasoning_auto=False,
        )
        worker = session._worker
        assert worker.daemon is True
        session.close()
        assert worker.is_alive() is False
        started_at = time.monotonic()
        clear_sessions()
        assert time.monotonic() - started_at < 5
    finally:
        clear_sessions()
        set_live_root(None)


def test_ac11_docs_describe_the_fold_and_the_reasoning_switch() -> None:
    spec = (REPO / "docs" / "specs" / "live_ecg.md").read_text(encoding="utf-8")
    api = (REPO / "docs" / "viewer" / "API.md").read_text(encoding="utf-8")
    assert "content_identity" in spec
    assert "reasoning_auto" in spec
    assert "token_cap" in spec
    assert "409" in spec
    assert "grows without bound" in spec
    assert "session length" in spec
    assert "every other reasoning start" in spec
    assert "/api/live/{session_id}/reasoning-auto" in api
    assert "reasoning_paused" in api or "token_cap" in api
    assert "flushed" in api
    assert "in-flight pass" in api
    assert "does not wait for or cancel an in-flight reasoning run" in api


# --- AC1, AC3, AC12 ------------------------------------------------------


def _require_openecg() -> None:
    from delineation.openecg_pin import require_verified

    require_verified("OpenEcg")


def _spy_openecg(monkeypatch) -> list[tuple[int, int]]:
    from delineation.delineation_models.OpenEcg import OpenEcgDelineator

    ranges: list[tuple[int, int]] = []
    original = OpenEcgDelineator.delineate

    def wrapped(self, signal):
        channels = signal["channels"]
        width = len(next(iter(channels.values())))
        start = int(signal["metadata"]["window_start_sample"])
        ranges.append((start, start + width))
        return original(self, signal)

    monkeypatch.setattr(OpenEcgDelineator, "delineate", wrapped)
    return ranges


def test_ac1_device_http_and_replay_delineate_each_due_window_once(tmp_path: Path, monkeypatch) -> None:
    _require_openecg()
    import app.signal_service  # noqa: F401

    _isolate(monkeypatch, tmp_path)
    uploaded = tmp_path / "uploaded"
    _use_tmp_uploaded(monkeypatch, uploaded)
    graph = _tiny_graph(tmp_path / "graphs")
    ranges = _spy_openecg(monkeypatch)
    array = _excerpt(22000)
    clear_sessions()
    try:
        from app.main import app

        client = TestClient(app)
        created = client.post(
            "/api/live/device",
            json={
                "fs": 1000,
                "channels": LEADS,
                "window_seconds": 10,
                "chunk_seconds": 0.25,
                "graph_path": str(graph),
                "reasoning_auto": False,
            },
        )
        assert created.status_code == 200, created.text
        sid = created.json()["id"]
        for start in range(0, 22000, 250):
            chunk = array[:, start:start + 250]
            payload = {"data": {lead: chunk[index].astype(float).tolist() for index, lead in enumerate(LEADS)}}
            posted = client.post(f"/api/live/{sid}/chunks", json=payload)
            assert posted.status_code == 200, posted.text
        from app.live_session import get_live_session

        session = get_live_session(sid)
        assert session.wait_idle(timeout=180)
        assert session.analysed_end == 20000
        assert len(ranges) == 2
        assert len(set(ranges)) == 2

        ranges.clear()
        _write_excerpt(uploaded, "excerpt", 30000)
        replay = start_replay_session(
            "uploaded:staff_iii/excerpt",
            signal_root=tmp_path,
            uploaded_root=uploaded,
            graph_root=tmp_path / "graphs",
            graph_path=str(graph),
            chunk_seconds=0.25,
            window_seconds=10,
            reasoning_auto=False,
            autostart=False,
            root=uploaded / "live",
        )
        source = replay._source
        while source.cursor < 22000:
            assert source.step() is not None
        assert replay.wait_idle(timeout=180)
        assert replay.analysed_end == 20000
        assert len(ranges) == 2
        assert replay.reasoning_starts == 0
    finally:
        clear_sessions()
        set_live_root(None)


def test_ac3_live_slots_match_a_fresh_prerecorded_evaluation(tmp_path: Path, monkeypatch) -> None:
    _require_openecg()
    import app.signal_service  # noqa: F401
    from app.signal_service import evaluate_signal_against_graph
    from symptom_detection.delineation_cache import get_cache

    _isolate(monkeypatch, tmp_path)
    uploaded = tmp_path / "uploaded"
    _use_tmp_uploaded(monkeypatch, uploaded)
    graph = _firing_graph(tmp_path / "graphs")
    _write_excerpt(uploaded, "golden", 22000)
    clear_sessions()
    release = threading.Event()
    entered = threading.Event()
    try:
        session = start_device_session(
            sampling_rate=1000,
            channels=LEADS,
            window_seconds=10,
            strategy="OpenEcg",
            reasoning_auto=False,
            graph_path=str(graph),
            graph_root=tmp_path / "graphs",
            root=uploaded / "live",
            signal_root=tmp_path,
            uploaded_root=uploaded,
        )
        original = session._turn

        def held() -> None:
            entered.set()
            assert release.wait(180)
            original()

        session._turn = held
        array = _excerpt(22000)
        session.ingest(array[:, :1])
        assert entered.wait(10)
        session.ingest(array[:, 1:])
        release.set()
        assert session.wait_idle(timeout=180)
        assert session.analysed_end == 20000
        live_peaks = [int(peak) for peak in session._cache().all_r_peaks()]
        live_slots = json.dumps(session.last_slot_snapshots, sort_keys=True, default=str)
        clear_cache()
        from symptom_detection.rule_cache import clear_rule_cache

        clear_rule_cache()
        from app.signal_sources import source_for
        from symptom_detection.rule_cache import get_rule_cache
        from symptom_detection.signal_eval import scripts_hash_for_graph

        scripts = scripts_hash_for_graph(graph)

        def _resolve(sid, **kwargs):
            return source_for(
                sid,
                signal_root=kwargs.get("signal_root", tmp_path),
                uploaded_root=kwargs.get("uploaded_root", uploaded),
            )

        npy = uploaded / "staff_iii" / "golden" / "signal.npy"
        golden_peaks: list[int] = []
        golden_slots: list[dict] = []
        for slot, (start, end) in enumerate(((0, 10000), (10000, 20000))):
            evaluate_signal_against_graph(
                graph_relative_path="tiny.graphml",
                signal_id="uploaded:staff_iii/golden",
                graph_root=tmp_path / "graphs",
                signal_root=tmp_path,
                uploaded_root=uploaded,
                delineation_strategy="OpenEcg",
                window_start_sample=start,
                window_end_sample=end,
                app_reasoning_cache=False,
            )
            cache = get_cache(
                "uploaded:staff_iii/golden",
                "OpenEcg",
                source_mtime=float(npy.stat().st_mtime),
                n_samples=22000,
                append_only=False,
                source_for=_resolve,
            )
            golden_peaks.extend(int(peak) for peak in cache.all_r_peaks() if start <= int(peak) < end)
            entry = get_rule_cache(
                "uploaded:staff_iii/golden",
                "tiny.graphml",
                graph.stat().st_mtime,
                cache,
                "OpenEcg",
                scripts_hash=scripts,
            )
            snap = entry.store.lookup(slot)
            assert snap is not None, slot
            golden_slots.append(snap)
            clear_cache()
            clear_rule_cache()
        assert live_peaks == golden_peaks
        assert json.dumps(golden_slots, sort_keys=True, default=str) == live_slots
        assert _rule_fired(session.last_slot_snapshots)
        left = {peak for peak in live_peaks if peak < 10000}
        right = {peak for peak in live_peaks if peak >= 10000}
        assert left.isdisjoint(right)
    finally:
        release.set()
        clear_sessions()
        set_live_root(None)


def test_ac12_short_replay_with_auto_reasoning_off(tmp_path: Path, monkeypatch) -> None:
    _require_openecg()
    _isolate(monkeypatch, tmp_path)
    uploaded = tmp_path / "uploaded"
    _use_tmp_uploaded(monkeypatch, uploaded)
    _write_excerpt(uploaded, "minute", 60000)
    ranges = _spy_openecg(monkeypatch)
    clear_sessions()
    try:
        session = start_replay_session(
            "uploaded:staff_iii/minute",
            signal_root=tmp_path,
            uploaded_root=uploaded,
            chunk_seconds=0.25,
            window_seconds=10,
            speed=1000.0,
            reasoning_auto=False,
            autostart=True,
            clock=FakeClock(),
            root=uploaded / "live",
        )
        thread = session._source._thread
        assert thread is not None
        thread.join(timeout=180)
        assert thread.is_alive() is False
        assert session.wait_idle(timeout=30)
        state = session.public_state()
        assert state["status"] == "finished"
        assert state["reasoning_auto"] is False
        assert session.reasoning_starts == 0
        assert ranges
        assert len(ranges) == len(set(ranges))
        assert session.npy_writes == len([event for event in session.events_log if event.get("kind") == "result"])
        assert session.npy_writes < 60000 / 250
    finally:
        clear_sessions()
        set_live_root(None)
