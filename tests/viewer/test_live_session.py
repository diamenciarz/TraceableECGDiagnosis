"""Append-only caches and the simulated live session. No network and no LLM."""

from __future__ import annotations

import asyncio
import json
import pickle

import numpy as np
import pytest
from fastapi.testclient import TestClient

from symptom_detection.delineation_cache import SignalDelineationCache, clear_cache, get_cache, save_cache
from app.live_session import (
    LiveClock,
    ReasoningScheduler,
    clear_sessions,
    events_since,
    format_sse,
    iter_live_events,
    set_live_root,
    start_device_session,
    start_replay_session,
)
from reasoning.pack import build_case_pack
from app.signal_labels import labels_for_reasoning
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord


def _beat(peak: int, start: int | None = None, end: int | None = None) -> HeartbeatRecord:
    left = peak - 5 if start is None else start
    right = peak + 5 if end is None else end
    return HeartbeatRecord(0, BeatBoundary(left, right), {"II": {"R_peaks": peak}})


def _isolate_caches(monkeypatch, tmp_path):
    from symptom_detection import delineation_cache as delin_mod
    from symptom_detection import rule_cache as rule_mod

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delin")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "rules")
    clear_cache()


def test_non_append_cache_still_rejects_a_changed_stamp(tmp_path, monkeypatch):
    _isolate_caches(monkeypatch, tmp_path)
    signal_id = "uploaded:ward/fixed"
    entry = SignalDelineationCache(source_mtime=1.0, n_samples=100)
    entry.add_beats([_beat(10)], 0, 100)
    save_cache(signal_id, "test", entry)
    path = tmp_path / "delin"
    clear_cache()

    missed = get_cache(signal_id, "test", source_mtime=2.0, n_samples=100, append_only=False)
    assert missed.beats == []
    assert missed.n_samples == 100
    grown = get_cache(signal_id, "test", source_mtime=1.0, n_samples=120, append_only=False)
    assert grown.beats == []
    clear_cache()
    kept = get_cache(signal_id, "test", source_mtime=1.0, n_samples=100)
    assert [beat_peak(beat) for beat in kept.beats] == [10]
    assert any(path.rglob("*.pkl"))


def test_append_only_cache_keeps_every_delineated_beat_when_the_file_grows(tmp_path, monkeypatch):
    _isolate_caches(monkeypatch, tmp_path)
    signal_id = "uploaded:live/growing"
    entry = SignalDelineationCache(source_mtime=1.0, n_samples=100)
    entry.add_beats([_beat(10), _beat(90)], 0, 100)
    save_cache(signal_id, "test", entry)
    disk = next((tmp_path / "delin").rglob("*.pkl"))
    clear_cache()

    loaded = get_cache(
        signal_id,
        "test",
        source_mtime=4.0,
        n_samples=130,
        append_only=True,
    )
    assert loaded.n_samples == 130
    assert loaded.source_mtime == 4.0
    assert [beat_peak(beat) for beat in loaded.beats] == [10, 90]
    assert loaded.covered_ranges == [(0, 100)]
    with disk.open("rb") as handle:
        raw = pickle.load(handle)
    assert raw["n_samples"] == 100
    assert raw["source_mtime"] == 1.0

    clear_cache()
    same_length = get_cache(
        signal_id,
        "test",
        source_mtime=5.0,
        n_samples=100,
        append_only=True,
    )
    assert same_length.source_mtime == 5.0
    assert [beat_peak(beat) for beat in same_length.beats] == [10, 90]
    assert same_length.covered_ranges == [(0, 100)]

    clear_cache()
    shrunk = get_cache(signal_id, "test", source_mtime=6.0, n_samples=50, append_only=True)
    assert shrunk.beats == []
    assert disk.is_file()


def beat_peak(beat: HeartbeatRecord) -> int | None:
    from symptom_detection.delineation_cache import beat_r_peak_sample

    return beat_r_peak_sample(beat)


class FakeClock(LiveClock):
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


def _beats_for(start: int, end: int) -> list[HeartbeatRecord]:
    found = []
    for peak in (10, 40, 55):
        if start <= peak < end:
            found.append(_beat(peak))
    return found


def _write_source(root, name: str, samples: int) -> None:
    folder = root / "staff" / name
    folder.mkdir(parents=True)
    array = np.zeros((1, samples), dtype=np.float32)
    array[0, :] = np.linspace(0, 1, samples, dtype=np.float32)
    with (folder / "signal.npy").open("wb") as handle:
        np.save(handle, array)
    label = {
        "fs": 10,
        "channels": ["II"],
        "dataset": "staff",
        "record_id": name,
        "ground_truth": {
            "events": [{"id": "balloon", "label": "balloon inflated", "sample": 15}],
            "regions": [{"id": "infl", "label": "balloon inflation", "start_sample": 10, "end_sample": 30}],
            "territories": [{"id": "bi1-lcx", "artery": "LCX"}],
        },
    }
    (folder / "label.json").write_text(json.dumps(label), encoding="utf-8")


def test_replay_hides_markers_from_reasoning_and_trims_the_tail(tmp_path, monkeypatch):
    _isolate_caches(monkeypatch, tmp_path)
    source_root = tmp_path / "uploaded"
    _write_source(source_root, "tiny", 40)
    seen: list[dict] = []

    def runner(request: dict) -> dict:
        seen.append(request)
        return {"tokens": 1}

    evaluations: list[tuple[int, int]] = []
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = start_replay_session(
            "staff/tiny",
            signal_root=tmp_path,
            uploaded_root=source_root,
            speed=1.0,
            chunk_seconds=2.0,
            window_seconds=1.0,
            reasoning_interval_seconds=10.0,
            strategy="test",
            beat_fn=_beats_for,
            evaluate_fn=lambda _session, start, end: evaluations.append((start, end)) or {"ranking": [{"name": "X"}]},
            reasoning_runner=runner,
            reasoning_auto=False,
            autostart=False,
            root=tmp_path / "live",
        )
        assert session.public_state()["append_only"] is True
        assert session.public_state()["samples_written"] == 0
        first = session._source.step()
        assert first is not None
        assert first["samples_written"] == 20
        assert first["window"] is None
        assert first["new_beats"] == []
        assert any(event["label"] == "balloon inflated" for event in first["event_markers"])
        user = session.user_labels()
        assert user["events"][0]["label"] == "balloon inflated"
        assert user["territories"][0]["artery"] == "LCX"
        blob = json.dumps(seen)
        assert seen == []
        assert "balloon" not in blob
        assert "LCX" not in blob
        pack = build_case_pack(
            __import__("networkx").DiGraph(),
            visualization=[],
            labels=labels_for_reasoning(session.user_labels()),
        )
        packed = json.dumps(pack)
        assert "balloon" not in packed
        assert "LCX" not in packed

        second = session._source.step()
        assert second is not None
        assert second["samples_written"] == 40
        assert second["timeline_delta"]["kind"] == "splice"
        assert session._source.step() is None
        assert session.public_state()["status"] == "finished"
        assert evaluations == [(0, 10), (10, 20), (20, 30), (30, 40)]
        requested = session.request_reasoning()
        assert seen
        assert requested["reasoning_auto"] is False
        blob = json.dumps(seen)
        assert "balloon" not in blob
        assert "LCX" not in blob
        assert session.public_state()["reasoning_interval_seconds"] == 1.0
    finally:
        clear_sessions()
        set_live_root(None)


def test_growth_does_not_redelineate_a_committed_window(tmp_path, monkeypatch):
    _isolate_caches(monkeypatch, tmp_path)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = start_device_session(
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            reasoning_interval_seconds=100.0,
            strategy="test",
            beat_fn=_beats_for,
            evaluate_fn=lambda _session, start, end: {"ranking": [{"name": "Y", "start": start, "end": end}]},
            reasoning_auto=False,
            root=tmp_path / "live",
        )
        session.append(np.ones((1, 50), dtype=np.float32))
        assert session.wait_idle()
        assert session.delineation_calls == 3
        assert session._cache().all_r_peaks() == [10]
        calls = session.delineation_calls
        session.append(np.ones((1, 30), dtype=np.float32))
        assert session.wait_idle()
        assert session.n_samples == 80
        assert session.delineation_calls == calls + 3
        assert session._cache().all_r_peaks() == [10, 40, 55]
        label = json.loads(session.label_path.read_text(encoding="utf-8"))
        assert label["append_only"] is True
        assert str(label["content_identity"]).startswith("live1:")
    finally:
        clear_sessions()
        set_live_root(None)


def test_scheduler_does_not_start_runs_on_ingest(tmp_path, monkeypatch):
    _isolate_caches(monkeypatch, tmp_path)
    calls: list[int] = []

    def runner(request: dict) -> dict:
        calls.append(int(request["window"]["end_sample"]))
        return {"tokens": 1}

    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = start_device_session(
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            reasoning_interval_seconds=100.0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": []},
            reasoning_runner=runner,
            reasoning_auto=False,
            root=tmp_path / "live",
        )
        session.ingest(np.ones((1, 40), dtype=np.float32))
        assert session.wait_idle()
        assert calls == []
        assert session.public_state()["reasoning_auto"] is False
        session.request_reasoning()
        assert calls == [20]
        assert session.scheduler.tokens_used == 1

        never: list[dict] = []
        quiet = start_device_session(
            sampling_rate=10,
            channels=["II"],
            window_seconds=1.0,
            token_cap=0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": []},
            reasoning_runner=lambda request: never.append(request) or {"tokens": 1},
            reasoning_auto=False,
            root=tmp_path / "live",
        )
        grown = quiet.ingest(np.ones((1, 10), dtype=np.float32))
        assert never == []
        assert grown["samples_written"] == 10
        assert grown["reasoning_auto"] is False
    finally:
        clear_sessions()
        set_live_root(None)


def test_reasoning_scheduler_only_runs_on_request():
    seen: list[int] = []

    def runner(window: dict) -> dict:
        seen.append(int(window["end_sample"]))
        return {"tokens": 1}

    scheduler = ReasoningScheduler(runner, token_cap=None)
    assert seen == []
    scheduler.request({"end_sample": 20})
    assert seen == [20]
    scheduler.request({"end_sample": 40})
    assert seen == [20, 40]


def test_fake_clock_replay_finishes_without_real_sleep(tmp_path, monkeypatch):
    _isolate_caches(monkeypatch, tmp_path)
    source_root = tmp_path / "uploaded"
    _write_source(source_root, "pace", 20)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = start_replay_session(
            "uploaded:staff/pace",
            signal_root=tmp_path,
            uploaded_root=source_root,
            speed=1.0,
            chunk_seconds=1.0,
            window_seconds=1.0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": []},
            clock=FakeClock(),
            autostart=True,
            root=tmp_path / "live",
        )
        thread = session._source._thread
        assert thread is not None
        thread.join(timeout=1.0)
        assert thread.is_alive() is False
        assert session.public_state()["status"] == "finished"
        assert session.public_state()["samples_written"] == 20
    finally:
        clear_sessions()
        set_live_root(None)


def test_sse_drains_after_stop_and_since_skips_applied_events(tmp_path, monkeypatch):
    _isolate_caches(monkeypatch, tmp_path)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = start_device_session(
            sampling_rate=10,
            channels=["II"],
            window_seconds=10.0,
            strategy="test",
            beat_fn=lambda start, end: [],
            evaluate_fn=lambda *_args: {"ranking": []},
            reasoning_auto=False,
            root=tmp_path / "live",
        )
        session.append(np.ones((1, 4), dtype=np.float32))
        session.append(np.ones((1, 4), dtype=np.float32))
        assert format_sse({"samples_written": 1}).startswith("data: ")
        assert format_sse({"samples_written": 1}).endswith("\n\n")
        session.stop()
        drained = asyncio.run(_collect(session.id))
        assert drained
        assert all(item.startswith("data: ") for item in drained)
        kept = events_since(session.id, since=0)
        assert any(event.get("kind") == "result" for event in kept)
        flushed = int(session.public_state()["n_flushed"])
        assert all(
            int(event.get("end_sample") or 0) > flushed
            for event in kept
            if event.get("kind") == "delta"
        )
        result = next(event for event in kept if event.get("kind") == "result")
        assert events_since(session.id, since=int(result["seq"])) == []
    finally:
        clear_sessions()
        set_live_root(None)


async def _collect(session_id: str) -> list[str]:
    return [item async for item in iter_live_events(session_id, since=0)]


def test_live_http_device_chunk_and_sse(tmp_path, monkeypatch):
    from app.live_session import get_live_session
    from app.main import app

    _isolate_caches(monkeypatch, tmp_path)
    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        client = TestClient(app)
        missing = client.post("/api/live/replay", json={"record": ""})
        assert missing.status_code == 400
        created = client.post(
            "/api/live/device",
            json={
                "fs": 10,
                "channels": ["II"],
                "window_seconds": 1,
                "delineation_strategy": "test",
            },
        )
        assert created.status_code == 200
        body = created.json()
        assert body["append_only"] is True
        assert body["samples_written"] == 0
        sid = body["id"]
        live = get_live_session(sid)
        live.beat_fn = lambda start, end: []
        live.evaluate_fn = lambda *_args: {"ranking": []}
        live.reasoning_auto = False
        chunk = client.post(f"/api/live/{sid}/chunks", json={"data": {"II": [0.1, 0.2, 0.3]}})
        assert chunk.status_code == 200
        assert chunk.json()["samples_written"] == 3
        assert chunk.json()["window"] is None
        stopped = client.post(f"/api/live/{sid}/stop")
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"
        with client.stream("GET", f"/api/live/{sid}/events") as response:
            text = response.read().decode()
        assert text.startswith("data: ")
        assert "samples_written" in text
        state = client.get(f"/api/live/{sid}")
        assert state.status_code == 200
        assert state.json()["append_only"] is True
    finally:
        clear_sessions()
        set_live_root(None)


def test_record_is_required():
    from fastapi import HTTPException

    from app.live_session import resolve_record_id

    with pytest.raises(HTTPException):
        resolve_record_id("   ")
    with pytest.raises(HTTPException):
        resolve_record_id("096c")
    assert resolve_record_id("staff/096c") == "uploaded:staff/096c"
    assert resolve_record_id("uploaded:staff/096c") == "uploaded:staff/096c"
