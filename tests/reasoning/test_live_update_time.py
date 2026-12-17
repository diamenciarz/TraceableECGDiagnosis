"""live-update-time: a live update is its own run and re-runs its reopened trees side by side.

Offline: no model is called. ``run_worker`` is a stub.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from reasoning import live_rerun


def test_reopened_trees_start_concurrently(monkeypatch) -> None:
    """Three trees pass a barrier of three only if they run at the same time."""
    barrier = threading.Barrier(3, timeout=10)
    seen: list[str] = []

    def fake_run_worker(state, dx_id, **kwargs):
        barrier.wait()  # BrokenBarrierError (a failure) if the trees were one after another
        seen.append(dx_id)

    monkeypatch.setattr(live_rerun, "run_worker", fake_run_worker)
    live_rerun._run_reopened_trees(None, ["a", "b", "c"], llm=None, agent_name="V10")
    assert sorted(seen) == ["a", "b", "c"]


def test_reopened_trees_width_is_capped_and_single_tree_runs_inline(monkeypatch) -> None:
    assert live_rerun._tree_parallelism("V10", {"worker_pool": {"start_width": 4}}, 11) == 4
    assert live_rerun._tree_parallelism("V10", {"worker_pool": {"start_width": 4}}, 2) == 2
    assert live_rerun._tree_parallelism("V10", {}, 0) == 1
    threads: list[str] = []
    monkeypatch.setattr(
        live_rerun, "run_worker", lambda state, dx, **kw: threads.append(threading.current_thread().name)
    )
    live_rerun._run_reopened_trees(None, ["only"], llm=None, agent_name="V10")
    assert threads == [threading.current_thread().name]


def test_update_gets_its_own_run_folder(tmp_path: Path, monkeypatch) -> None:
    from app import reasoning_service as rs
    from reasoning import paths

    monkeypatch.setattr(paths, "REASONING_RUNS_ROOT", tmp_path)
    args = ("kb", "dataset", "demo", "rec-run-sess", "V10")
    first = rs._click_run_dir(*args, rerun=False)
    assert not first.exists()
    first.mkdir(parents=True)
    # nothing written yet: a fresh start reuses the folder
    assert rs._click_run_dir(*args, rerun=True) == first
    (first / rs.CONTINUATION_FILENAME).write_text("{}", encoding="utf-8")
    second = rs._click_run_dir(*args, rerun=True)
    assert second != first and second.name == "V10" and second.parent.name == "rec-run-sess-2"
    second.mkdir(parents=True)
    (second / rs.CONTINUATION_FILENAME).write_text("{}", encoding="utf-8")
    third = rs._click_run_dir(*args, rerun=True)
    assert third.parent.name == "rec-run-sess-3"
    # a non-rerun start keeps its old name
    assert rs._click_run_dir(*args, rerun=False) == first


def test_step_records_of_two_runs_in_one_folder_merge_by_step(tmp_path: Path) -> None:
    """Why separate folders matter: one folder gives the update the first run's start."""
    from ecgpipeline import step_records as sr

    sr.write_record(tmp_path, "tree:x", "started", ts_start="2026-01-01T00:00:00+00:00")
    sr.write_record(
        tmp_path, "tree:x", "finished", ts_start="2026-01-01T00:00:00+00:00",
        ts_end="2026-01-01T00:00:30+00:00", status="ok",
    )
    other = tmp_path / "second"
    other.mkdir()
    sr.write_record(other, "tree:x", "started", ts_start="2026-01-01T00:05:00+00:00")
    sr.write_record(
        other, "tree:x", "finished", ts_start="2026-01-01T00:05:00+00:00",
        ts_end="2026-01-01T00:05:20+00:00", status="ok",
    )
    row = sr.timing_table(other)[0]
    assert (row["ts_start"], row["ts_end"]) == ("2026-01-01T00:05:00+00:00", "2026-01-01T00:05:20+00:00")
