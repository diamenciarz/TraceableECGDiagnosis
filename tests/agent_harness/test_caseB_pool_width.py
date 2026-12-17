"""Case B item 4: pool 16/32, ``ECGM_POOL_MAX_WIDTH``, ``pool_width`` events.

Real ``WorkerPool`` built from the V9 agent config. Jobs are gated on events, so the
peak is forced and not sampled.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from agent_harness.worker_pool import WorkerPool
from reasoning.turn_loop import load_package_config
from run_records.log import read_run_log

HANG_S = 30.0
MAX_WIDTH_ENV = "ECGM_POOL_MAX_WIDTH"


@pytest.fixture(autouse=True)
def _no_env_override(monkeypatch):
    monkeypatch.delenv(MAX_WIDTH_ENV, raising=False)


def _v9_config() -> dict:
    return dict(load_package_config("V9"))


def _width_events(run_dir: Path) -> list[dict]:
    return [row for row in read_run_log(run_dir) if row.get("event") == "pool_width"]


def test_v9_config_is_16_and_32() -> None:
    raw = _v9_config()["worker_pool"]
    assert (raw["start_width"], raw["max_width"]) == (16, 32)
    with WorkerPool.from_config(_v9_config()) as pool:
        assert (pool.start_width, pool.max_width, pool.width) == (16, 32, 16)


def test_peak_concurrency_reaches_max_width_after_the_cache_gate(tmp_path: Path) -> None:
    """16 quick jobs widen the pool 16 -> 32; then 32 jobs hold at once.

    Widening is +1 per finished job, so reaching 32 needs 16 finishes first:
    16 quick jobs + 32 held jobs = 48 jobs (the spec's 40 can reach at most 24).
    """
    quick_jobs, held_jobs = 16, 32
    pool = WorkerPool.from_config(_v9_config(), run_dir=tmp_path)
    assert pool is not None
    lock = threading.Lock()
    gate_signal = threading.Event()
    all_held = threading.Event()
    release = threading.Event()
    state = {"running": 0, "peak": 0, "started": 0, "held": 0}
    before_gate_peak = {"peak": 0}

    def job(index: int) -> int:
        # Quick or held is decided by arrival order: slot waiters wake in any order.
        with lock:
            ticket = state["started"]
            state["started"] += 1
            state["running"] += 1
            state["peak"] = max(state["peak"], state["running"])
            if not pool.cache_released:
                before_gate_peak["peak"] = max(before_gate_peak["peak"], state["running"])
            quick = ticket < quick_jobs
        if ticket == 0:
            assert gate_signal.wait(HANG_S)
            pool.first_request_started()
        if quick:
            with lock:
                state["running"] -= 1
            return index
        with lock:
            state["held"] += 1
            if state["held"] == held_jobs:
                all_held.set()
        assert release.wait(HANG_S), "hang guard: release"
        with lock:
            state["running"] -= 1
        return index

    with pool:
        futures = [pool.submit(job, index) for index in range(quick_jobs + held_jobs)]
        # Cache-first: one job alone until the first request has started.
        assert not all_held.wait(0.3)
        with lock:
            assert state["running"] == 1 and before_gate_peak["peak"] == 1
        gate_signal.set()
        assert all_held.wait(HANG_S), dict(state)
        with lock:
            assert state["peak"] == pool.max_width == 32
            assert state["running"] == 32
        assert pool.width == 32
        release.set()
        assert sorted(future.result(timeout=HANG_S) for future in futures) == list(range(48))

    events = _width_events(tmp_path)
    assert events, "no pool_width events were logged"
    assert events[0]["from"] == 16 and events[0]["to"] == 17
    assert events[-1]["to"] == 32
    assert all(row["reason"] == "job_finished" for row in events)
    assert pool.width_events[0]["event"] == "pool_width"


def test_slow_down_halves_and_the_pool_widens_again(tmp_path: Path) -> None:
    pool = WorkerPool.from_config(_v9_config(), run_dir=tmp_path)
    assert pool is not None
    with pool:
        pool.first_request_started()
        pool.on_slow_down(2.0)
        assert pool.width == 8
        pool.on_slow_down(2.0)
        assert pool.width == 4
        assert pool.submit(lambda: "ok").result(timeout=HANG_S) == "ok"
        assert pool.width == 5

    events = _width_events(tmp_path)
    assert [(row["from"], row["to"], row["reason"]) for row in events] == [
        (16, 8, "slow_down"),
        (8, 4, "slow_down"),
        (4, 5, "job_finished"),
    ]


def test_width_stops_at_the_ceiling_without_logging_a_non_change(tmp_path: Path) -> None:
    config = {"worker_pool": {"start_width": 2, "max_width": 2}}
    with WorkerPool.from_config(config, run_dir=tmp_path) as pool:
        pool.first_request_started()
        for _ in range(3):
            pool.submit(lambda: None).result(timeout=HANG_S)
    assert _width_events(tmp_path) == []


def test_env_override_sets_max_width(monkeypatch) -> None:
    monkeypatch.setenv(MAX_WIDTH_ENV, "20")
    with WorkerPool.from_config(_v9_config()) as pool:
        assert (pool.start_width, pool.max_width) == (16, 20)


@pytest.mark.parametrize("value", ["0", "-3", "abc", "1.5"])
def test_invalid_env_override_raises(monkeypatch, value: str) -> None:
    monkeypatch.setenv(MAX_WIDTH_ENV, value)
    with pytest.raises(ValueError, match=MAX_WIDTH_ENV):
        WorkerPool.from_config(_v9_config())


def test_start_above_max_raises_at_start(monkeypatch) -> None:
    monkeypatch.setenv(MAX_WIDTH_ENV, "8")
    with pytest.raises(ValueError, match="start_width"):
        WorkerPool.from_config(_v9_config())
    with pytest.raises(ValueError, match="start_width"):
        WorkerPool(start_width=5, max_width=4)


@pytest.mark.parametrize("start,ceiling", [(0, 4), (4, 0)])
def test_width_below_one_raises(start: int, ceiling: int) -> None:
    with pytest.raises(ValueError, match=">= 1"):
        WorkerPool(start_width=start, max_width=ceiling)
