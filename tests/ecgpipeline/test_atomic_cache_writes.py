"""Windows-style replace failures must never break Math: retries, unique temp names, non-fatal cache writes."""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import pytest

from ecgpipeline import atomic_io


def test_unique_tmp_differs_per_write(tmp_path: Path) -> None:
    target = tmp_path / "ck1_abc.pkl"
    assert atomic_io.unique_tmp(target) != atomic_io.unique_tmp(target)
    assert ":" not in atomic_io.unique_tmp(target).name


def test_replace_retries_transient_permission_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(5, "Access is denied")
        return real(src, dst)

    monkeypatch.setattr(atomic_io.os, "replace", flaky)
    monkeypatch.setattr(atomic_io, "_REPLACE_WAIT_S", 0.0)
    target = tmp_path / "x.pkl"
    atomic_io.write_pickle_atomic(target, {"a": 1})
    with target.open("rb") as handle:
        assert pickle.load(handle) == {"a": 1}
    assert calls["n"] == 3


def test_cache_write_permission_error_is_non_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(src, dst):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(atomic_io.os, "replace", denied)
    monkeypatch.setattr(atomic_io, "_REPLACE_WAIT_S", 0.0)
    folder = tmp_path / "reasoning_cache"
    target = folder / "ck1_deccd9ed05483a31.pkl"
    ok = atomic_io.cache_write("test", lambda: atomic_io.write_pickle_atomic(target, {"a": 1}))
    assert ok is False
    assert not target.exists()
    assert list(folder.iterdir()) == []


def test_reasoning_and_rule_caches_survive_denied_replace(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache modules must call the non-fatal helper, never a bare tmp.replace."""
    import inspect

    from app import diagnosis_match_cache, patient_assignment_cache, reasoning_cache
    from symptom_detection import delineation_cache
    from symptom_detection import rule_cache

    for module in (reasoning_cache, rule_cache, delineation_cache, diagnosis_match_cache, patient_assignment_cache):
        source = inspect.getsource(module)
        assert "tmp.replace(" not in source, module.__name__
        assert "cache_write(" in source, module.__name__


def _max_overlap(run, n_threads: int = 4) -> int:
    import threading
    import time

    state = {"active": 0, "max": 0}
    guard = threading.Lock()

    def body() -> None:
        with guard:
            state["active"] += 1
            state["max"] = max(state["max"], state["active"])
        time.sleep(0.05)
        with guard:
            state["active"] -= 1

    threads = [threading.Thread(target=run, args=(body,)) for _ in range(n_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return state["max"]


def test_one_writer_per_cache_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "ck1_same.pkl"
    real = os.replace

    calls: list = []

    def slow_replace(src, dst):
        calls.append(src)
        current["body"]()
        return real(src, dst)

    current = {}
    monkeypatch.setattr(atomic_io.os, "replace", slow_replace)

    def run_write(body) -> None:
        current["body"] = body
        atomic_io.write_pickle_atomic(target, {"v": 1})

    assert _max_overlap(run_write) == 1
    assert len(set(calls)) == len(calls) == 4
    assert pickle.loads(atomic_io.read_bytes_locked(target)) == {"v": 1}


def test_evaluate_is_single_flight_per_signal_and_kb(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import signal_service

    def run(body) -> None:
        monkeypatch.setattr(signal_service, "_evaluate_signal_against_graph_unlocked", lambda *a, **k: body())
        signal_service.evaluate_signal_against_graph("kb/Graph.graphml", "sig-1", None, None, None)

    assert _max_overlap(run) == 1
