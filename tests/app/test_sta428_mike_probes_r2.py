"""Mike r2 probes for PR 349 (STA-428): the busy and lock-order paths of the run-link save."""

from __future__ import annotations

import threading

import pytest

from tests.app.sta428_rig import Rig


@pytest.fixture()
def rig(tmp_path, monkeypatch) -> Rig:
    monkeypatch.setenv("ECG_LOCK_TEST_MODE", "1")
    from app import app_lock

    app_lock.clear_sensitive_events()
    return Rig(tmp_path, monkeypatch)


def _hold_app_lock_in_another_thread():
    from app.app_lock import app_mutation_lock

    held, release = threading.Event(), threading.Event()

    def holder():
        with app_mutation_lock(timeout=5):
            held.set()
            release.wait(30)

    worker = threading.Thread(target=holder, daemon=True)
    worker.start()
    assert held.wait(10)
    return release, worker


# MF2 through another door: attach B while the app lock is busy, then restart before any flush.
def test_probe_busy_attach_then_restart_does_not_restore_the_older_link(rig: Rig) -> None:
    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200  # the file says run-a
    session._clear_saved_run_link()  # request_run's write-ahead clear, before the new run starts
    release, worker = _hold_app_lock_in_another_thread()
    try:
        rig.artifact = None
        rig.link_run(session, name="run-b")  # waits 5 s, then keeps run-b in memory only
    finally:
        release.set()
        worker.join(10)
    newer = session.reasoning_run_id
    assert "run-b" in newer
    assert rig.read_file().get("run_link", "") == ""  # r2: the file says "no link", never run-a
    rig.restart()  # no GET, no draft, no Update in between
    again = rig.open()
    assert again.reasoning_run_id in (None, newer), again.reasoning_run_id


# Test mode must report an app lock taken under a session lock, never swallow it.
def test_probe_attach_under_the_session_lock_raises_in_test_mode(rig: Rig) -> None:
    from app.app_lock import LockOrderError
    from app.reasoning_service import _run_key_from_dir

    session = rig.open()
    run = rig.link_run(session, name="run-a")
    with pytest.raises(LockOrderError):
        with session._lock:
            session.attach_reasoning_run(None, run_id=_run_key_from_dir(run) + "-other")


# D4: a reload from disk is followed by _refresh_math; the attach path swallows TypedStale without it.
def test_probe_attach_after_another_window_wrote_refreshes_math_and_saves_the_link(rig: Rig) -> None:
    from app.case_session import _SESSIONS
    from tests.app.test_sta428_typed_values import type_and_update

    first = rig.open()
    rig.link_run(first, name="run-a")
    type_and_update(rig, first, {"age": 71})
    rig.restart()
    second = rig.open()  # another window on the same case
    type_and_update(rig, second, {"age": 30})
    _SESSIONS[first.id] = first
    assert first.patient_values.get("age") == 71
    rig.artifact = None
    rig.link_run(first, name="run-b")
    assert first.patient_values.get("age") == 30
    stale = first._last_evaluation
    first._refresh_math()
    fresh = first._last_evaluation
    assert stale == fresh  # the attach already refreshed the math
    newer = first.reasoning_run_id
    rig.restart()  # no GET in between
    again = rig.open()
    assert again.reasoning_run_id in (None, newer), again.reasoning_run_id


# D5's dirty-mismatch 409 says an Update is unsaved; a pending link alone must not produce it.
def test_probe_a_pending_link_alone_is_not_an_unsaved_update(rig: Rig) -> None:
    from app.case_session import _SESSIONS, TYPED_DIRTY_STALE_DETAIL

    first = rig.open()
    rig.link_run(first, name="run-a")
    assert rig.draft(first, {"age": 71}).status_code == 200
    release, worker = _hold_app_lock_in_another_thread()
    try:
        rig.artifact = None
        rig.link_run(first, name="run-b")  # busy: link kept in memory, marked pending
    finally:
        release.set()
        worker.join(10)
    assert first.typed.get("applied") in (None, [])  # nothing was applied by an Update
    rig.restart()
    second = rig.open()  # another window
    assert rig.draft(second, {"chest_pain": True}).status_code == 200
    _SESSIONS[first.id] = first
    response = rig.draft(first, {"has_diabetes": True})
    assert response.json().get("detail") != TYPED_DIRTY_STALE_DETAIL, response.json()
