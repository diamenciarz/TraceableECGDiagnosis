"""STA-428 review r2: the run link on disk (write-ahead clear, pending marker, one retry on a reload)."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from tests.app.sta428_rig import Rig
from tests.app.test_sta428_mike_probes_r2 import _hold_app_lock_in_another_thread, rig  # noqa: F401


def _stub_run_start(rig: Rig, monkeypatch: pytest.MonkeyPatch, session, seen: dict, *, hold_lock: bool = False):
    """request_run with no model: the run start is a stub that records what the file said at that moment."""
    monkeypatch.setattr(session, "_mapping_rules_ready", lambda: True)
    monkeypatch.setattr(session, "run_ready", lambda: True)
    monkeypatch.setattr("app.reasoning_service.resolve_case_session_reasoning_agent", lambda agent: "stub")

    def start(**kwargs):
        seen["calls"] = seen.get("calls", 0) + 1
        seen["file_link"] = rig.read_file().get("run_link", "<none>")
        if hold_lock:
            seen["release"], seen["worker"] = _hold_app_lock_in_another_thread()
        return {"id": seen.get("new_id", "kb/uploaded/Demo_patient_E/run-b/V9")}

    monkeypatch.setattr("app.reasoning_service.start_click_time_reasoning_run", start)


def test_request_run_clears_the_saved_link_before_the_run_starts(rig: Rig, monkeypatch) -> None:
    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200
    assert "run-a" in rig.read_file()["run_link"]
    rev = rig.read_file()["rev"]
    seen: dict = {}
    _stub_run_start(rig, monkeypatch, session, seen)
    session.request_run()
    assert seen["file_link"] == ""  # cleared first, with the rev bumped
    assert rig.read_file()["rev"] > rev
    assert session.reasoning_run_id == "kb/uploaded/Demo_patient_E/run-b/V9"
    assert rig.read_file()["run_link"] == "kb/uploaded/Demo_patient_E/run-b/V9"  # the attach saved the new one


def test_request_run_with_a_busy_app_lock_answers_409_before_any_start(rig: Rig, monkeypatch) -> None:
    session = rig.open()
    rig.link_run(session, name="run-a")
    seen: dict = {}
    _stub_run_start(rig, monkeypatch, session, seen)
    release, worker = _hold_app_lock_in_another_thread()
    try:
        with pytest.raises(HTTPException) as info:
            session.request_run()
    finally:
        release.set()
        worker.join(10)
    assert info.value.status_code == 409
    assert seen.get("calls", 0) == 0  # nothing was started or spent


def test_request_run_then_busy_attach_then_restart_has_no_link(rig: Rig, monkeypatch) -> None:
    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200
    seen: dict = {}
    _stub_run_start(rig, monkeypatch, session, seen, hold_lock=True)
    try:
        session.request_run()  # the attach waits 5 s on the lock, then keeps run-b in memory
    finally:
        seen["release"].set()
        seen["worker"].join(10)
    assert session.reasoning_run_id.endswith("run-b/V9")
    assert rig.read_file()["run_link"] == ""
    from app.case_session import _BY_KEY, _SESSIONS

    _SESSIONS.clear()  # a process restart; the stubbed run keeps this session "running", so no settle
    _BY_KEY.clear()
    assert rig.open().reasoning_run_id is None  # "the last attached link, or none"


def test_busy_attach_marks_the_link_pending_and_a_flush_saves_it(rig: Rig) -> None:
    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200
    release, worker = _hold_app_lock_in_another_thread()
    try:
        rig.artifact = None
        rig.link_run(session, name="run-b")
    finally:
        release.set()
        worker.join(10)
    assert session._typed_meta["link_pending"] is True
    assert session._typed_meta["dirty"] is False  # a pending link is not an unsaved Update
    session.patient_values_state()  # the GET flush
    assert "run-b" in rig.read_file()["run_link"]
    assert session._typed_meta["link_pending"] is False


def test_attach_after_another_window_wrote_saves_the_new_link_in_the_same_hold(rig: Rig) -> None:
    from app.case_session import _SESSIONS
    from tests.app.test_sta428_typed_values import type_and_update

    first = rig.open()
    rig.link_run(first, name="run-a")
    type_and_update(rig, first, {"age": 71})
    rig.restart()
    second = rig.open()
    type_and_update(rig, second, {"age": 30})
    _SESSIONS[first.id] = first
    rig.artifact = None
    rig.link_run(first, name="run-b")
    assert "run-b" in rig.read_file()["run_link"]  # the retry wrote it; nothing is left pending
    assert first._typed_meta["link_pending"] is False
    assert first._typed_meta["dirty"] is False
    assert first.patient_values.get("age") == 30


def test_attach_does_not_commit_twice_when_the_lock_order_is_broken(rig: Rig, monkeypatch) -> None:
    from app.app_lock import LockOrderError

    session = rig.open()
    rig.link_run(session, name="run-a")
    commits: list[dict] = []
    original = session._commit_session_change
    monkeypatch.setattr(session, "_commit_session_change", lambda changes, **kw: commits.append(dict(changes)) or original(changes, **kw))
    with pytest.raises(LockOrderError):
        with session._lock:
            session.attach_reasoning_run(None, run_id="kb/uploaded/Demo_patient_E/other/V9")
    assert commits == []  # the app lock was refused before any commit ran
