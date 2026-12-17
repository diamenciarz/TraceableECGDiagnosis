"""STA-428 review r3: a typed write while a run starts never writes the old link back (pending-run flag)."""

from __future__ import annotations

import pytest

from tests.app.sta428_rig import Rig
from tests.app.test_sta428_mike_probes_r2 import _hold_app_lock_in_another_thread, rig  # noqa: F401

NEW = "kb/uploaded/Demo_patient_E/run-b/V9"


def _stub(rig: Rig, monkeypatch, session, seen: dict, *, between=None, hold_lock=False, fail=False):
    monkeypatch.setattr(session, "_mapping_rules_ready", lambda: True)
    monkeypatch.setattr(session, "run_ready", lambda: True)
    monkeypatch.setattr("app.reasoning_service.resolve_case_session_reasoning_agent", lambda agent: "stub")

    def start(**kwargs):
        if between is not None:
            between()  # a typed write between the write-ahead clear and the attach
        seen["file_after_write"] = rig.read_file().get("run_link", "<none>")
        seen["memory_after_write"] = session.reasoning_run_id
        if fail:
            raise RuntimeError("run start failed")
        if hold_lock:
            seen["release"], seen["worker"] = _hold_app_lock_in_another_thread()
        return {"id": NEW}

    monkeypatch.setattr("app.reasoning_service.start_click_time_reasoning_run", start)


def _run(session, seen):
    try:
        return session.request_run()
    finally:
        if "release" in seen:
            seen["release"].set()
            seen["worker"].join(10)


def _linked(rig: Rig):
    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200
    assert "run-a" in rig.read_file()["run_link"]
    return session


def test_typed_write_between_clear_and_busy_attach_leaves_no_link_after_restart(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    old = session.reasoning_run_id
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, hold_lock=True, between=lambda: rig.draft(session, {"age": 72}))
    _run(session, seen)
    assert seen["file_after_write"] == ""  # the typed write saved "no link", not run-a
    assert seen["memory_after_write"] == old  # the UI still shows run-a
    assert session.reasoning_run_id == NEW
    assert rig.read_file()["run_link"] == ""
    from app.case_session import _BY_KEY, _SESSIONS

    _SESSIONS.clear()  # a process restart; the stubbed run keeps this session "running", so no settle
    _BY_KEY.clear()
    assert rig.open().reasoning_run_id is None
    assert rig.read_file()["run_link"] == ""


def test_flag_clears_when_the_attach_saves(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen)
    _run(session, seen)
    assert session._run_start_pending is False
    assert rig.read_file()["run_link"] == NEW
    assert rig.draft(session, {"age": 73}).status_code == 200
    assert rig.read_file()["run_link"] == NEW


def test_busy_attach_then_flush_saves_the_new_link_and_clears_the_flag(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, hold_lock=True)
    _run(session, seen)
    assert session._run_start_pending is True
    assert rig.read_file()["run_link"] == ""
    session.patient_values_state()  # the GET flush
    assert rig.read_file()["run_link"] == NEW
    assert session._run_start_pending is False
    assert rig.draft(session, {"age": 74}).status_code == 200
    assert rig.read_file()["run_link"] == NEW


def test_typed_write_after_busy_attach_keeps_the_new_link_pending_until_a_flush(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, hold_lock=True)
    _run(session, seen)
    assert rig.draft(session, {"age": 75}).status_code == 200
    assert rig.read_file()["run_link"] == ""  # still no link on disk
    assert session._typed_meta["link_pending"] is True  # the flush still has the new link to save
    session.patient_values_state()
    assert rig.read_file()["run_link"] == NEW
    assert session._run_start_pending is False


def test_run_start_raising_clears_the_flag_and_keeps_the_file_at_no_link(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    old = session.reasoning_run_id
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, fail=True)
    with pytest.raises(RuntimeError):
        _run(session, seen)
    assert session._run_start_pending is False
    assert session.reasoning_run_id == old
    assert rig.read_file()["run_link"] == ""


def _clear_commit_raises(session, monkeypatch, exc: BaseException) -> None:
    real = session._commit_session_change

    def commit(changes, *args, **kwargs):
        if changes.get("run_start_pending") is False:  # only the clear after a failed start
            raise exc
        return real(changes, *args, **kwargs)

    monkeypatch.setattr(session, "_commit_session_change", commit)


def test_lock_order_error_in_the_pending_clear_propagates_out_of_request_run(rig: Rig, monkeypatch) -> None:
    from app.app_lock import LockOrderError

    session = _linked(rig)
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, fail=True)
    _clear_commit_raises(session, monkeypatch, LockOrderError("wrong order"))
    with pytest.raises(LockOrderError):
        _run(session, seen)


@pytest.mark.parametrize("kind", ["os", "busy", "http"])
def test_tolerated_errors_in_the_pending_clear_leave_the_starts_error_and_no_link(rig: Rig, monkeypatch, kind) -> None:
    from fastapi import HTTPException

    from app.app_lock import AppBusy

    exc = {"os": OSError("disk"), "busy": AppBusy("x"), "http": HTTPException(status_code=409, detail="busy")}[kind]
    session = _linked(rig)
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, fail=True)
    _clear_commit_raises(session, monkeypatch, exc)
    with pytest.raises(RuntimeError, match="run start failed"):
        _run(session, seen)
    assert session._run_start_pending is False
    assert rig.read_file()["run_link"] == ""


def test_failed_start_clear_retries_after_a_genuine_typed_stale(rig: Rig, monkeypatch) -> None:
    """Another window saves between the clear's rev check and its save: the retry still clears the flag on disk."""
    from app import typed_values
    from app.case_session import TypedStale
    from tests.app.test_sta428_mike_probes_r3 import _second_window

    session = _linked(rig)
    second = _second_window(rig, session)
    # The other window's math refresh takes the math lock, which the lock-order guard forbids under the app
    # lock the clear holds on this thread; the refresh is not what is tested here.
    monkeypatch.setattr(second, "_refresh_math", lambda: None)
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, fail=True)
    real = session._commit_session_change
    calls = {"clear": 0, "stale": 0}

    def commit(changes, *args, **kwargs):
        if changes.get("run_start_pending") is False:  # the clear after the failed start
            calls["clear"] += 1
            if calls["clear"] == 1:  # the other window types after the start, before this save
                try:  # same thread: the app lock is reentrant. A stale window reloads, then the retry saves.
                    second.save_patient_draft({"age": 44})
                except TypedStale:
                    second.save_patient_draft({"age": 44})
            try:
                return real(changes, *args, **kwargs)
            except TypedStale:
                calls["stale"] += 1
                raise
        return real(changes, *args, **kwargs)

    monkeypatch.setattr(session, "_commit_session_change", commit)
    with pytest.raises(RuntimeError, match="run start failed"):
        _run(session, seen)
    assert calls["stale"] == 1 and calls["clear"] == 2  # a real rev-check refusal, then the retry
    found, _typed, run_link, pending = typed_values.read_file_ex(rig.values_file())
    assert found == typed_values.READ_OK
    assert run_link == "" and pending is False
    assert session._run_start_pending is False
