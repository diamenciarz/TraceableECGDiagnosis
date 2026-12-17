"""Mike r3 probes for PR 349 at 35db482f: the pending-run state, plus the r4 additions.

Changed vs Mike's file (see the PR body): the restart line of
``test_probe_failed_run_start_keeps_the_saved_link`` (the accepted r3 contract is that a failed
start leaves the file at "no link"), and the `again._run_start_pending` assert of the restart probe
keeps its intent (the fresh object's in-memory flag is False).
"""

from __future__ import annotations

import pytest

from tests.app.sta428_rig import Rig
from tests.app.test_sta428_mike_probes_r2 import rig  # noqa: F401
from tests.app.test_sta428_r3_pending_run import NEW, _linked, _run, _stub


def test_probe_failed_run_start_keeps_the_saved_link(rig: Rig, monkeypatch) -> None:
    """No new run started: the session keeps its link and the pending state is gone from memory and file."""
    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200
    linked = session.reasoning_run_id
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, fail=True)
    with pytest.raises(RuntimeError):
        _run(session, seen)
    assert session.reasoning_run_id == linked
    assert session._run_start_pending is False
    assert "run_start_pending" not in rig.read_file()
    # Accepted r3 contract (test_run_start_raising_clears_the_flag_and_keeps_the_file_at_no_link): the
    # file stays at "no link" until the next typed write saves the session's link again.
    assert rig.read_file().get("run_link") == ""
    rig.restart()
    assert rig.open().reasoning_run_id is None


def test_probe_failed_start_then_typed_write_restores_the_link(rig: Rig, monkeypatch) -> None:
    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200
    linked = session.reasoning_run_id
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, fail=True)
    with pytest.raises(RuntimeError):
        _run(session, seen)
    assert rig.draft(session, {"age": 72}).status_code == 200
    assert rig.read_file().get("run_link") == linked  # flag cleared: typed writes save the link again


def test_probe_restart_while_pending_does_not_block_later_links(rig: Rig, monkeypatch) -> None:
    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, hold_lock=True)
    _run(session, seen)  # busy attach: new link pending, flag set
    assert session._run_start_pending is True
    from app.case_session import _BY_KEY, _SESSIONS

    _SESSIONS.clear()  # a process restart; the stubbed run keeps the session "running", so no settle
    _BY_KEY.clear()
    again = rig.open()
    assert again.reasoning_run_id is None
    assert again._run_start_pending is False  # the fresh object's in-memory flag; the file field is treated as none
    rig.artifact = None
    rig.link_run(again, name="run-c")
    assert "run-c" in rig.read_file()["run_link"]
    assert rig.draft(again, {"age": 73}).status_code == 200
    assert "run-c" in rig.read_file()["run_link"]


def test_probe_two_windows_share_one_session(rig: Rig) -> None:
    first = rig.open()
    second = rig.open()
    assert first is second


def test_probe_update_while_pending_does_not_clear_the_flag(rig: Rig, monkeypatch) -> None:
    """A typed write with the busy attach's link still pending keeps the flag; the flush saves the new link."""
    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, hold_lock=True)
    _run(session, seen)
    assert rig.draft(session, {"age": 74}).status_code == 200
    assert rig.read_file()["run_link"] == ""
    assert session._run_start_pending is True
    session.patient_values_state()
    assert rig.read_file()["run_link"] == NEW
    assert session._run_start_pending is False


def test_probe_attach_replace_oserror_then_flush_saves_new_link(rig: Rig, monkeypatch) -> None:
    """Windows sharing violation on the attach's replace: the link must still reach the file later."""
    from app import typed_values

    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200
    real_replace = typed_values.replace
    state = {"fail": 0}

    def flaky(tmp, dest):
        if state["fail"] > 0:
            state["fail"] -= 1
            raise PermissionError(13, "file in use")
        return real_replace(tmp, dest)

    monkeypatch.setattr("app.typed_values.replace", flaky)
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, between=lambda: state.__setitem__("fail", 1))
    _run(session, seen)
    assert session._typed_meta["link_pending"] is True
    session.patient_values_state()  # the GET flush
    assert rig.draft(session, {"age": 76}).status_code == 200
    assert rig.read_file()["run_link"] == NEW
    assert session._run_start_pending is False
    assert "run_start_pending" not in rig.read_file()


def test_probe_two_session_objects_other_writes_old_link_during_start(rig: Rig, monkeypatch) -> None:
    """Window 2 (own session object, as in the r2 two-window probe) types while window 1 starts run B."""
    from app.case_session import _BY_KEY, _SESSIONS

    first = rig.open()
    rig.link_run(first, name="run-a")
    assert rig.draft(first, {"age": 71}).status_code == 200
    old = first.reasoning_run_id
    rig.restart()
    second = rig.open()
    assert second.reasoning_run_id == old
    _SESSIONS[first.id] = first
    seen: dict = {}
    _stub(
        rig, monkeypatch, first, seen, hold_lock=True,
        between=lambda: [rig.draft(second, {"age": 30}), rig.draft(second, {"age": 31})],
    )
    _run(first, seen)
    _SESSIONS.clear()
    _BY_KEY.clear()
    again = rig.open()
    assert again.reasoning_run_id in (None, NEW)


def _second_window(rig: Rig, first):
    from app.case_session import _BY_KEY, _SESSIONS

    saved = dict(_SESSIONS), dict(_BY_KEY)
    _SESSIONS.clear()
    _BY_KEY.clear()
    second = rig.open()  # its own session object on the same case file
    _SESSIONS.update(saved[0])
    _SESSIONS[second.id] = second
    return second


def test_probe_C2_two_typed_writes_between_clear_and_busy_attach(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    seen: dict = {}

    def two_writes():
        assert rig.draft(session, {"age": 72}).status_code == 200
        assert rig.draft(session, {"age": 73}).status_code == 200

    _stub(rig, monkeypatch, session, seen, hold_lock=True, between=two_writes)
    _run(session, seen)
    assert seen["file_after_write"] == ""


def test_probe_M6_pending_link_flush_after_other_window_wrote(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, hold_lock=True)
    _run(session, seen)
    assert session._typed_meta["link_pending"] is True and not session._typed_meta["dirty"]
    second = _second_window(rig, session)
    assert rig.draft(second, {"age": 30}).status_code == 200
    session.patient_values_state()  # the GET flush: clean store, rev moved -> reload, retry
    assert rig.read_file()["run_link"] == NEW


def test_probe_M7_clear_after_other_window_wrote_refreshes_math(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    second = _second_window(rig, session)
    from tests.app.test_sta428_typed_values import type_and_update

    type_and_update(rig, second, {"age": 30})
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen)
    _run(session, seen)
    assert session.patient_values.get("age") == 30
    stale = session._last_evaluation
    session._refresh_math()
    assert stale == session._last_evaluation
