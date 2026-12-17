"""STA-428 review r4: the pending-run state lives in the values file (``run_start_pending``)."""

from __future__ import annotations

from tests.app.sta428_rig import Rig
from tests.app.test_sta428_mike_probes_r2 import rig  # noqa: F401
from tests.app.test_sta428_mike_probes_r3 import _second_window
from tests.app.test_sta428_r3_pending_run import NEW, _linked, _run, _stub


def _draft_retry(rig: Rig, session, values):
    """The first write after another window wrote answers 409 (the reload); the retry saves."""
    response = rig.draft(session, values)
    if response.status_code == 409:
        response = rig.draft(session, values)
    return response


def test_clear_saves_the_pending_field_and_the_attach_clears_it(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    assert "run_start_pending" not in rig.read_file()
    seen: dict = {}
    states: list = []
    _stub(rig, monkeypatch, session, seen, between=lambda: states.append(dict(rig.read_file())))
    _run(session, seen)
    assert states[0]["run_start_pending"] is True and states[0]["run_link"] == ""
    assert "run_start_pending" not in rig.read_file()  # the attach saved NEW and cleared it in one save
    assert rig.read_file()["run_link"] == NEW


def test_second_session_object_sees_the_pending_state_from_the_file(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    second = _second_window(rig, session)
    assert second is not session
    seen: dict = {}

    def other_window_writes():
        assert _draft_retry(rig, second, {"age": 30}).status_code == 200
        assert rig.read_file()["run_link"] == ""
        assert rig.read_file()["run_start_pending"] is True  # kept, not dropped
        assert second._run_start_pending is False  # its own memory knows nothing: the file told it

    _stub(rig, monkeypatch, session, seen, hold_lock=True, between=other_window_writes)
    _run(session, seen)
    assert rig.read_file()["run_link"] == "" and rig.read_file()["run_start_pending"] is True
    session.patient_values_state()  # the busy attach's flush
    assert rig.read_file()["run_link"] == NEW
    assert "run_start_pending" not in rig.read_file()


def test_other_window_does_not_write_the_old_link_back_after_the_new_one_is_saved(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    old = session.reasoning_run_id
    second = _second_window(rig, session)
    assert second.reasoning_run_id == old
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen)
    _run(session, seen)
    assert rig.read_file()["run_link"] == NEW
    response = _draft_retry(rig, second, {"age": 40})
    assert response.status_code == 200
    assert rig.read_file()["run_link"] == NEW
    assert second.reasoning_run_id == NEW


def test_restart_with_the_field_set_means_no_link_and_the_next_write_clears_it(rig: Rig, monkeypatch) -> None:
    session = _linked(rig)
    seen: dict = {}
    _stub(rig, monkeypatch, session, seen, hold_lock=True)
    _run(session, seen)
    assert rig.read_file()["run_start_pending"] is True
    from app.case_session import _BY_KEY, _SESSIONS

    _SESSIONS.clear()
    _BY_KEY.clear()
    again = rig.open()
    assert again.reasoning_run_id is None and again._run_start_pending is False
    assert rig.draft(again, {"age": 50}).status_code == 200
    saved = rig.read_file()
    assert "run_start_pending" not in saved and saved["run_link"] == ""
    rig.artifact = None
    rig.link_run(again, name="run-d")
    assert "run-d" in rig.read_file()["run_link"]


def test_old_file_without_the_field_loads_as_not_pending(rig: Rig) -> None:
    _linked(rig)
    payload = rig.read_file()
    payload.pop("run_start_pending", None)
    rig.write_file(payload)
    from app.case_session import _BY_KEY, _SESSIONS

    _SESSIONS.clear()
    _BY_KEY.clear()
    again = rig.open()
    assert again.reasoning_run_id == payload["run_link"]
    assert again._file_pending_stale is False


def test_M8_clear_after_other_window_wrote_still_clears_the_file(rig: Rig, monkeypatch) -> None:
    """The clear's rev check reloads once (TypedStale); the retry in the same call must still save the clear."""
    session = _linked(rig)
    second = _second_window(rig, session)
    assert _draft_retry(rig, second, {"age": 30}).status_code == 200  # the file moved under `session`
    seen: dict = {}
    states: list = []
    _stub(rig, monkeypatch, session, seen, between=lambda: states.append(dict(rig.read_file())))
    _run(session, seen)
    assert states[0]["run_link"] == "" and states[0]["run_start_pending"] is True
    assert rig.read_file()["run_link"] == NEW
