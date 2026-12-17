"""Mike r1 probes for PR 349 (STA-428), kept as regression tests. Each test states the design rule it checks."""

from __future__ import annotations

import threading

import pytest

from app.case_session import _SESSIONS, get_case_session_by_key
from tests.app.sta428_rig import GRAPH_PATH, PATIENT, SIGNAL, CountingModel, Rig
from tests.app.test_sta428_typed_values import dirty_session, remove_run


@pytest.fixture()
def rig(tmp_path, monkeypatch) -> Rig:
    monkeypatch.setenv("ECG_LOCK_TEST_MODE", "1")
    from app import app_lock

    app_lock.clear_sensitive_events()
    return Rig(tmp_path, monkeypatch)


# D9: a link counts as deleted only on positive evidence about THAT link.
def test_probe_stale_run_link_lost_flag_never_unlinks_a_live_run(rig: Rig) -> None:
    session = rig.open()
    old = rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200
    rig.restart()
    remove_run(rig, "absent", old)
    again = rig.open()
    assert again.reasoning_run_id is None  # the dead link was dropped at reload
    rig.artifact = None
    rig.link_run(again, name="run-b")  # a new, live run for the same case
    live_key = again.reasoning_run_id
    assert rig.draft(again, {"age": 72}).status_code == 200
    body = rig.update(again).json()
    assert body.get("run_deleted") is False, body
    assert again.reasoning_run_id == live_key


# D5: the dirty-store GET only saves the snapshot; it must not fail an Update already in flight.
def test_probe_dirty_get_during_paid_call_does_not_fail_phase_two(rig: Rig, monkeypatch) -> None:
    session, _ = dirty_session(rig, monkeypatch)
    assert rig.draft(session, {"chest_pain": True}).status_code == 200
    seen: dict = {}

    class GetDuringCall(CountingModel):
        def invoke(self, messages):
            worker = threading.Thread(target=lambda: seen.setdefault("get", session.patient_values_state()))
            worker.start()
            worker.join(10)
            return super().invoke(messages)

    monkeypatch.setattr("app.reasoning_service.llm_for_reasoning_run", lambda: (GetDuringCall(), "replay"))
    response = rig.update(session)
    assert seen["get"]["unsaved"] is False  # the GET saved the snapshot (values unchanged)
    assert response.status_code == 200, response.text  # an Update whose GET saved the snapshot never 409s after the paid call


# D7: two spellings of one KB share one session, so a patient edit (which always sends the
# relative path) must still reach a session opened with the absolute one. No scan is needed.
def test_probe_patient_edit_lookup_uses_the_same_key_as_the_session(rig: Rig) -> None:
    absolute = str((rig.graphs / GRAPH_PATH).resolve())
    session = rig.open(graph_path=absolute)
    assert get_case_session_by_key(PATIENT, SIGNAL, GRAPH_PATH) is session


# Deviation 1: a persisted link must never bring back an older run than the one attached last.
def test_probe_restart_does_not_restore_an_older_run_link(rig: Rig) -> None:
    session = rig.open()
    rig.link_run(session, name="run-a")
    assert rig.draft(session, {"age": 71}).status_code == 200  # persists run-a as the link
    rig.artifact = None
    rig.link_run(session, name="run-b")  # a newer run, attached after the last typed write
    newer = session.reasoning_run_id
    rig.restart()
    again = rig.open()
    assert again.reasoning_run_id in (None, newer), again.reasoning_run_id


# D4 / AC5: two writers from the same base rev; the second is told, nothing is lost.
def test_probe_two_writers_same_base_rev(rig: Rig) -> None:
    first = rig.open()
    assert rig.draft(first, {"age": 70}).status_code == 200
    base = rig.read_file()["rev"]
    rig.restart()  # a second process: first stays alive with disk_rev == base
    second = rig.open()
    assert second._typed_meta["rev"] == base
    assert rig.draft(second, {"chest_pain": True}).status_code == 200
    _SESSIONS[first.id] = first
    response = rig.draft(first, {"has_diabetes": True})
    assert response.status_code == 409
    assert response.json()["detail"] == "this case changed in another window, reload"
    on_disk = rig.read_file()
    assert on_disk["rev"] == base + 1
    assert set(on_disk["value_drafts"]) == {"age", "chest_pain"}
    assert first.typed["rev"] == base + 1 and set(first.typed["value_drafts"]) == {"age", "chest_pain"}


# New GET: unknown id is 404; a clean store GET writes nothing.
def test_probe_patient_values_get_404_and_read_only(rig: Rig) -> None:
    assert rig.values(type("S", (), {"id": "nope"})()).status_code == 404
    session = rig.open()
    assert rig.draft(session, {"age": 70}).status_code == 200
    path = rig.values_file()
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    body = rig.values(session).json()
    assert body["unsaved"] is False and body["draft_count"] == 1
    assert [row["draft"] for row in body["fields"] if row["id"] == "age"] == [70]
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
