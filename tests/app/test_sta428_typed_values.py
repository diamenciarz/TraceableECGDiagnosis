"""STA-428: typed patient values survive an app restart.

HTTP route tests through ``POST /api/case-sessions`` with no ``evaluate_fn``, a run key under
``REASONING_RUNS_ROOT`` and ``ECG_LOCK_TEST_MODE=1``. Fake models only; every root is a temp dir.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tests.app.sta428_rig import GRAPH_PATH, PATIENT, SIGNAL, CountingModel, Rig

LAB = {
    "metric": "troponin",
    "value": 20,
    "unit": "ng/L",
    "url": 14,
    "url_unit": "ng/L",
    "assay": "hs",
    "time": "2026-11-02T10:00",
    "role": "baseline",
    "hours_after_procedure": None,
}


@pytest.fixture()
def rig(tmp_path, monkeypatch) -> Rig:
    monkeypatch.setenv("ECG_LOCK_TEST_MODE", "1")
    from app import app_lock

    app_lock.clear_sensitive_events()
    return Rig(tmp_path, monkeypatch)


def age_in_math(evaluation: dict[str, Any]) -> Any:
    """The ``age`` value the real rule evaluation used."""
    for row in evaluation["rules"]["visualization"]:
        if row.get("rule_name") == "age_band":
            for item in row.get("triggered_symptoms") or []:
                if item.get("node_name") == "age":
                    return item.get("value")
    return None


def typed_of(session) -> dict[str, Any]:
    return copy.deepcopy(session.typed)


def file_state(path: Path) -> tuple[bytes, int]:
    return path.read_bytes(), path.stat().st_mtime_ns


def no_temp_files(rig: Rig) -> None:
    assert [path.name for path in rig.files() if path.name.endswith(".tmp")] == []


def type_and_update(rig: Rig, session, values=None, labs=None):
    assert rig.draft(session, values, labs).status_code == 200
    response = rig.update(session)
    assert response.status_code == 200, response.text
    return response.json()


# --- AC1 -----------------------------------------------------------------------------------------
def test_ac1_typed_values_labs_drafts_and_applied_survive_a_restart(rig: Rig) -> None:
    first = rig.open()
    run = rig.link_run(first)
    key = first.reasoning_run_id
    assert key and not Path(key).is_absolute() and run.is_dir()
    assert rig.draft(first, {"age": "71", "chest_pain": True}, [LAB]).status_code == 200
    body = rig.update(first).json()
    assert body["model_calls"] == 1 and body["saved"] is True and body["run_deleted"] is False
    assert rig.draft(first, {"age": 72}).status_code == 200
    expected = typed_of(first)
    assert expected["values"]["age"]["value"] == 71
    assert expected["value_drafts"]["age"]["value"] == 72
    assert [item["name"] for item in expected["applied"]] == ["age", "chest_pain", "troponin"]
    assert expected["labs"] and expected["rev"] == 4  # the attach, then three typed writes

    rig.restart()
    second = rig.open()
    assert second.id != first.id
    assert typed_of(second) == expected  # values, labs, drafts, applied and rev
    assert second.reasoning_run_id == key  # the run link is kept
    assert age_in_math(rig.evaluation(second)) == 71  # math ran with the typed value, not the draft


# --- AC2 -----------------------------------------------------------------------------------------
def test_ac2_only_typed_values_come_back(rig: Rig) -> None:
    from app.case_session import notify_signal_context_changed

    rig.assignments = [
        {"node_name": "age", "subject_key": "age", "label": "Age", "datatype": "number", "value": 55, "status": "found"}
    ]
    first = rig.open()
    assert first.patient_values.get("age") == 55  # a mapping value, not a typed one
    rig.link_run(first)
    type_and_update(rig, first, {"chest_pain": True})
    first._apply_review_picks(
        [{"kind": "node", "node_name": "age", "value": 60, "unknown": False}]
    )
    assert first.patient_values["age"] == 60  # a review pick
    before = file_state(rig.values_file())
    notify_signal_context_changed(PATIENT, SIGNAL)  # a new document
    assert file_state(rig.values_file()) == before  # picks, notices and mapping never touch the file

    rig.assignments = []  # the assignment cache was cleared
    rig.restart()
    second = rig.open()
    assert "age" not in second.patient_values  # neither the mapping value nor the pick came back
    assert second.patient_values["chest_pain"] is True and second.typed["values"].keys() == {"chest_pain"}


# --- AC3 -----------------------------------------------------------------------------------------
def test_ac3_typed_values_win_over_mapping_live_and_after_a_reload(rig: Rig) -> None:
    first = rig.open()
    rig.link_run(first)
    type_and_update(rig, first, {"age": 71})
    before = file_state(rig.values_file())
    rig.assignments = [
        {"node_name": "age", "subject_key": "age", "label": "Age", "datatype": "number", "value": 55, "status": "found"}
    ]
    first._run_mapping()  # mapping finishes in a live session
    assert first.patient_values["age"] == 71
    assert first.value_provenance["age"] == "clinician"
    assert file_state(rig.values_file()) == before  # the mapping commit did not write the file

    rig.restart()
    second = rig.open()  # mapping answers 55 again after the reload
    assert second.patient_values["age"] == 71
    assert file_state(rig.values_file()) == before


# --- AC4 -----------------------------------------------------------------------------------------
def test_ac4_lock_order_and_a_busy_app_lock(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import app_lock
    from app.case_session import notify_patient_edit

    session = rig.open()
    rig.link_run(session)
    assert rig.draft(session, {"age": 70}).status_code == 200  # no LockOrderError in test mode
    session._apply_review_picks([{"kind": "node", "node_name": "chest_pain", "value": False, "unknown": False}])
    assert notify_patient_edit(PATIENT, SIGNAL, GRAPH_PATH, {"chest_pain": True}) is not None
    assert rig.update(session).status_code == 200
    assert app_lock.sensitive_events() == []  # no model call or rmtree ran under the app lock

    path = rig.values_file()
    before_file = file_state(path)
    before_typed = typed_of(session)
    monkeypatch.setattr(app_lock, "USER_LOCK_TIMEOUT_S", 0.2)
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with app_lock.app_mutation_lock():
            held.set()
            release.wait(10)

    thread = threading.Thread(target=hold)
    thread.start()
    assert held.wait(5)
    try:
        response = rig.draft(session, {"age": 90})
    finally:
        release.set()
        thread.join()
    assert response.status_code == 409 and response.json()["detail"].startswith("busy, retry")
    assert file_state(path) == before_file
    assert typed_of(session) == before_typed


def test_user_lock_timeout_is_ten_seconds() -> None:
    from app import app_lock

    assert app_lock.USER_LOCK_TIMEOUT_S == 10.0


# --- AC5 -----------------------------------------------------------------------------------------
def test_ac5_a_new_rev_on_disk_is_told_not_overwritten(rig: Rig) -> None:
    session = rig.open()
    assert rig.draft(session, {"age": 70}).status_code == 200
    payload = rig.read_file()
    payload["rev"] += 1  # another process wrote
    payload["values"] = {"age": {"value": 99, "label": "Age", "edit_id": "other-1"}}
    payload["applied"] = [{"edit_id": "other-1", "kind": "value", "name": "age", "label": "Age", "value": 99}]
    rig.write_file(payload)
    before = file_state(rig.values_file())
    response = rig.draft(session, {"age": 80})
    assert response.status_code == 409
    assert response.json()["detail"] == "this case changed in another window, reload"
    assert file_state(rig.values_file()) == before  # not overwritten
    assert session.typed["values"]["age"]["edit_id"] == "other-1"  # the session shows the disk state
    assert session.typed["rev"] == payload["rev"]
    assert age_in_math(rig.evaluation(session)) == 99  # math was refreshed from the disk values
    assert rig.draft(session, {"age": 81}).status_code == 200  # and the retry goes through


# --- AC6 -----------------------------------------------------------------------------------------
def test_ac6_a_failed_temp_write_changes_nothing(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    session = rig.open()
    assert rig.draft(session, {"age": 70}).status_code == 200
    before_file = file_state(rig.values_file())
    before = typed_of(session)
    drafts = dict(session.value_drafts)

    def boom(dest, payload):
        raise OSError("disk full")

    monkeypatch.setattr("app.typed_values.write_tmp", boom)
    response = rig.draft(session, {"age": 71})
    assert response.status_code == 409 and response.json()["detail"].startswith("close the file and retry")
    assert typed_of(session) == before and dict(session.value_drafts) == drafts
    assert file_state(rig.values_file()) == before_file
    no_temp_files(rig)


def test_ac6_a_failed_replace_after_the_run_write_keeps_the_session_in_step(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reasoning.run_state import REPORT_STORE

    session = rig.open()
    rig.link_run(session)
    assert rig.draft(session, {"age": 71}).status_code == 200
    on_disk = rig.read_file()

    real = __import__("app.typed_values", fromlist=["replace"]).replace
    monkeypatch.setattr("app.typed_values.replace", lambda tmp, dest: (_ for _ in ()).throw(PermissionError("open")))
    response = rig.update(session)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["saved"] is False and body["model_calls"] == 1
    assert body["warning"] == "values applied but not saved to disk; close the file"
    assert session.patient_values["age"] == 71  # the session matches the run
    stored = rig.state.read().payload(REPORT_STORE)
    assert stored["sections"]["conclusion"].get("patched") is True
    assert CountingModel.calls == 1
    no_temp_files(rig)
    assert rig.read_file() == on_disk  # the file still holds the drafts
    # Memory adopts the merged typed and rev + 1 only after replace_file succeeds (P8).
    assert session._typed_meta["rev"] == on_disk["rev"] and session._typed_meta["dirty"] is True
    assert session.typed["rev"] == on_disk["rev"]

    shown = rig.store(session)  # the lock is free, but the write still fails
    assert shown["unsaved"] is True and "values applied but not saved to disk; close the file" in shown["warnings"]
    monkeypatch.setattr("app.typed_values.replace", real)
    healed = rig.store(session)  # the next GET writes the snapshot
    assert healed["unsaved"] is False
    saved = rig.read_file()
    assert saved["values"]["age"]["value"] == 71 and saved["value_drafts"] == {} and saved["rev"] == on_disk["rev"] + 1
    again = rig.update(session)  # nothing left to apply
    assert again.status_code == 200 and again.json()["model_calls"] == 0 and CountingModel.calls == 1


def test_ac6_a_crash_after_the_run_write_leaves_the_drafts(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    session = rig.open()
    rig.link_run(session)
    assert rig.draft(session, {"age": 71}).status_code == 200

    from app import typed_values

    real = typed_values.replace

    def crash(tmp, dest):
        raise RuntimeError("process died")

    monkeypatch.setattr("app.typed_values.replace", crash)
    with pytest.raises(RuntimeError, match="process died"):
        rig.update(session)
    assert CountingModel.calls == 1  # the paid call and the run write happened
    no_temp_files(rig)
    monkeypatch.setattr("app.typed_values.replace", real)
    rig.restart()
    again = rig.open()
    assert again.typed["value_drafts"]["age"]["value"] == 71  # the drafts are present
    assert again.typed["applied"] == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows holds a file open against a replace")
def test_ac6_windows_open_handle(rig: Rig) -> None:  # pragma: no cover - Windows only
    session = rig.open()
    assert rig.draft(session, {"age": 70}).status_code == 200
    handle = rig.values_file().open("rb")
    threading.Timer(0.3, handle.close).start()
    assert rig.draft(session, {"age": 71}).status_code == 200  # replace_file retries until it closes


# --- AC7 -----------------------------------------------------------------------------------------
def test_ac7_70_71_70_lists_three_entries(rig: Rig) -> None:
    session = rig.open()
    rig.link_run(session)
    for value in (70, 71, 70):
        type_and_update(rig, session, {"age": value})
    edits = session.case["review_edits"]
    assert [item["value"] for item in edits] == [70, 71, 70]
    assert [item["label"] for item in edits] == ["Age", "Age", "Age"]  # the node label, not the key
    assert len({item["edit_id"] for item in edits}) == 3
    assert [item["value"] for item in session.typed["applied"]] == [70, 71, 70]


def test_ac7_a_crash_rerun_lists_the_edit_once(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    session = rig.open()
    rig.link_run(session)
    assert rig.draft(session, {"age": 71}).status_code == 200
    draft_id = session.typed["value_drafts"]["age"]["draft_id"]
    from app import typed_values

    real = typed_values.replace
    monkeypatch.setattr("app.typed_values.replace", lambda tmp, dest: (_ for _ in ()).throw(RuntimeError("died")))
    with pytest.raises(RuntimeError):
        rig.update(session)
    monkeypatch.setattr("app.typed_values.replace", real)
    rig.restart()
    again = rig.open()
    assert rig.update(again).status_code == 200
    edits = again.case["review_edits"]
    assert [item["value"] for item in edits] == [71] and edits[0]["edit_id"] == draft_id
    assert [item["edit_id"] for item in again.typed["applied"]] == [draft_id]


# --- helpers for the deleted-run, dirty-store and merge tests ---------------------------------------
def spy_commits(session) -> list[set[str]]:
    seen: list[set[str]] = []
    real = session._commit_session_change

    def wrapper(changes, **kwargs):
        seen.append(set(changes))
        return real(changes, **kwargs)

    session._commit_session_change = wrapper
    return seen


def remove_run(rig: Rig, how: str, run: Path) -> None:
    import shutil

    from app.tree_delete import write_delete_marker

    if how == "absent":
        shutil.rmtree(run)
    else:
        write_delete_marker(run.parent, run)


def fail_replace(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Make the replace of the values file fail like a held Windows handle. Returns the real one."""
    from app import typed_values

    real = typed_values.replace

    def denied(tmp, dest):
        raise PermissionError("file is open")

    monkeypatch.setattr("app.typed_values.replace", denied)
    return real


def dirty_session(rig: Rig, monkeypatch: pytest.MonkeyPatch, values=None, labs=None):
    """A session whose Update applied the drafts but could not save: ``dirty`` is set."""
    session = rig.open()
    rig.link_run(session)
    assert rig.draft(session, values if values is not None else {"age": 71}, labs).status_code == 200
    real = fail_replace(monkeypatch)
    body = rig.update(session).json()
    assert body["saved"] is False
    monkeypatch.setattr("app.typed_values.replace", real)
    return session, body


def hold_app_lock_in_another_process(path: Path):
    """A real second process that holds the app lock file until it is killed."""
    import subprocess

    code = (
        "import sys,time\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "from pathlib import Path\n"
        "from ecgpipeline.store_writer import blocking_file_lock\n"
        "with blocking_file_lock(Path(sys.argv[1]), timeout=5):\n"
        "    print('locked', flush=True)\n"
        "    time.sleep(60)\n"
    )
    src = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.Popen([sys.executable, "-c", code, str(path), src], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None and proc.stdout.readline().strip() == "locked"
    return proc


# --- AC8: one deleted-run rule, live and after a restart -----------------------------------------
@pytest.mark.parametrize("how", ["absent", "marked"])
def test_ac8_a_deleted_run_is_a_free_apply_in_one_commit(rig: Rig, how: str) -> None:
    session = rig.open()
    run = rig.link_run(session)
    assert rig.draft(session, {"age": 71}).status_code == 200
    remove_run(rig, how, run)
    commits = spy_commits(session)
    response = rig.update(session)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["run_deleted"] is True and body["model_calls"] == 0 and CountingModel.calls == 0
    assert session.reasoning_run_id is None and session.patient_values["age"] == 71
    typed_commits = [keys for keys in commits if "typed" in keys]
    assert len(typed_commits) == 1 and "reasoning_run_id" in typed_commits[0]  # link drop + values: one commit
    assert rig.read_file()["run_link"] == "" and rig.read_file()["values"]["age"]["value"] == 71


@pytest.mark.parametrize("how", ["absent", "marked"])
def test_ac8_a_deleted_run_after_a_restart(rig: Rig, how: str) -> None:
    session = rig.open()
    run = rig.link_run(session)
    assert rig.draft(session, {"age": 71}).status_code == 200
    rig.restart()
    remove_run(rig, how, run)
    again = rig.open()  # the reload decides with the same function
    assert again.reasoning_run_id is None
    body = rig.update(again).json()
    assert body["run_deleted"] is True and body["model_calls"] == 0 and CountingModel.calls == 0
    assert again.patient_values["age"] == 71


def test_ac8_a_valid_production_key_is_never_dropped(rig: Rig) -> None:
    session = rig.open()
    rig.link_run(session)
    key = session.reasoning_run_id
    body = type_and_update(rig, session, {"age": 71})
    assert body["run_deleted"] is False and session.reasoning_run_id == key
    rig.restart()
    assert rig.open().reasoning_run_id == key


@pytest.mark.parametrize("breakage", ["no_runs_root", "malformed_key", "absolute_outside", "oserror"])
def test_ac8_a_link_that_cannot_be_checked_is_a_409_and_stays(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, breakage: str
) -> None:
    session = rig.open()
    rig.link_run(session)
    assert rig.draft(session, {"age": 71}).status_code == 200
    if breakage == "no_runs_root":
        nowhere = rig.tmp / "unmounted"
        monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", nowhere)
        monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", nowhere)
    elif breakage == "malformed_key":
        session._commit_session_change({"reasoning_run_id": "../../outside"}, bump=False)
    elif breakage == "absolute_outside":
        session._commit_session_change({"reasoning_run_id": str(rig.tmp / "elsewhere")}, bump=False)
    else:
        def boom(*_args, **_kwargs):
            raise OSError("device not ready")

        monkeypatch.setattr("app.tree_delete.path_is_marked", boom)
    link = session.reasoning_run_id
    before = file_state(rig.values_file())
    response = rig.update(session)
    assert response.status_code == 409 and response.json()["detail"] == "run link can't be checked, retry"
    assert session.reasoning_run_id == link and CountingModel.calls == 0
    assert file_state(rig.values_file()) == before
    assert session.typed["value_drafts"]["age"]["value"] == 71  # never a free edit


def test_ac8_a_run_key_that_resolves_to_a_regular_file_is_unchecked_never_deleted(rig: Rig) -> None:
    import shutil

    session = rig.open()
    run = rig.link_run(session)
    key = session.reasoning_run_id
    assert rig.draft(session, {"age": 71}).status_code == 200
    shutil.rmtree(run)
    run.write_text("not a folder", encoding="utf-8")  # the key still resolves, to a file
    before = file_state(rig.values_file())
    assert session._run_link_state()[0] == "unchecked"
    response = rig.update(session)
    assert response.status_code == 409 and response.json()["detail"] == "run link can't be checked, retry"
    assert session.reasoning_run_id == key and CountingModel.calls == 0
    assert file_state(rig.values_file()) == before
    assert session.typed["value_drafts"]["age"]["value"] == 71


def test_ac8_a_rev_mismatch_in_the_free_path_keeps_the_link(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.case_session import CaseSession

    session = rig.open()
    run = rig.link_run(session)
    key = session.reasoning_run_id
    assert rig.draft(session, {"age": 71}).status_code == 200
    remove_run(rig, "absent", run)
    real = CaseSession._planned_update

    def planned_then_another_window_writes(self, *args, **kwargs):
        planned = real(self, *args, **kwargs)
        payload = rig.read_file()
        payload["rev"] += 1
        rig.write_file(payload)
        return planned

    monkeypatch.setattr(CaseSession, "_planned_update", planned_then_another_window_writes)
    response = rig.update(session)
    assert response.status_code == 409 and response.json()["detail"] == "this case changed in another window, reload"
    assert session.reasoning_run_id == key  # the link stayed
    assert session.typed["applied"] == []


def test_ac8_a_run_deleted_during_the_paid_call(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    session = rig.open()
    run = rig.link_run(session)
    assert rig.draft(session, {"age": 71}).status_code == 200

    class Deleting(CountingModel):
        def invoke(self, messages):
            result = super().invoke(messages)
            shutil.rmtree(run)
            return result

    monkeypatch.setattr("app.reasoning_service.llm_for_reasoning_run", lambda: (Deleting(), "replay"))
    body = rig.update(session).json()
    assert body["run_deleted"] is True and body["model_calls"] == 1 and CountingModel.calls == 1
    assert body["patch"] == {}  # the paid patch was dropped, not applied
    assert not run.exists() and session.reasoning_run_id is None
    assert session.patient_values["age"] == 71 and session.typed["value_drafts"] == {}


# --- AC13: a run key that cannot be resolved is never a free edit ------------------------------------
def test_ac13_a_malformed_key_at_phase_two_is_a_409_and_the_link_stays(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = rig.open()
    rig.link_run(session)
    assert rig.draft(session, {"age": 71}).status_code == 200

    class Malforming(CountingModel):
        def invoke(self, messages):
            result = super().invoke(messages)
            session._commit_session_change({"reasoning_run_id": "../../outside"}, bump=False)
            return result

    monkeypatch.setattr("app.reasoning_service.llm_for_reasoning_run", lambda: (Malforming(), "replay"))
    before = file_state(rig.values_file())
    response = rig.update(session)
    assert response.status_code == 409 and response.json()["detail"] == "run link can't be checked, retry"
    assert session.reasoning_run_id == "../../outside"
    assert file_state(rig.values_file()) == before and "age" not in session.patient_values


# --- AC9: deletes -------------------------------------------------------------------------------------
def test_ac9_recording_delete_keeps_the_other_recordings_files(rig: Rig) -> None:
    other = rig.add_recording("ecg_2026-11-03_0900")
    first = rig.open()
    second = rig.open(signal_id=other)
    assert rig.draft(first, {"age": 70}).status_code == 200
    assert rig.draft(second, {"age": 80}).status_code == 200
    assert len(rig.files()) == 2
    response = rig.client.delete(f"/api/patients/{PATIENT}/signals", params={"signal_id": SIGNAL})
    assert response.status_code == 200, response.text
    left = rig.files()
    assert len(left) == 1 and json.loads(left[0].read_text(encoding="utf-8"))["signal_id"] == other
    again = rig.draft(first, {"age": 71})  # the closed session cannot recreate it
    assert again.status_code == 409 and again.json()["detail"] == "session is closed"
    assert len(rig.files()) == 1


def test_ac9_patient_and_document_deletes_leave_no_values_file(rig: Rig) -> None:
    session = rig.open()
    assert rig.draft(session, {"age": 70}).status_code == 200
    folder = rig.values_file().parent
    docs = rig.client.post(
        f"/api/patients/{PATIENT}/documents",
        files=[("files", ("note.txt", b"Clinic note.", "text/plain"))],
    )
    assert docs.status_code == 200, docs.text
    link = next(item["link"] for item in docs.json()["documents"] if item["name"].startswith("note"))
    removed = rig.client.delete(f"/api/patients/{PATIENT}/documents", params={"link": link})
    assert removed.status_code == 200, removed.text
    assert rig.files() == [] and not folder.exists()  # one document delete drops the typed values

    again = rig.open(wait=True)
    assert rig.draft(again, {"age": 71}).status_code == 200
    assert len(rig.files()) == 1
    assert rig.client.delete(f"/api/patients/{PATIENT}/signals", params={"signal_id": SIGNAL}).status_code == 200
    assert rig.files() == []
    assert rig.client.delete(f"/api/patients/{PATIENT}").status_code == 200
    assert rig.files() == []


def test_ac9_a_racing_commit_does_not_recreate_the_folder(rig: Rig) -> None:
    from app.case_session_records import close_session_record

    session = rig.open()
    assert rig.draft(session, {"age": 70}).status_code == 200
    folder = rig.values_file().parent
    rig.client.delete(f"/api/patients/{PATIENT}/signals", params={"signal_id": SIGNAL})
    assert not rig.files()
    close_session_record(session)
    response = rig.draft(session, {"age": 71})
    assert response.status_code == 409 and response.json()["detail"] == "session is closed"
    assert rig.files() == []  # neither the file nor a new session folder came back
    assert not [child for child in folder.iterdir() if child.name.startswith("patient_values-")]


def test_ac9_a_tmp_leftover_does_not_keep_the_patient_folder_and_the_sweep_removes_it(rig: Rig) -> None:
    from app.case_session_records import close_session_record, drop_closed_session_tree
    from app.startup_sweep import sweep_on_startup

    import ecgpipeline.paths as paths

    rig.monkeypatch.setattr(paths, "UPLOADED_ROOT", rig.uploaded)  # the sweep reads this registry
    assert rig.client.get("/api/patients").status_code == 200  # the patient is in the registry
    session = rig.open()
    folder = session.record_dir.parent
    leftover = folder / "patient_values-aaaaaaaa-bbbbbbbb.json.123.abcdef.tmp"
    leftover.write_text("{", encoding="utf-8")
    close_session_record(session)
    drop_closed_session_tree(session)
    assert not folder.exists()  # only a *.tmp was left, so the folder goes

    second = rig.open()
    assert rig.draft(second, {"age": 70}).status_code == 200
    folder = rig.values_file().parent
    leftover = folder / "patient_values-aaaaaaaa-bbbbbbbb.json.123.abcdef.tmp"
    leftover.write_text("{", encoding="utf-8")
    sweep_on_startup()
    assert not leftover.exists()
    assert rig.values_file().is_file()  # the values file itself keeps the patient folder


# --- AC10: the override flag ---------------------------------------------------------------------------
def test_ac10_a_typed_value_equal_to_the_accepted_pick_is_not_an_override(rig: Rig) -> None:
    from mapping.review import accept_review, publish_review
    from tests.mapping.test_sta325_review import _merged_conflict

    session = rig.open()
    rig.link_run(session)
    merged, documents, nodes = _merged_conflict(status="escalated")
    publish_review(PATIENT, merged, nodes, documents, scope_id="sta428")
    digest = merged.candidate_set_hashes["has_diabetes"]
    accepted = accept_review(
        PATIENT,
        [{"kind": "node", "node_name": "has_diabetes", "value": True, "unknown": False, "candidate_set_hash": digest}],
        scope_id="sta428",
    )
    assert accepted.get("accepted") is True, accepted

    type_and_update(rig, session, {"has_diabetes": True})  # typed value EQUAL to the accepted pick
    review = rig.client.get(f"/api/case-sessions/{session.id}/mapping-review").json()
    rows = [
        row
        for section in ("escalated", "decided", "resolved", "picks", "draft")
        for row in review.get(section, [])
        if row.get("node_name") == "has_diabetes"
    ]
    assert rows and not any("typed_override" in row for row in rows), rows
    field = rig.store(session)["values"]["has_diabetes"]
    assert field["value"] is True and "overrides_pick" not in field
    assert "typed_override" not in json.dumps(review)


def test_ac10_a_typed_value_over_an_accepted_pick_is_flagged_on_read(rig: Rig) -> None:
    from mapping.review import accept_review, publish_review
    from tests.mapping.test_sta325_review import _merged_conflict

    session = rig.open()
    rig.link_run(session)
    merged, documents, nodes = _merged_conflict(status="escalated")
    publish_review(PATIENT, merged, nodes, documents, scope_id="sta428")
    digest = merged.candidate_set_hashes["has_diabetes"]
    accepted = accept_review(
        PATIENT,
        [{"kind": "node", "node_name": "has_diabetes", "value": True, "unknown": False, "candidate_set_hash": digest}],
        scope_id="sta428",
    )
    assert accepted.get("accepted") is True, accepted
    review_before = rig.client.get(f"/api/case-sessions/{session.id}/mapping-review").json()
    assert "typed_override" not in json.dumps(review_before)
    assert all(row["overrides_pick"] is None for row in rig.values(session).json()["fields"])

    type_and_update(rig, session, {"has_diabetes": False})  # the clinician types the opposite
    review = rig.client.get(f"/api/case-sessions/{session.id}/mapping-review").json()
    flagged = [
        row
        for section in ("escalated", "decided", "resolved", "picks", "draft")
        for row in review.get(section, [])
        if row.get("node_name") == "has_diabetes"
    ]
    assert flagged and all(row["typed_override"] == {"value": True} for row in flagged)
    field = rig.store(session)["values"]["has_diabetes"]
    assert field["value"] is False and field["overrides_pick"] == {"value": True}
    # nothing about the pick was stored; the flag is computed on read
    assert "overrides_pick" not in json.dumps(rig.read_file()) and "typed_override" not in json.dumps(rig.read_file())


# --- AC11: the dirty store ------------------------------------------------------------------------------
def test_ac11_get_never_waits_or_409s_while_another_process_holds_the_lock(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import app_lock

    session, _body = dirty_session(rig, monkeypatch)
    before = file_state(rig.values_file())
    proc = hold_app_lock_in_another_process(app_lock.app_lock_path())
    try:
        started = time.monotonic()
        response = rig.values(session)
        elapsed = time.monotonic() - started
    finally:
        proc.kill()
        proc.wait()
    assert response.status_code == 200 and response.json()["unsaved"] is True
    assert elapsed < 1.0
    assert file_state(rig.values_file()) == before  # no write
    healed = rig.values(session)  # the lock is free now
    assert healed.status_code == 200 and healed.json()["unsaved"] is False
    assert rig.read_file()["values"]["age"]["value"] == 71 and rig.read_file()["value_drafts"] == {}


def test_ac11_the_dirty_get_tries_the_app_lock_with_zero_wait_before_the_session_lock(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import app_lock

    session, _body = dirty_session(rig, monkeypatch)
    calls: list[tuple[Any, bool]] = []
    real = app_lock.app_mutation_lock

    def spy(*args, **kwargs):
        calls.append((kwargs.get("timeout"), app_lock.holds_kind("session")))
        return real(*args, **kwargs)

    monkeypatch.setattr(app_lock, "app_mutation_lock", spy)
    assert rig.values(session).json()["unsaved"] is False
    assert calls and calls[0] == (0, False)


def test_ac11_no_temp_file_stays_after_a_failed_run_write_or_replace(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = rig.open()
    rig.link_run(session)
    assert rig.draft(session, {"age": 71}).status_code == 200

    def boom(*_args, **_kwargs):
        raise RuntimeError("run write failed")

    monkeypatch.setattr("reasoning.live_rerun.close_touched_undetermined", boom)
    before = file_state(rig.values_file())
    with pytest.raises(RuntimeError, match="run write failed"):
        rig.update(session)
    no_temp_files(rig)
    assert file_state(rig.values_file()) == before and session.typed["applied"] == []


def test_ac11_the_values_file_is_only_replaced_through_atomic_io() -> None:
    import re

    from app import typed_values

    root = Path(__file__).resolve().parents[2] / "src"
    raw = re.compile(r"os\.replace\(|os\.rename\(|\.rename\(|shutil\.move\(")
    for name in ("app/typed_values.py", "app/case_session.py", "app/case_session_records.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert not raw.search(text), name
    source = Path(typed_values.__file__).read_text(encoding="utf-8")
    assert "atomic_io.replace_file(tmp, dest)" in source


# --- AC12: a rev mismatch while dirty -------------------------------------------------------------------
def another_window(rig: Rig, **changes: Any) -> dict[str, Any]:
    payload = rig.read_file()
    payload["rev"] += 1
    for key, value in changes.items():
        payload[key] = value
    rig.write_file(payload)
    return payload


def test_ac12_a_mismatch_while_dirty_refuses_keeps_memory_and_merges_on_get(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _ = dirty_session(rig, monkeypatch)
    rev_before = rig.read_file()["rev"]
    other = another_window(
        rig, values={"chest_pain": {"value": True, "label": "Chest Pain", "edit_id": "other-1"}},
        applied=[{"edit_id": "other-1", "kind": "value", "name": "chest_pain", "label": "Chest Pain", "value": True}],
    )
    held = typed_of(session)
    calls = CountingModel.calls
    warning = (
        "Another window changed this case while your last Update was still unsaved. "
        "Your applied values are kept in this window. Reload this page to save them, then try again."
    )
    drafted = rig.draft(session, {"age": 90})
    assert drafted.status_code == 409 and drafted.json()["detail"] == warning
    assert typed_of(session) == held  # no reload
    updated = rig.update(session)
    assert updated.status_code == 409 and updated.json()["detail"] == warning
    assert CountingModel.calls == calls  # refused before any model call

    shown = rig.store(session)  # reloading the page: GET merges by edit id
    assert shown["unsaved"] is False
    merged = rig.read_file()
    assert merged["rev"] == other["rev"] + 1 == rev_before + 2
    assert set(merged["values"]) == {"age", "chest_pain"}  # the other window's value is kept
    assert [item["value"] for item in merged["applied"] if item["name"] == "age"] == [71]
    assert merged["value_drafts"] == {}  # the applied drafts are not paid for again
    assert session.patient_values["chest_pain"] is True and session.patient_values["age"] == 71
    assert rig.update(session).json()["model_calls"] == 0 and CountingModel.calls == calls


def test_ac12_the_same_field_in_both_windows_keeps_the_later_write(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other window typed ``age``, a field this window had never typed before its own edit."""
    session, _ = dirty_session(rig, monkeypatch)
    mine = session.typed["applied"][-1]["edit_id"]
    other = another_window(
        rig,
        values={"age": {"value": 72, "label": "Age", "edit_id": "other-72"}},
        value_drafts={},
        applied=[{"edit_id": "other-72", "kind": "value", "name": "age", "label": "Age", "value": 72}],
    )
    calls = CountingModel.calls
    shown = rig.store(session)
    merged = rig.read_file()
    assert merged["values"]["age"]["value"] == 72 and merged["rev"] == other["rev"] + 1
    assert [(item["edit_id"], item["value"]) for item in merged["applied"]] == [(mine, 71), ("other-72", 72)]
    assert any("Age" in text and "72" in text and "71" in text for text in shown["warnings"])
    assert session.patient_values["age"] == 72
    assert age_in_math(rig.evaluation(session)) == 72
    assert rig.update(session).json()["model_calls"] == 0 and CountingModel.calls == calls


def test_ac12_the_same_lab_in_both_windows_keeps_the_later_write(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _ = dirty_session(rig, monkeypatch, values={}, labs=[LAB])
    mine = [item for item in session.typed["applied"] if item["kind"] == "lab"][0]["edit_id"]
    theirs = dict(LAB, value=99, edit_id="other-lab", provenance="clinician")
    another_window(
        rig,
        labs=[theirs],
        value_drafts={},
        lab_drafts=[],
        applied=[{"edit_id": "other-lab", "kind": "lab", "name": "troponin", "label": "troponin", "value": 99}],
    )
    calls = CountingModel.calls
    shown = rig.store(session)
    merged = rig.read_file()
    assert [row["edit_id"] for row in merged["labs"]] == ["other-lab"]  # the later lab was kept
    assert [item["edit_id"] for item in merged["applied"]] == [mine, "other-lab"]
    assert any("troponin" in text for text in shown["warnings"])
    assert merged["lab_drafts"] == [] and not any(k in merged["values"] for k in ("troponin_above_99th_percentile_url",))
    assert rig.update(session).json()["model_calls"] == 0 and CountingModel.calls == calls


def test_ac12_a_field_the_other_window_did_not_touch_is_this_windows_to_set(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seen id equals disk id (or neither side has one): not touched, so this window's edit is applied."""
    session = rig.open()
    rig.link_run(session)
    type_and_update(rig, session, {"age": 70})  # saved: both windows know edit X for age
    assert rig.draft(session, {"age": 71}).status_code == 200
    real = fail_replace(monkeypatch)
    assert rig.update(session).json()["saved"] is False
    monkeypatch.setattr("app.typed_values.replace", real)
    another_window(rig, values={**rig.read_file()["values"], "chest_pain": {"value": False, "label": "Chest Pain", "edit_id": "o"}})
    rig.values(session)
    merged = rig.read_file()
    assert merged["values"]["age"]["value"] == 71 and merged["values"]["chest_pain"]["value"] is False
    assert [item["value"] for item in merged["applied"]] == [70, 71]


# --- D13 and file identity -------------------------------------------------------------------------------
def test_a_stopped_session_refuses_drafts(rig: Rig) -> None:
    session = rig.open()
    session.stop()
    for response in (rig.draft(session, {"age": 70}),):
        assert response.status_code == 409 and response.json()["detail"] == "session is closed"
    assert rig.files() == []


def test_the_file_name_and_content_identify_the_case(rig: Rig) -> None:
    import re

    from app.typed_values import normalize_kb_path

    session = rig.open()
    assert rig.draft(session, {"age": 70}).status_code == 200
    path = rig.values_file()
    assert re.fullmatch(r"patient_values-[0-9a-f]{8}-[0-9a-f]{8}\.json", path.name)
    assert ":" not in str(path.name) and len(str(path)) < 240
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == 1 and payload["patient_id"] == PATIENT
    assert payload["signal_id"] == SIGNAL and payload["kb_path"] == GRAPH_PATH
    assert path.read_text(encoding="utf-8").endswith("\n")
    spellings = ["demo/Graph.graphml", "demo\\Graph.graphml", "./demo//Graph.graphml", str(rig.graphs / GRAPH_PATH)]
    assert {normalize_kb_path(item, rig.graphs) for item in spellings} == {os.path.normcase("demo/Graph.graphml").replace("\\", "/")}
    for spelling in spellings[1:3]:
        assert rig.open(wait=False, graph_path=spelling).id == session.id  # one session, one file
    assert len(rig.files()) == 1


def test_a_corrupt_unknown_or_bom_file_is_handled_cleanly(rig: Rig) -> None:
    session = rig.open()
    assert rig.draft(session, {"age": 70}).status_code == 200
    path = rig.values_file()
    good = rig.read_file()
    path.write_text(json.dumps({**good, "schema": 99}), encoding="utf-8")
    rig.restart()
    fresh = rig.open()  # an unknown schema is a clean miss
    assert fresh.typed["value_drafts"] == {} and fresh.typed["rev"] == 0
    assert rig.draft(fresh, {"age": 71}).status_code == 200  # the next write replaces it
    assert rig.read_file()["schema"] == 1 and rig.read_file()["rev"] == 1
    path.write_text("{not json", encoding="utf-8")
    rig.restart()
    assert rig.open().typed["rev"] == 0
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(good).encode("utf-8"))  # utf-8-sig
    rig.restart()
    assert rig.open().typed["value_drafts"]["age"]["value"] == 70


def test_values_for_nodes_no_longer_in_the_kb_are_ignored_and_dropped_on_the_next_write(rig: Rig) -> None:
    session = rig.open()
    assert rig.draft(session, {"age": 70}).status_code == 200
    payload = rig.read_file()
    payload["values"]["gone_node"] = {"value": 1, "label": "Gone", "edit_id": "x"}
    payload["value_drafts"]["gone_node"] = {"value": 2, "draft_id": "y"}
    rig.write_file(payload)
    rig.restart()
    again = rig.open()
    assert "gone_node" not in again.patient_values and "gone_node" not in again.typed["values"]
    assert rig.draft(again, {"age": 71}).status_code == 200
    assert "gone_node" not in json.dumps(rig.read_file())


# --- AC14: scans -----------------------------------------------------------------------------------------
def test_ac14_nothing_writes_the_values_file_outside_the_choke_point() -> None:
    import ast

    root = Path(__file__).resolve().parents[2] / "src"
    allowed = {"_commit_session_change", "_typed_prepare"}
    offenders: list[str] = []
    for path in sorted(root.rglob("*.py")):
        if path.name == "typed_values.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(function):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"write_tmp", "replace", "file_payload"}
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "typed_values"
                    and function.name not in allowed
                ):
                    offenders.append(f"{path.relative_to(root)}:{node.lineno} in {function.name}")
    assert offenders == []
    text = "\n".join(p.read_text(encoding="utf-8") for p in root.rglob("*.py") if p.name != "typed_values.py")
    assert text.count("patient_values-") <= 3  # the name is built in one place, mentioned in a few docs


def test_ac14_the_reasoning_cache_is_untouched_by_typed_values(rig: Rig) -> None:
    from app import reasoning_cache

    cache = rig.tmp / "cache-probe"
    rig.monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", cache)
    session = rig.open()
    rig.link_run(session)
    key = reasoning_cache.run_key_from_graph_path(session.graph_path)
    assert rig.draft(session, {"age": 71}).status_code == 200
    rig.restart()
    again = rig.open()
    assert reasoning_cache.run_key_from_graph_path(again.graph_path) == key  # typed values are not in the key
    after = sorted(p.name for p in cache.rglob("*")) if cache.exists() else []
    assert not [name for name in after if "patient_values" in name]  # no key, version or sidecar there


def test_the_temp_file_is_fsynced_before_the_replace(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    """``replace_text`` does not fsync, so the typed write has its own temp-file code."""
    from app import typed_values

    order: list[str] = []
    real_fsync, real_replace = os.fsync, typed_values.replace
    monkeypatch.setattr("os.fsync", lambda fd: (order.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr("app.typed_values.replace", lambda tmp, dest: (order.append("replace"), real_replace(tmp, dest))[1])
    session = rig.open()
    assert rig.draft(session, {"age": 70}).status_code == 200
    assert "fsync" in order and order.index("fsync") < order.index("replace")
    assert rig.values_file().name.startswith("patient_values-") and ".tmp" not in rig.values_file().name


def test_ac12_update_phase_one_refuses_a_mismatch_before_any_model_call(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A draft typed during the paid call is still pending when the store goes dirty."""
    session = rig.open()
    rig.link_run(session)
    assert rig.draft(session, {"age": 71}).status_code == 200

    class TypesDuringTheCall(CountingModel):
        def invoke(self, messages):
            result = super().invoke(messages)
            session.save_patient_draft({"chest_pain": True})  # written to disk, rev + 1
            fail_replace(monkeypatch)  # and now the file cannot be replaced
            return result

    monkeypatch.setattr("app.reasoning_service.llm_for_reasoning_run", lambda: (TypesDuringTheCall(), "replay"))
    body = rig.update(session).json()
    assert body["saved"] is False and "chest_pain" in session.typed["value_drafts"]
    another_window(rig)  # another window wrote: rev + 1
    calls = CountingModel.calls
    refused = rig.update(session)
    assert refused.status_code == 409 and refused.json()["detail"].startswith("Another window changed this case")
    assert CountingModel.calls == calls  # phase 1 refused before the model was called
