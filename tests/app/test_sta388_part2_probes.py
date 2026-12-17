"""Production-wiring probes for the report update, the batch delete, and the Windows unlock."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

from app.case_session import _SESSIONS
from tests.app.test_sta388_part2_update import _ready, _touching, _tree
from tests.reasoning.test_sta369_blockers import ReplayModel, _ledger_rows


# P1. Production stores a run KEY (request_run -> attach_reasoning_run(None, run_id=started["id"])),
# not an absolute folder. Update must resolve it under REASONING_RUNS_ROOT.
def test_p1_update_with_production_run_key(tmp_path, monkeypatch):
    import shutil
    from app.reasoning_service import _run_key_from_dir
    from reasoning.paths import REASONING_RUNS_ROOT

    session, state = _ready(tmp_path, monkeypatch)
    _touching(session)
    state.persist(label="probe")
    # move the seeded run into the real layout under REASONING_RUNS_ROOT
    import reasoning.paths as rp
    dest = rp.REASONING_RUNS_ROOT / "kb" / "uploaded" / "Demo_patient_E" / "ecg_2026-11-02_1144-run-abc" / "V9"
    dest.parent.mkdir(parents=True)
    shutil.copytree(state.run_dir, dest)
    key = _run_key_from_dir(dest)
    assert not Path(key).is_absolute()
    session.reasoning_run_id = key  # what request_run stores
    try:
        result = session.update_report(ReplayModel())
        assert result["ran"] is True
        assert len(_ledger_rows(dest)) == 1
    finally:
        _SESSIONS.pop(session.id, None)


# P2. Production sessions have evaluate_fn=None. Update must recompute math on the drafted values
# (master: apply_patient_edit(rerun=True) -> _refresh_math -> evaluate_signal_against_graph).
def test_p2_production_math_runs_with_new_values(tmp_path, monkeypatch):
    session, state = _ready(tmp_path, monkeypatch)
    session.evaluate_fn = None
    seen = []

    def fake_eval(**kwargs):
        seen.append(dict(kwargs.get("patient_values") or {}))
        return {"signal": {}, "rules": {"visualization": []}, "ranking": []}

    monkeypatch.setattr("app.signal_service.evaluate_signal_against_graph", fake_eval)
    try:
        try:
            session.update_report(ReplayModel())
        except Exception:
            pass
        assert seen, "update never re-ran math in the production (evaluate_fn=None) path"
        assert any(str(v.get("age")) == "71" for v in seen)
    finally:
        _SESSIONS.pop(session.id, None)


# P2b. With an evaluate_fn, the planned math must see the drafted values, not the old ones.
def test_p2b_planned_math_sees_drafted_values(tmp_path, monkeypatch):
    session, state = _ready(tmp_path, monkeypatch)
    seen = []

    def evaluate(current):
        seen.append(current.patient_values.get("age"))
        return {"candidates": list((current.case or {}).get("candidates") or [])}

    session.evaluate_fn = evaluate
    try:
        session.update_report(ReplayModel())
        assert seen and str(seen[0]) == "71", seen
    finally:
        _SESSIONS.pop(session.id, None)


# P3. AC4: a _refresh_math started before phase 2 and finishing after it must not overwrite the
# committed case with math from the old values (D8: commit with expect, recompute once).
def test_p3_refresh_started_during_call_does_not_overwrite(tmp_path, monkeypatch):
    session, state = _ready(tmp_path, monkeypatch)
    gate = threading.Event()
    started = threading.Event()

    def evaluate(current):
        case = dict(current.case or {})
        case["age_seen"] = current.patient_values.get("age")
        if threading.current_thread().name == "refresher":
            started.set()
            gate.wait(10)
        return case

    session.evaluate_fn = evaluate
    holder = {}

    class During(ReplayModel):
        def invoke(self, messages):
            t = threading.Thread(target=session._refresh_math, name="refresher")
            holder["t"] = t
            t.start()
            started.wait(5)
            return super().invoke(messages)

    try:
        session.update_report(During())
        gate.set()
        holder["t"].join(10)
        assert str(session.patient_values.get("age")) == "71"
        assert str((session.case or {}).get("age_seen")) == "71", (
            "refresh computed from the old values overwrote the committed case",
            (session.case or {}).get("age_seen"),
        )
    finally:
        gate.set()
        _SESSIONS.pop(session.id, None)


# P4. A refused second update must not clear the first update's flag, and must not call the model.
def test_p4_refused_update_keeps_the_in_progress_flag(tmp_path, monkeypatch):
    session, state = _ready(tmp_path, monkeypatch)
    _touching(session)
    observed = {}
    calls = {"n": 0}

    class Second(ReplayModel):
        def invoke(self, messages):
            calls["n"] += 1
            return super().invoke(messages)

    class During(ReplayModel):
        def invoke(self, messages):
            calls["n"] += 1
            with pytest.raises(HTTPException) as caught:
                session.update_report(Second())
            observed["detail"] = caught.value.detail
            observed["flag_after_refusal"] = session._update_in_progress
            return super().invoke(messages)

    try:
        session.update_report(During())
        assert observed["detail"] == "update in progress"
        assert observed["flag_after_refusal"] is True, "the refused update cleared the running update's flag"
        assert calls["n"] == 1
    finally:
        _SESSIONS.pop(session.id, None)


# P5. D9/AC3: submit checks on the CANDIDATE fail -> 422 and the run stores byte-identical.
def test_p5_candidate_submit_failure_leaves_run_identical(tmp_path, monkeypatch):
    from reasoning.checks import CheckIssue

    session, state = _ready(tmp_path, monkeypatch)
    _touching(session)
    before = _tree(state.run_dir)
    before = {k: v for k, v in before.items() if k != "cost.jsonl"}

    def blocking(**_kwargs):
        return [CheckIssue("rows", "type_4b_mi is still open", field="ledger")], {}, {}

    monkeypatch.setattr("reasoning.report_tools.submit_check_issues", blocking)
    try:
        with pytest.raises(HTTPException) as failed:
            session.update_report(ReplayModel())
        assert failed.value.status_code == 422
        from reasoning.run_state import LEDGER_STORE, LEDGER_ROWS_KEY
        mem = (state.read().payload(LEDGER_STORE) or {}).get(LEDGER_ROWS_KEY) or {}
        assert mem["type_4b_mi"].get("reason") is None, ("in-memory run ledger was closed by a refused update", mem["type_4b_mi"])
        after = {k: v for k, v in _tree(state.run_dir).items() if k != "cost.jsonl"}
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        assert not changed, changed
    finally:
        _SESSIONS.pop(session.id, None)


# P5b. A candidate failure whose text lacks "open"/"error" must still not return 200.
def test_p5b_candidate_submit_failure_is_never_200(tmp_path, monkeypatch):
    from reasoning.checks import CheckIssue
    from reasoning.report_fallback import report_is_submitted
    from reasoning.run_state import REPORT_STORE

    session, state = _ready(tmp_path, monkeypatch)
    _touching(session)

    def blocking(**_kwargs):
        return [CheckIssue("report", "Findings cite E9, which is not in the evidence store", field="report")], {}, {}

    monkeypatch.setattr("reasoning.report_tools.submit_check_issues", blocking)
    try:
        with pytest.raises(HTTPException) as failed:
            session.update_report(ReplayModel())
        assert failed.value.status_code == 422
    finally:
        _SESSIONS.pop(session.id, None)


# P6. AC8: a {name} delete with a running {name}-run-* child returns 409 and the WHOLE tree stays.
def test_p6_name_delete_with_running_sibling_keeps_everything(tmp_path, monkeypatch):
    from tests.app.test_sta388_part2_locks import _isolate, _running_pid
    from app.reasoning_cache import delete_reasoning_run_dirs
    from app.tree_delete import TreeBusy
    import reasoning.paths as rp

    _isolate(monkeypatch, tmp_path)
    root = rp.REASONING_RUNS_ROOT
    done = root / "kb" / "uploaded" / "p" / "ecg1"
    done.mkdir(parents=True)
    (done / "report.txt").write_text("keep", encoding="utf-8")
    from graph_building.continuation import write_continuation
    write_continuation(done, status="done", agent_name="V10", note="t")
    running = root / "kb" / "uploaded" / "p" / "ecg1-run-xyz"
    running.mkdir(parents=True)
    _running_pid(running)
    with pytest.raises(TreeBusy):
        delete_reasoning_run_dirs("uploaded:p/ecg1")
    assert (done / "report.txt").is_file(), "the finished {name} folder was deleted before the 409"
    assert running.is_dir()


# P7. Windows unlock: msvcrt.locking(LK_UNLCK) must unlock byte 0, where the lock was taken.
def test_p7_windows_unlock_offset(tmp_path, monkeypatch):
    import types
    import ecgpipeline.store_writer as sw

    calls = []
    fake = types.SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0)

    def locking(fd, mode, nbytes):
        calls.append((mode, os.lseek(fd, 0, os.SEEK_CUR), nbytes))

    fake.locking = locking
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    fake_os = types.SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if not k.startswith("__")})
    fake_os.name = "nt"
    monkeypatch.setattr(sw, "os", fake_os)
    with sw.blocking_file_lock(tmp_path / ".app_mutation.lock", timeout=1, identify=True):
        pass
    lock = [c for c in calls if c[0] == 2]
    unlock = [c for c in calls if c[0] == 0]
    assert lock and unlock
    assert unlock[0][1] == lock[0][1] == 0, calls
