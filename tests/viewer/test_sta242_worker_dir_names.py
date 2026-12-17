"""STA-242: worker files must use names Windows accepts. No real provider calls.

The context-tabs worker ids are ``context_tabs_patient:patient_context`` and
``context_tabs_signal:signal_context`` (V7 ids are ``{kind}:{item}``). Windows
refuses ``:`` in a directory name, so the first worker event failed and the
Context stage ended in error with 0 tabs.
"""

from __future__ import annotations

import pathlib
from pathlib import Path, PureWindowsPath

import pytest

from app.case_session import CaseSession, clear_case_sessions, start_case_session
from app.context_tabs_cache import clear_memory
from ecgpipeline.worker_threads import (
    load_worker_thread,
    list_resumable_worker_ids,
    save_worker_thread,
    thread_path,
    worker_dir_name,
    worker_id_from_dir_name,
)
from langchain_core.messages import AIMessage, HumanMessage
from reasoning.context_tabs import IdleContextTabsModel, builtin_context_tabs_fn
from reasoning.worker_log import (
    load_worker_events,
    rebuild_worker_index,
    record_worker_event,
    worker_dir,
)

WINDOWS_RESERVED = set('<>:"/\\|?*')


def _windows_rejects(path: Path) -> bool:
    parts = PureWindowsPath(str(path)).parts
    tail = parts[1:] if parts and parts[0].endswith(("\\", "/")) else parts
    return any(ch in WINDOWS_RESERVED or ord(ch) < 32 for part in tail for ch in part)


@pytest.fixture
def windows_names(monkeypatch: pytest.MonkeyPatch):
    """Make ``Path.mkdir`` refuse names that Windows refuses (WinError 123)."""
    original = pathlib.Path.mkdir

    def mkdir(self, *args, **kwargs):
        if _windows_rejects(Path(self)):
            raise OSError(22, "The filename, directory name, or volume label syntax is incorrect", str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "mkdir", mkdir)


@pytest.fixture(autouse=True)
def _reset_sessions():
    clear_case_sessions()
    clear_memory()
    yield
    clear_case_sessions()
    clear_memory()


@pytest.mark.parametrize(
    "worker_id",
    [
        "context_tabs_patient:patient_context",
        "context_tabs_signal:signal_context",
        "tree:Acute_MI",
        "qualifier:q1",
        "plain_diagnosis",
        "odd%name:with|bars?",
    ],
)
def test_worker_dir_name_is_windows_safe_and_round_trips(worker_id: str):
    name = worker_dir_name(worker_id)
    assert not any(ch in WINDOWS_RESERVED for ch in name)
    assert worker_id_from_dir_name(name) == worker_id


def test_plain_ids_keep_their_directory_name():
    assert worker_dir_name("Acute_Myocardial_Infarction") == "Acute_Myocardial_Infarction"


def test_worker_files_round_trip_under_windows_names(tmp_path: Path, windows_names):
    run = tmp_path / "run"
    wid = "context_tabs_patient:patient_context"
    record_worker_event(run, wid, "started", {"item": "patient_context"})
    save_worker_thread(run, wid, [HumanMessage(content="q"), AIMessage(content="a")])
    assert [e["kind"] for e in load_worker_events(run, wid)] == ["started"]
    assert len(load_worker_thread(run, wid)) == 2
    assert ":" not in worker_dir(run, wid).name
    assert ":" not in thread_path(run, wid).parent.name
    assert list_resumable_worker_ids(run) == [wid]
    ids = [row.get("id") for row in rebuild_worker_index(run).get("workers") or []]
    assert ids == [wid]


def test_legacy_colon_directory_is_still_read(tmp_path: Path):
    """Runs written on Linux/macOS before the fix keep the raw id as the thread folder."""
    run = tmp_path / "run"
    wid = "tree:Acute_MI"
    legacy = run / "workers" / wid
    legacy.mkdir(parents=True)
    assert worker_dir(run, wid) == legacy
    # Events are not a file of that folder: they are the worker's step record.
    record_worker_event(run, wid, "started", {"diagnosis": "Acute_MI"})
    assert [e["kind"] for e in load_worker_events(run, wid)] == ["started"]
    assert not list(run.rglob("events.jsonl"))


def _meta(_session: CaseSession) -> dict:
    return {"sampling_rate": 100, "n_samples": 200, "lead_order": ["II"]}


def test_context_stage_finishes_under_windows_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, windows_names
):
    monkeypatch.setattr("reasoning.context_tabs._llm_for_builtin", lambda: IdleContextTabsModel())
    session = start_case_session(
        patient_id="p1",
        signal_id="uploaded:demo/case",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        evaluate_fn=lambda _s: {"candidates": []},
        assign_fn=lambda _s: {"assignments": []},
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 200}]),
        context_tabs_fn=builtin_context_tabs_fn,
        context_cache_root=tmp_path / "ctx-cache",
        patient_records={"labs": [], "meds": [], "visits": []},
        synchronous=True,
    )
    context = session.stages["context"]
    assert context["state"] == "done", context.get("detail")
    assert not (context.get("detail") or {}).get("error")


def test_load_patient_records_failure_surfaces_context_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def _boom(*_args, **_kwargs):
        raise ValueError("SECRET PATIENT CHART TEXT")

    monkeypatch.setattr("app.patient_assignment.get_patient_records", _boom)
    session = start_case_session(
        patient_id="p-secret",
        signal_id="uploaded:demo/case",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        evaluate_fn=lambda _s: {"candidates": []},
        assign_fn=lambda _s: {"assignments": []},
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 200}]),
        context_tabs_fn=builtin_context_tabs_fn,
        context_cache_root=tmp_path / "ctx-cache",
        synchronous=True,
    )
    context = session.stages["context"]
    assert context["state"] == "error"
    error = str((context.get("detail") or {}).get("error") or "")
    assert "SECRET PATIENT CHART TEXT" not in error
    assert "p-secret" in error
    assert "uploaded:demo/case" in error
    assert "tiny.graphml" in error
