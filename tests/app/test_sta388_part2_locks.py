"""STA-388 part 2: the app lock and deletes, through the real wiring."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi import HTTPException

from app.app_lock import (
    BACKGROUND_LOCK_TIMEOUT_S,
    USER_LOCK_TIMEOUT_S,
    LockOrderError,
    TrackedLock,
    app_lock_depth,
    app_lock_held,
    app_mutation_lock,
    clear_sensitive_events,
    sensitive_events,
    set_lock_test_mode,
    user_app_lock,
)
from app.tree_delete import RUN_BUSY_DETAIL, TreeBusy, write_delete_marker


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    import ecgpipeline.paths as paths

    generated = tmp_path / "generated"
    generated.mkdir()
    uploaded = tmp_path / "uploaded"
    uploaded.mkdir()
    runs = generated / "reasoning_runs"
    runs.mkdir()
    monkeypatch.setattr(paths, "GENERATED_ROOT", generated)
    monkeypatch.setattr(paths, "UPLOADED_ROOT", uploaded)
    monkeypatch.setenv("GENERATED_ROOT", str(generated))
    monkeypatch.setenv("UPLOADED_SIGNAL_ROOT", str(uploaded))
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", generated / "reasoning_cache")
    return generated


def _running_pid(folder: Path) -> None:
    from graph_building.continuation import write_continuation

    write_continuation(folder, status="running", agent_name="V10", note="test")
    at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (folder / "reasoning.pid").write_text(
        json.dumps({"pid": os.getpid(), "at": at}),
        encoding="utf-8",
    )


def _hold_app_lock(ready, release) -> None:
    with app_mutation_lock(timeout=30):
        ready.set()
        release.wait(15)


def _spawn_rename(uploaded: str, builtin: str, patient_id: str, name: str) -> None:
    from app.patients import rename_patient

    rename_patient(Path(builtin), Path(uploaded), patient_id, name)


def _spawn_add_document(uploaded: str, builtin: str, patient_id: str) -> None:
    from app.patients import add_patient_documents

    add_patient_documents(Path(builtin), Path(uploaded), patient_id, [("extra.txt", b"more\n")])


@pytest.fixture(autouse=True)
def _reset_lock_mode():
    set_lock_test_mode(False)
    clear_sensitive_events()
    yield
    set_lock_test_mode(False)
    clear_sensitive_events()
    from app import reasoning_service

    reasoning_service._RUNS.clear()


def test_user_call_returns_409_while_a_thread_holds_the_lock(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr("app.app_lock.USER_LOCK_TIMEOUT_S", 0.3)
    ready = threading.Event()
    release = threading.Event()
    holder = threading.Thread(target=_hold_app_lock, args=(ready, release))
    holder.start()
    assert ready.wait(2)
    caught: list[HTTPException] = []

    def caller() -> None:
        try:
            with user_app_lock():
                caught.append(HTTPException(status_code=200, detail="acquired"))
        except HTTPException as exc:
            caught.append(exc)

    worker = threading.Thread(target=caller)
    worker.start()
    worker.join(2)
    release.set()
    holder.join(2)
    assert not worker.is_alive()
    assert caught and caught[0].status_code == 409
    assert "busy, retry" in str(caught[0].detail)
    assert USER_LOCK_TIMEOUT_S == 10.0
    assert BACKGROUND_LOCK_TIMEOUT_S == 60.0


def test_user_call_returns_409_while_a_process_holds_the_lock(monkeypatch, tmp_path: Path) -> None:
    generated = _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr("app.app_lock.USER_LOCK_TIMEOUT_S", 0.3)
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    release = ctx.Event()
    proc = ctx.Process(target=_hold_app_lock, args=(ready, release))
    proc.start()
    try:
        assert ready.wait(8)
        with pytest.raises(HTTPException) as caught:
            with user_app_lock():
                pass
        assert caught.value.status_code == 409
        assert "busy, retry" in str(caught.value.detail)
        holder = (generated / ".app_mutation.lock").read_bytes()
        assert str(proc.pid).encode("ascii") in holder
    finally:
        release.set()
        proc.join(5)
        if proc.is_alive():
            proc.terminate()


def test_reentry_in_one_thread_does_not_block(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    with app_mutation_lock():
        assert app_lock_depth() == 1
        with app_mutation_lock():
            assert app_lock_depth() == 2
        assert app_lock_depth() == 1
    assert app_lock_depth() == 0


def test_session_lock_before_app_lock_raises_in_test_mode(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.case_session import CaseSession

    session = CaseSession(
        "p",
        "uploaded:p/ecg",
        "tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path / "uploaded",
    )
    set_lock_test_mode(True)
    with session._lock:
        with pytest.raises(LockOrderError):
            with user_app_lock():
                pass


def test_math_lock_under_the_app_lock_raises_and_the_probe_does_not(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    math = TrackedLock("math")
    set_lock_test_mode(True)
    with app_mutation_lock():
        assert math.locked() is False
        with pytest.raises(LockOrderError):
            math.acquire()
    assert math.locked() is False


def test_windows_first_byte_permission_error_keeps_waiting(monkeypatch, tmp_path: Path) -> None:
    import types

    from ecgpipeline.store_writer import LockTimeout, _blocking_lock_fd

    fake = types.ModuleType("msvcrt")
    fake.LK_NBLCK = 1
    fake.LK_UNLCK = 0
    fake.locking = lambda *args: None
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    monkeypatch.setattr("ecgpipeline.store_writer.os.name", "nt")

    def refuse(fd, data):
        del fd, data
        raise PermissionError("held")

    monkeypatch.setattr("ecgpipeline.store_writer.os.write", refuse)
    fd = os.open(str(tmp_path / "lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        with pytest.raises(LockTimeout):
            _blocking_lock_fd(fd, timeout=0.15)
    finally:
        os.close(fd)


def test_inline_executor_runs_without_the_app_lock(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app import reasoning_service
    from graph_building.continuation import write_continuation

    run_dir = tmp_path / "generated" / "reasoning_runs" / "kb" / "uploaded" / "p" / "ecg" / "V10"
    run_dir.mkdir(parents=True)
    write_continuation(run_dir, status="completed", agent_name="V10", note="done")
    (run_dir / "run_manifest.json").write_text("{}\n", encoding="utf-8")
    seen: dict[str, object] = {}

    def executor(*args, **kwargs):
        del args, kwargs
        seen["held"] = app_lock_held()
        seen["events"] = list(sensitive_events())

    monkeypatch.setattr(reasoning_service, "RUN_EXECUTOR", executor)
    monkeypatch.setattr(reasoning_service, "_case_is_empty", lambda _run: False)
    set_lock_test_mode(True)
    run_id = reasoning_service._run_key_from_dir(run_dir)
    result = reasoning_service.continue_reasoning_run(run_id)
    assert result["status"] == "running"
    assert seen["held"] is False
    assert seen["events"] == []


def test_background_timeout_takes_the_fallbacks(monkeypatch, tmp_path: Path) -> None:
    generated = _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr("app.app_lock.BACKGROUND_LOCK_TIMEOUT_S", 0.15)
    from app import reasoning_service
    from app.case_session import CaseSession
    from app.case_session_records import drop_closed_session_tree, start_session_record
    from app.patients import _load, ensure_registry
    from app.startup_sweep import sweep_on_startup
    from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME

    uploaded = tmp_path / "uploaded"
    patient = uploaded / "ward" / "ecg1"
    patient.mkdir(parents=True)
    (patient / SIGNAL_FILENAME).write_bytes(b"npy")
    (patient / LABEL_FILENAME).write_text("{}", encoding="utf-8")
    ready = threading.Event()
    release = threading.Event()
    holder = threading.Thread(target=_hold_app_lock, args=(ready, release))
    holder.start()
    assert ready.wait(2)
    try:
        seeded = ensure_registry(tmp_path / "builtin", uploaded)
        assert seeded["patients"] == []
        assert not (uploaded / "patients.json").is_file()
        run_dir = generated / "reasoning_runs" / "old"
        run_dir.mkdir()
        (run_dir / "keep.txt").write_text("stay", encoding="utf-8")
        monkeypatch.setattr(
            "symptom_detection.cache_input_versions.job_still_current",
            lambda _run_id: False,
        )
        assert reasoning_service._discard_stale_run_dir(run_dir, "old") is True
        assert (run_dir / "keep.txt").is_file()
        assert any((generated / "reasoning_runs" / ".deleting").glob("*.json"))
        session = CaseSession(
            "ward",
            "uploaded:ward/ecg1",
            "tiny.graphml",
            graph_root=tmp_path,
            signal_root=tmp_path,
            uploaded_root=uploaded,
        )
        release.set()
        holder.join(2)
        start_session_record(session)
        from app.case_session_records import close_session_record

        close_session_record(session)
        ready2 = threading.Event()
        release2 = threading.Event()
        holder2 = threading.Thread(target=_hold_app_lock, args=(ready2, release2))
        holder2.start()
        assert ready2.wait(2)
        drop_closed_session_tree(session)
        assert Path(session.record_dir).is_dir()
        sessions = generated / "case_sessions"
        assert any((sessions / ".deleting").glob("*.json"))
        sweep_on_startup()
        assert Path(session.record_dir).is_dir()
    finally:
        release.set()
        if "release2" in locals() and isinstance(locals().get("release2"), threading.Event):
            locals()["release2"].set()
        holder.join(2)


def test_running_child_refuses_name_and_kb_delete(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.cache_inputs import _clear_reasoning_runs
    from app.reasoning_cache import delete_reasoning_run_dirs
    from reasoning.paths import REASONING_RUNS_ROOT

    run = REASONING_RUNS_ROOT / "kb" / "uploaded" / "p" / "ecg1"
    run.mkdir(parents=True)
    _running_pid(run)
    (run / "report.txt").write_text("stay", encoding="utf-8")
    with pytest.raises(TreeBusy) as caught:
        delete_reasoning_run_dirs("uploaded:p/ecg1")
    assert caught.value.detail == RUN_BUSY_DETAIL
    assert (run / "report.txt").is_file()
    (REASONING_RUNS_ROOT / "kb" / "kb_hash.txt").write_text("hash1\n", encoding="utf-8")
    with pytest.raises(TreeBusy):
        _clear_reasoning_runs("hash1", "")
    assert (run / "report.txt").is_file()


def test_partial_rename_puts_every_target_back(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    import app.tree_delete as td
    from reasoning.paths import REASONING_RUNS_ROOT

    a = REASONING_RUNS_ROOT / "kb" / "uploaded" / "p" / "ecg1"
    b = REASONING_RUNS_ROOT / "kb" / "uploaded" / "p" / "ecg1-run-xyz"
    for folder in (a, b):
        folder.mkdir(parents=True)
        (folder / "report.txt").write_text("keep", encoding="utf-8")
    real = td._rename_to_trash
    calls = {"n": 0}

    def flaky(target, trash_root):
        calls["n"] += 1
        if calls["n"] == 2:
            raise PermissionError("file is open")
        return real(target, trash_root)

    monkeypatch.setattr(td, "_rename_to_trash", flaky)
    from app.reasoning_cache import delete_reasoning_run_dirs

    with pytest.raises(TreeBusy):
        delete_reasoning_run_dirs("uploaded:p/ecg1")
    assert (a / "report.txt").is_file()
    assert (b / "report.txt").is_file()
    assert not any((REASONING_RUNS_ROOT / ".trash").glob("*")) if (REASONING_RUNS_ROOT / ".trash").exists() else True


def test_failed_put_back_restores_the_rest_and_marks_them(monkeypatch, tmp_path: Path, caplog) -> None:
    import logging

    _isolate(monkeypatch, tmp_path)
    import app.tree_delete as td
    from reasoning.paths import REASONING_RUNS_ROOT

    root = REASONING_RUNS_ROOT
    folders = []
    for name in ("ecg1", "ecg1-run-xyz", "ecg1-run-zzz"):
        folder = root / "kb" / "uploaded" / "p" / name
        folder.mkdir(parents=True)
        (folder / "report.txt").write_text("keep", encoding="utf-8")
        folders.append(folder)
    real = td._rename_to_trash
    renamed: list[Path] = []

    def flaky(target, trash_root):
        renamed.append(Path(target))
        if len(renamed) == 3:
            raise PermissionError("3rd target open")
        return real(target, trash_root)

    real_replace = os.replace

    def flaky_replace(src, dst, *args, **kwargs):
        if ".trash" in str(src).replace("\\", "/"):
            flaky_replace.attempts += 1
            if flaky_replace.attempts == 1:
                raise PermissionError("put-back refused")
        return real_replace(src, dst, *args, **kwargs)

    flaky_replace.attempts = 0
    monkeypatch.setattr(td, "_rename_to_trash", flaky)
    monkeypatch.setattr(td.os, "replace", flaky_replace)
    from app.reasoning_cache import delete_reasoning_run_dirs
    from app.tree_delete import PARTIAL_DELETE_DETAIL, path_is_marked

    caplog.set_level(logging.ERROR)
    with pytest.raises(TreeBusy) as caught:
        delete_reasoning_run_dirs("uploaded:p/ecg1")
    first, second, third = renamed
    assert caught.value.detail == PARTIAL_DELETE_DETAIL
    assert flaky_replace.attempts == 2
    assert (second / "report.txt").is_file()
    assert (third / "report.txt").is_file()
    assert not (first / "report.txt").is_file()
    assert path_is_marked(root, second)
    assert path_is_marked(root, third)
    assert not path_is_marked(root, first)
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert ".trash" in logged.replace("\\", "/")


def test_kb_clear_with_a_running_sibling_keeps_both_trees(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.cache_inputs import _clear_reasoning_runs
    from app.reasoning_cache import clear_for_kb
    from reasoning.paths import REASONING_RUNS_ROOT
    from symptom_detection.cache_input_versions import kb_dir

    graph = "demo/Graph.graphml"
    idle_root = REASONING_RUNS_ROOT / kb_dir(graph)
    busy_root = REASONING_RUNS_ROOT / "otherhash"
    idle = idle_root / "uploaded" / "p" / "finished"
    busy = busy_root / "uploaded" / "p" / "live"
    idle.mkdir(parents=True)
    busy.mkdir(parents=True)
    (idle / "report.txt").write_text("idle", encoding="utf-8")
    (busy / "report.txt").write_text("busy", encoding="utf-8")
    _running_pid(busy)
    with pytest.raises(TreeBusy):
        clear_for_kb(graph, kb_hash="otherhash")
    assert (idle / "report.txt").is_file()
    assert (busy / "report.txt").is_file()
    idle2 = REASONING_RUNS_ROOT / kb_dir("ward/Graph.graphml") / "uploaded" / "p" / "finished"
    busy2 = REASONING_RUNS_ROOT / "hash-two" / "uploaded" / "p" / "live"
    idle2.mkdir(parents=True)
    busy2.mkdir(parents=True)
    (idle2 / "report.txt").write_text("idle", encoding="utf-8")
    (busy2 / "report.txt").write_text("busy", encoding="utf-8")
    _running_pid(busy2)
    with pytest.raises(TreeBusy):
        _clear_reasoning_runs("hash-two", "ward/Graph.graphml")
    assert (idle2 / "report.txt").is_file()
    assert (busy2 / "report.txt").is_file()


def test_document_delete_with_a_running_signal_keeps_every_run(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.patients import add_patient_documents, assign_signal, create_patient, remove_patient_document
    from reasoning.paths import REASONING_RUNS_ROOT
    from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME

    uploaded = tmp_path / "uploaded"
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    created = create_patient(builtin, uploaded, "Ward")
    patient_id = created["id"]
    for name in ("ecg1", "ecg2"):
        folder = uploaded / patient_id / name
        folder.mkdir(parents=True)
        (folder / SIGNAL_FILENAME).write_bytes(b"npy")
        (folder / LABEL_FILENAME).write_text("{}", encoding="utf-8")
        assign_signal(builtin, uploaded, patient_id, f"uploaded:{patient_id}/{name}")
    added = add_patient_documents(builtin, uploaded, patient_id, [("note.txt", b"hello\n")])
    link = added["documents"][0]["link"]
    idle = REASONING_RUNS_ROOT / "kb" / "uploaded" / patient_id / "ecg1"
    busy = REASONING_RUNS_ROOT / "kb" / "uploaded" / patient_id / "ecg2"
    idle.mkdir(parents=True)
    busy.mkdir(parents=True)
    (idle / "report.txt").write_text("idle", encoding="utf-8")
    (busy / "report.txt").write_text("busy", encoding="utf-8")
    _running_pid(busy)
    with pytest.raises(HTTPException) as caught:
        remove_patient_document(builtin, uploaded, patient_id, link)
    assert caught.value.status_code == 409
    assert (idle / "report.txt").is_file()
    assert (busy / "report.txt").is_file()
    assert (uploaded / link).is_file()


def test_busy_kb_and_context_routes_are_409_and_change_nothing(monkeypatch, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    import app.patient_assignment_cache as assignment_cache
    import app.reasoning_cache as reasoning_cache
    import reasoning.paths as reasoning_paths
    from app import active_kb, graph_service
    from app.cache_resolve import kb_hash_for
    from app.config import settings
    from app.kb_identity import kb_hash_writable
    from app.main import app
    from app.patients import assign_signal, create_patient
    from symptom_detection.cache_input_versions import kb_dir
    from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME, context_path

    _isolate(monkeypatch, tmp_path)
    deleted_hashes = tmp_path / "deleted_kb_hashes.json"
    monkeypatch.setattr("app.kb_identity.DELETED_HASHES_PATH", deleted_hashes)
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", tmp_path / "active_kb.json")
    monkeypatch.setattr(graph_service, "ARCHIVIZED_RUNS_V2_DIR", tmp_path / "archivized")
    for module, name in (
        ("app.patient_assignment_cache", "CACHE_DIR"),
        ("symptom_detection.rule_cache", "CACHE_DIR"),
        ("app.context_tabs_cache", "CACHE_DIR"),
        ("symptom_detection.delineation_cache", "CACHE_DIR"),
        ("app.diagnosis_match_cache", "CACHE_DIR"),
    ):
        monkeypatch.setattr(f"{module}.{name}", tmp_path / name / module.replace(".", "_"))
    graph_root = tmp_path / "graphs"
    for name in ("a.graphml", "b.graphml"):
        path = graph_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            '<?xml version="1.0"?>\n'
            '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n'
            '  <key id="type" for="node" attr.name="type" attr.type="string"/>\n'
            '  <graph edgedefault="directed"><node id="n">'
            '<data key="type">Patient</data></node></graph>\n'
            "</graphml>\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(settings, "graph_root", graph_root)
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    runs = reasoning_paths.REASONING_RUNS_ROOT
    busy = runs / kb_dir("b.graphml") / "uploaded" / "p" / "live"
    busy.mkdir(parents=True)
    (busy / "report.txt").write_text("keep", encoding="utf-8")
    _running_pid(busy)
    ident = kb_hash_for("b.graphml")
    assignment_cache.CACHE_DIR.mkdir(parents=True)
    (assignment_cache.CACHE_DIR / "kept.json").write_text(
        json.dumps({"kb_hash": ident, "node": "age"}),
        encoding="utf-8",
    )
    keyed = reasoning_cache.CACHE_DIR / kb_dir("b.graphml")
    keyed.mkdir(parents=True)
    (keyed / "result.json").write_text("kept", encoding="utf-8")

    client = TestClient(app)
    published = client.post("/api/active-kb", json={"path": "a.graphml"})
    assert published.status_code == 200, published.text
    refused = client.delete("/api/graphs", params={"path": "b.graphml"})
    assert refused.status_code == 409, refused.text
    assert "run is busy" in refused.json()["detail"]
    listed = client.get("/api/graphs")
    assert "b.graphml" in listed.json()["graphs"]
    assert (graph_root / "b.graphml").is_file()
    assert kb_hash_writable(ident)
    assert not deleted_hashes.is_file()
    assert (assignment_cache.CACHE_DIR / "kept.json").read_text(encoding="utf-8").startswith("{")
    assert (keyed / "result.json").read_text(encoding="utf-8") == "kept"
    assert (busy / "report.txt").is_file()

    created = create_patient(builtin, uploaded, "Ward")
    patient_id = created["id"]
    name = "ecg1"
    signal_id = f"uploaded:{patient_id}/{name}"
    folder = uploaded / patient_id / name
    folder.mkdir(parents=True)
    (folder / SIGNAL_FILENAME).write_bytes(b"npy")
    (folder / LABEL_FILENAME).write_text("{}", encoding="utf-8")
    assign_signal(builtin, uploaded, patient_id, signal_id)
    context = context_path(uploaded, patient_id, name)
    context.write_text("original context\n", encoding="utf-8")
    reason_file = reasoning_cache.CACHE_DIR / "kb" / "uploaded" / patient_id / f"{name}_reasoning.pkl"
    reason_file.parent.mkdir(parents=True, exist_ok=True)
    reason_file.write_bytes(b"kept-cache")
    run = runs / "kb" / "uploaded" / patient_id / name
    run.mkdir(parents=True)
    (run / "report.txt").write_text("keep", encoding="utf-8")
    _running_pid(run)
    deleted = client.delete(
        f"/api/patients/{patient_id}/signals/context",
        params={"signal_id": signal_id},
    )
    assert deleted.status_code == 409, deleted.text
    assert "run is busy" in deleted.json()["detail"]
    assert context.read_text(encoding="utf-8") == "original context\n"
    edited = client.put(
        f"/api/patients/{patient_id}/signals/context/text",
        params={"signal_id": signal_id},
        json={"text": "rewritten context"},
    )
    assert edited.status_code == 409, edited.text
    assert context.read_text(encoding="utf-8") == "original context\n"
    uploaded_context = client.post(
        f"/api/patients/{patient_id}/signals/context",
        params={"signal_id": signal_id},
        files={"file": ("note.txt", b"uploaded context\n", "text/plain")},
    )
    assert uploaded_context.status_code == 409, uploaded_context.text
    assert "run is busy" in uploaded_context.json()["detail"]
    assert context.read_text(encoding="utf-8") == "original context\n"
    from symptom_detection.signal_catalog import context_original_path

    original = context_original_path(uploaded, patient_id, name)
    original.write_text("seed context\n", encoding="utf-8")
    reset = client.post(
        f"/api/patients/{patient_id}/signals/context/text/reset",
        params={"signal_id": signal_id},
    )
    assert reset.status_code == 409, reset.text
    assert "run is busy" in reset.json()["detail"]
    assert context.read_text(encoding="utf-8") == "original context\n"
    assert original.read_text(encoding="utf-8") == "seed context\n"
    assert reason_file.read_bytes() == b"kept-cache"
    assert (run / "report.txt").is_file()


def _kb_delete_world(monkeypatch, tmp_path: Path):
    """Two listed graphs, caches for b, and an idle run folder under b."""
    import app.patient_assignment_cache as assignment_cache
    import app.reasoning_cache as reasoning_cache
    import reasoning.paths as reasoning_paths
    from app import active_kb, graph_service
    from app.cache_resolve import kb_hash_for
    from app.config import settings
    from app.main import app
    from symptom_detection.cache_input_versions import kb_dir

    _isolate(monkeypatch, tmp_path)
    deleted_hashes = tmp_path / "deleted_kb_hashes.json"
    monkeypatch.setattr("app.kb_identity.DELETED_HASHES_PATH", deleted_hashes)
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", tmp_path / "active_kb.json")
    monkeypatch.setattr(graph_service, "ARCHIVIZED_RUNS_V2_DIR", tmp_path / "archivized")
    for module, name in (
        ("app.patient_assignment_cache", "CACHE_DIR"),
        ("symptom_detection.rule_cache", "CACHE_DIR"),
        ("app.context_tabs_cache", "CACHE_DIR"),
        ("symptom_detection.delineation_cache", "CACHE_DIR"),
        ("app.diagnosis_match_cache", "CACHE_DIR"),
    ):
        monkeypatch.setattr(f"{module}.{name}", tmp_path / name / module.replace(".", "_"))
    graph_root = tmp_path / "graphs"
    graph_root.mkdir()
    graphml = (
        '<?xml version="1.0"?>\n'
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n'
        '  <key id="type" for="node" attr.name="type" attr.type="string"/>\n'
        '  <graph edgedefault="directed"><node id="n">'
        '<data key="type">Patient</data></node></graph>\n'
        "</graphml>\n"
    )
    for name in ("a.graphml", "b.graphml"):
        (graph_root / name).write_text(graphml, encoding="utf-8")
    monkeypatch.setattr(settings, "graph_root", graph_root)
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    monkeypatch.setattr(settings, "signal_root", builtin)
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path / "uploaded")
    runs = reasoning_paths.REASONING_RUNS_ROOT
    busy = runs / kb_dir("b.graphml") / "uploaded" / "p" / "live"
    busy.mkdir(parents=True)
    (busy / "report.txt").write_text("keep", encoding="utf-8")
    ident = kb_hash_for("b.graphml")
    assignment_cache.CACHE_DIR.mkdir(parents=True)
    kept_assign = assignment_cache.CACHE_DIR / "kept.json"
    kept_assign.write_text(json.dumps({"kb_hash": ident, "node": "age"}), encoding="utf-8")
    keyed = reasoning_cache.CACHE_DIR / kb_dir("b.graphml")
    keyed.mkdir(parents=True)
    kept_reason = keyed / "result.json"
    kept_reason.write_text("kept", encoding="utf-8")
    from fastapi.testclient import TestClient

    client = TestClient(app, raise_server_exceptions=False)
    published = client.post("/api/active-kb", json={"path": "a.graphml"})
    assert published.status_code == 200, published.text
    return client, {
        "ident": ident,
        "busy": busy,
        "deleted": deleted_hashes,
        "assign": kept_assign,
        "keyed": kept_reason,
        "graph_root": graph_root,
        "runs": runs,
    }


def _kb_delete_state(client, world: dict) -> dict:
    from app.kb_identity import kb_hash_writable
    from app.tree_delete import marker_targets

    return {
        "listed": "b.graphml" in client.get("/api/graphs").json().get("graphs", []),
        "hash_writable": kb_hash_writable(world["ident"]),
        "deleted_file": world["deleted"].is_file(),
        "assign_cache_kept": world["assign"].is_file(),
        "reasoning_cache_kept": world["keyed"].is_file(),
        "busy_run_kept": (world["busy"] / "report.txt").is_file(),
        "markers": len(list(marker_targets(world["runs"]))),
    }


def test_kb_delete_refuses_when_a_run_starts_after_the_check(monkeypatch, tmp_path: Path) -> None:
    import app.tree_delete as tree_delete
    from app.app_lock import app_lock_held

    client, world = _kb_delete_world(monkeypatch, tmp_path)
    real = tree_delete.refuse_if_running
    seen: dict[str, bool] = {}

    def check_then_run_starts(targets, **kwargs):
        real(targets, **kwargs)
        seen["lock_held_at_precheck"] = app_lock_held()
        _running_pid(world["busy"])

    monkeypatch.setattr(tree_delete, "refuse_if_running", check_then_run_starts)
    refused = client.delete("/api/graphs", params={"path": "b.graphml"})
    assert refused.status_code == 409, refused.text
    assert "busy" in refused.json()["detail"]
    assert seen["lock_held_at_precheck"] is True
    assert _kb_delete_state(client, world) == {
        "listed": True,
        "hash_writable": True,
        "deleted_file": False,
        "assign_cache_kept": True,
        "reasoning_cache_kept": True,
        "busy_run_kept": True,
        "markers": 0,
    }


def test_kb_delete_while_the_app_lock_is_held_changes_nothing(monkeypatch, tmp_path: Path) -> None:
    import threading

    import app.app_lock as app_lock

    client, world = _kb_delete_world(monkeypatch, tmp_path)
    monkeypatch.setattr(app_lock, "USER_LOCK_TIMEOUT_S", 0.5)
    ready, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=_hold_app_lock, args=(ready, release), daemon=True)
    holder.start()
    assert ready.wait(10)
    try:
        refused = client.delete("/api/graphs", params={"path": "b.graphml"})
    finally:
        release.set()
        holder.join(20)
    assert refused.status_code == 409, refused.text
    assert "busy" in refused.json()["detail"]
    assert _kb_delete_state(client, world) == {
        "listed": True,
        "hash_writable": True,
        "deleted_file": False,
        "assign_cache_kept": True,
        "reasoning_cache_kept": True,
        "busy_run_kept": True,
        "markers": 0,
    }


def test_successful_delete_is_in_trash_before_the_lock_is_released(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app import tree_delete
    from reasoning.paths import REASONING_RUNS_ROOT

    run = REASONING_RUNS_ROOT / "kb" / "uploaded" / "p" / "ecg1"
    run.mkdir(parents=True)
    (run / "report.txt").write_text("gone", encoding="utf-8")
    seen: dict[str, bool] = {"rename": False, "rmtree": False}
    real_replace = os.replace

    def spy_replace(src, dst):
        assert app_lock_held()
        assert ".trash" in Path(dst).parts
        seen["rename"] = True
        return real_replace(src, dst)

    real_rmtree = tree_delete._rmtree_outside

    def spy_rmtree(path: Path) -> None:
        assert not app_lock_held()
        seen["rmtree"] = True
        real_rmtree(path)

    monkeypatch.setattr(tree_delete.os, "replace", spy_replace)
    monkeypatch.setattr(tree_delete, "_rmtree_outside", spy_rmtree)
    removed = tree_delete.retire_tree(run, trash_root=REASONING_RUNS_ROOT, background=False)
    assert removed == 1
    assert seen["rename"] and seen["rmtree"]
    assert not run.exists()


def test_failed_rename_is_409_or_a_background_marker(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app import tree_delete
    from reasoning.paths import REASONING_RUNS_ROOT

    run = REASONING_RUNS_ROOT / "kb" / "uploaded" / "p" / "ecg1"
    run.mkdir(parents=True)
    (run / "report.txt").write_text("stay", encoding="utf-8")

    real_replace = os.replace

    def boom(src, dst):
        if ".trash" in Path(dst).parts:
            raise PermissionError("in use")
        return real_replace(src, dst)

    monkeypatch.setattr(tree_delete.os, "replace", boom)
    with pytest.raises(TreeBusy) as caught:
        tree_delete.retire_tree(run, trash_root=REASONING_RUNS_ROOT, background=False)
    assert caught.value.detail == "busy, retry"
    assert (run / "report.txt").is_file()
    assert tree_delete.retire_tree(run, trash_root=REASONING_RUNS_ROOT, background=True) == 0
    assert (run / "report.txt").is_file()
    assert any((REASONING_RUNS_ROOT / ".deleting").glob("*.json"))


def test_listing_and_continue_honour_markers_and_the_sweep_finishes_them(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app import reasoning_service
    from app.startup_sweep import sweep_on_startup
    from graph_building.continuation import write_continuation
    from reasoning.paths import REASONING_RUNS_ROOT

    live = REASONING_RUNS_ROOT / "kb" / "uploaded" / "p" / "live" / "V10"
    live.mkdir(parents=True)
    (live / "run_manifest.json").write_text("{}\n", encoding="utf-8")
    write_continuation(live, status="completed", agent_name="V10")
    hidden = REASONING_RUNS_ROOT / ".trash" / "junk" / "uploaded" / "p" / "hidden" / "V10"
    hidden.mkdir(parents=True)
    (hidden / "run_manifest.json").write_text("{}\n", encoding="utf-8")
    marked = REASONING_RUNS_ROOT / "kb" / "uploaded" / "p" / "marked" / "V10"
    marked.mkdir(parents=True)
    (marked / "run_manifest.json").write_text("{}\n", encoding="utf-8")
    (marked / "keep.txt").write_text("old", encoding="utf-8")
    write_continuation(marked, status="completed", agent_name="V10")
    write_delete_marker(REASONING_RUNS_ROOT, marked)
    listed = reasoning_service.list_reasoning_runs()["runs"]
    ids = {row["id"] for row in listed}
    assert reasoning_service._run_key_from_dir(live) in ids
    assert all(".trash" not in row["id"] and "hidden" not in row["id"] for row in listed)
    with pytest.raises(HTTPException) as caught:
        reasoning_service.continue_reasoning_run(reasoning_service._run_key_from_dir(marked))
    assert caught.value.status_code == 404
    sweep_on_startup()
    assert not marked.exists()
    assert not (REASONING_RUNS_ROOT / ".trash").exists() or not any((REASONING_RUNS_ROOT / ".trash").iterdir())
    assert live.is_dir()


def test_no_ignore_errors_on_run_or_session_tree_deletes() -> None:
    import inspect

    from app.cache_inputs import _clear_reasoning_runs
    from app.case_session_records import _remove_tree
    from app.reasoning_cache import clear_for_kb, delete_reasoning_run_dirs
    from app.reasoning_service import _discard_stale_run_dir

    for fn in (delete_reasoning_run_dirs, _clear_reasoning_runs, _discard_stale_run_dir, _remove_tree):
        assert "ignore_errors" not in inspect.getsource(fn)
    source = inspect.getsource(clear_for_kb)
    assert "retire_tree" in source
    assert "shutil.rmtree(run_root" not in source
    assert "shutil.rmtree(hashed" not in source


def test_reused_click_run_starts_clean_and_survives_the_sweep(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app import reasoning_service
    from app.startup_sweep import sweep_on_startup
    from app.tree_delete import write_delete_marker
    from reasoning.paths import REASONING_RUNS_ROOT, reasoning_run_dir

    signal_id = "uploaded:p/ecg"
    agent = reasoning_service.resolve_case_session_reasoning_agent("V10")
    graph_key, _resolved = reasoning_service._graph_parts_for_run("tiny.graphml")
    kind, dataset, record = reasoning_service._signal_parts(signal_id)
    run_dir = reasoning_run_dir(graph_key, kind, dataset, f"{record}-run-sess", agent)
    run_dir.mkdir(parents=True)
    (run_dir / "dirty.txt").write_text("old", encoding="utf-8")
    write_delete_marker(REASONING_RUNS_ROOT, run_dir)
    result = reasoning_service.start_click_time_reasoning_run(
        graph_path="tiny.graphml",
        signal_id=signal_id,
        case={"candidates": [{"id": "x"}]},
        scope={"covered_ranges": [], "failed_ranges": []},
        session_key="sess",
        agent="V10",
    )
    assert result["status"] == "running"
    started = reasoning_service._run_dir_for_id(result["id"])
    assert started.is_dir()
    assert not (started / "dirty.txt").exists()
    sweep_on_startup()
    assert started.is_dir()
    assert not (started / "dirty.txt").exists()


def test_drop_interleaved_with_reserve_keeps_the_new_folder(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.case_session import CaseSession
    from app.case_session_records import (
        close_session_record,
        drop_closed_session_tree,
        start_session_record,
    )
    from app import tree_delete

    uploaded = tmp_path / "uploaded"
    first = CaseSession(
        "ward",
        "uploaded:ward/ecg",
        "tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=uploaded,
    )
    start_session_record(first)
    close_session_record(first)
    parent = Path(first.record_dir).parent
    second = CaseSession(
        "ward",
        "uploaded:ward/ecg",
        "tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=uploaded,
    )
    go = threading.Event()
    real = tree_delete.retire_tree

    def wrapped(target, **kwargs):
        if Path(target) == parent:
            go.set()
            time.sleep(0.4)
        return real(target, **kwargs)

    monkeypatch.setattr(tree_delete, "retire_tree", wrapped)

    def reserve() -> None:
        assert go.wait(2)
        start_session_record(second)

    worker = threading.Thread(target=reserve)
    worker.start()
    drop_closed_session_tree(first)
    worker.join(3)
    assert not worker.is_alive()
    assert second.record_dir is not None
    assert Path(second.record_dir).is_dir()


def test_upload_during_delete_patient_is_409(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.patients import _load, _save, create_patient, delete_patient
    import mapping.delete as mapping_delete

    uploaded = tmp_path / "uploaded"
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    created = create_patient(builtin, uploaded, "Ward")
    patient_id = created["id"]

    def inject(_patient_id: str) -> None:
        registry = _load(uploaded)
        for patient in registry["patients"]:
            if patient["id"] == patient_id:
                patient["signal_ids"].append("uploaded:ward/ecg")
        _save(uploaded, registry)

    monkeypatch.setattr(mapping_delete, "delete_patient_extractions", inject)
    with pytest.raises(HTTPException) as caught:
        delete_patient(builtin, uploaded, patient_id)
    assert caught.value.status_code == 409
    kept = _load(uploaded)
    assert kept["patients"][0]["id"] == patient_id
    assert "uploaded:ward/ecg" in kept["patients"][0]["signal_ids"]


def test_document_added_during_delete_survives(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.patients import _load, _save, add_patient_documents, create_patient, remove_patient_document
    import mapping.delete as mapping_delete

    uploaded = tmp_path / "uploaded"
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    created = create_patient(builtin, uploaded, "Ward")
    patient_id = created["id"]
    added = add_patient_documents(builtin, uploaded, patient_id, [("note.txt", b"hello\n")])
    target = added["documents"][0]["link"]

    def inject(_patient_id: str, _link: str) -> None:
        extra = uploaded / "documents" / "extra.txt"
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text("extra\n", encoding="utf-8")
        registry = _load(uploaded)
        for patient in registry["patients"]:
            if patient["id"] == patient_id:
                patient["documents"].append(
                    {"name": "extra", "link": "documents/extra.txt", "text_link": "documents/extra.txt"}
                )
        _save(uploaded, registry)

    monkeypatch.setattr(mapping_delete, "delete_document_extractions", inject)
    result = remove_patient_document(builtin, uploaded, patient_id, target)
    links = [item["link"] for item in result["documents"]]
    assert target not in links
    assert "documents/extra.txt" in links


def test_busy_run_during_document_delete_keeps_the_bytes(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.patients import add_patient_documents, assign_signal, create_patient, remove_patient_document
    from reasoning.paths import REASONING_RUNS_ROOT
    from symptom_detection.signal_catalog import LABEL_FILENAME, SIGNAL_FILENAME

    uploaded = tmp_path / "uploaded"
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    created = create_patient(builtin, uploaded, "Ward")
    patient_id = created["id"]
    folder = uploaded / patient_id / "ecg1"
    folder.mkdir(parents=True)
    (folder / SIGNAL_FILENAME).write_bytes(b"npy")
    (folder / LABEL_FILENAME).write_text("{}", encoding="utf-8")
    signal_id = f"uploaded:{patient_id}/ecg1"
    assign_signal(builtin, uploaded, patient_id, signal_id)
    added = add_patient_documents(builtin, uploaded, patient_id, [("note.txt", b"hello\n")])
    link = added["documents"][0]["link"]
    document = uploaded / link
    assert document.is_file()
    run = REASONING_RUNS_ROOT / "kb" / "uploaded" / patient_id / "ecg1"
    run.mkdir(parents=True)
    _running_pid(run)
    with pytest.raises(HTTPException) as caught:
        remove_patient_document(builtin, uploaded, patient_id, link)
    assert caught.value.status_code == 409
    assert caught.value.detail == "run is busy, retry"
    assert document.is_file()


def test_concurrent_registry_edits_both_survive(monkeypatch, tmp_path: Path) -> None:
    generated = _isolate(monkeypatch, tmp_path)
    from app.patients import _load, add_patient_documents, create_patient, rename_patient

    uploaded = tmp_path / "uploaded"
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    created = create_patient(builtin, uploaded, "Ward")
    patient_id = created["id"]
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def rename() -> None:
        try:
            barrier.wait(3)
            rename_patient(builtin, uploaded, patient_id, "Ward Two")
        except BaseException as exc:
            errors.append(exc)

    def add_doc() -> None:
        try:
            barrier.wait(3)
            add_patient_documents(builtin, uploaded, patient_id, [("note.txt", b"hello\n")])
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=rename), threading.Thread(target=add_doc)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert errors == []
    saved = _load(uploaded)["patients"][0]
    assert saved["name"] == "Ward Two"
    assert saved["documents"]

    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    left = ctx.Process(
        target=_spawn_rename,
        args=(str(uploaded), str(builtin), patient_id, "Ward Three"),
    )
    right = ctx.Process(
        target=_spawn_add_document,
        args=(str(uploaded), str(builtin), patient_id),
    )
    left.start()
    right.start()
    left.join(15)
    right.join(15)
    assert left.exitcode == 0, left.exitcode
    assert right.exitcode == 0, right.exitcode
    saved = _load(uploaded)["patients"][0]
    assert saved["name"] == "Ward Three"
    assert len(saved["documents"]) == 2
    del generated


def test_save_failure_after_bytes_are_gone_retries_200(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app import patients
    from app.patients import add_patient_documents, create_patient, remove_patient_document

    uploaded = tmp_path / "uploaded"
    builtin = tmp_path / "builtin"
    builtin.mkdir()
    created = create_patient(builtin, uploaded, "Ward")
    patient_id = created["id"]
    added = add_patient_documents(builtin, uploaded, patient_id, [("note.txt", b"hello\n")])
    link = added["documents"][0]["link"]
    document = uploaded / link
    real_save = patients._save
    calls = {"n": 0}

    def flaky(root, registry):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("disk full")
        return real_save(root, registry)

    monkeypatch.setattr(patients, "_save", flaky)
    with pytest.raises(OSError):
        remove_patient_document(builtin, uploaded, patient_id, link)
    assert not document.exists()
    assert any(item["link"] == link for item in patients._load(uploaded)["patients"][0]["documents"])
    result = remove_patient_document(builtin, uploaded, patient_id, link)
    assert link not in [item["link"] for item in result["documents"]]


def test_failing_tab_cleanup_keeps_the_result(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.case_session import CaseSession
    from app.case_session_records import close_session_record

    uploaded = tmp_path / "uploaded"

    def tabs(session, request):
        del session, request
        close_session_record(session_box[0])
        return {"status": "ok", "tabs": [{"id": "kept", "title": "Kept"}]}

    session_box: list[CaseSession] = []
    session = CaseSession(
        "ward",
        "uploaded:ward/ecg",
        "tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=uploaded,
        context_tabs_fn=tabs,
        context_cache_root=tmp_path / "cache",
    )
    session_box.append(session)

    def boom(_session) -> None:
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr("app.case_session_records.drop_closed_session_tree", boom)
    session._run_context_kind("patient_context")
    assert any(item.get("id") == "kept" for item in session.context_tabs)


def test_sweep_removes_only_an_unlisted_patient_folder(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    from app.patients import _save, registry_path
    from app.startup_sweep import sweep_on_startup
    from ecgpipeline.paths import GENERATED_ROOT, UPLOADED_ROOT

    uploaded = Path(UPLOADED_ROOT)
    sessions = Path(GENERATED_ROOT) / "case_sessions"
    listed = sessions / "listed"
    missing = sessions / "missing"
    listed.mkdir(parents=True)
    missing.mkdir(parents=True)
    (listed / "patient_id.txt").write_text("listed\n", encoding="utf-8")
    (listed / "stay.txt").write_text("yes", encoding="utf-8")
    (missing / "patient_id.txt").write_text("missing\n", encoding="utf-8")
    (missing / "gone.txt").write_text("no", encoding="utf-8")
    _save(uploaded, {"patients": [{"id": "listed", "name": "Listed", "kind": "user", "signal_ids": [], "documents": []}]})
    assert registry_path(uploaded).is_file()
    sweep_on_startup()
    assert (listed / "stay.txt").is_file()
    assert not missing.exists()

    other = sessions / "other"
    other.mkdir()
    (other / "patient_id.txt").write_text("other\n", encoding="utf-8")
    registry_path(uploaded).unlink()
    sweep_on_startup()
    assert (other / "patient_id.txt").is_file()


def test_startup_lock_timeout_logs_and_the_app_serves(monkeypatch, tmp_path: Path) -> None:
    _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr("app.app_lock.BACKGROUND_LOCK_TIMEOUT_S", 0.15)
    from fastapi.testclient import TestClient

    from app.main import app

    ready = threading.Event()
    release = threading.Event()
    holder = threading.Thread(target=_hold_app_lock, args=(ready, release))
    holder.start()
    assert ready.wait(2)
    try:
        with TestClient(app) as client:
            response = client.get("/openapi.json")
        assert response.status_code == 200
    finally:
        release.set()
        holder.join(2)


def test_finished_click_run_is_not_left_running(monkeypatch, tmp_path: Path) -> None:
    """A click worker that returns must take the run off the live registry.

    Start records the run as running before the worker is spawned. The worker's
    own finish is what clears that entry. A replaced worker cannot; this test
    uses the real thread.
    """
    from graph_building.continuation import write_continuation

    from app import reasoning_service

    _isolate(monkeypatch, tmp_path)
    monkeypatch.setattr(reasoning_service, "_skip_background_run", lambda: False)
    monkeypatch.setattr(reasoning_service, "_install_click_case", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(reasoning_service, "_record_run_inputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(reasoning_service, "_stamp_run_kb_hash", lambda *_args, **_kwargs: None)

    def finished_agent(run_dir: Path, **_kwargs: object) -> None:
        write_continuation(run_dir, status="completed", agent_name="V8", note="Run finished")

    monkeypatch.setattr(reasoning_service, "_run_recorded_agent", finished_agent)
    result = reasoning_service.start_click_time_reasoning_run(
        graph_path="tiny.graphml",
        signal_id="uploaded:live/sess",
        case=None,
        scope={},
        agent="V8",
        session_key="sess-finish",
    )
    run_id = str(result["id"])
    deadline = time.time() + 10
    while time.time() < deadline:
        with reasoning_service._LOCK:
            record = reasoning_service._RUNS.get(run_id) or {}
            thread = record.get("thread")
            status_text = str(record.get("status") or "")
        if thread is not None and thread.is_alive():
            thread.join(timeout=1)
            continue
        if status_text and status_text != "running":
            break
        time.sleep(0.05)
    assert reasoning_service._live() is None
    with reasoning_service._LOCK:
        left = reasoning_service._RUNS.get(run_id) or {}
    assert str(left.get("status") or "") != "running"
