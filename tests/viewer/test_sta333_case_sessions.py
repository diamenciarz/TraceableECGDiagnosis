"""STA-333: case sessions persist a run folder and delete with the patient."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.case_session import CaseSession, clear_case_sessions, events_since, start_case_session
from app.config import settings
from app.main import app
from reasoning.case_builder import MATH_STATUS_PENDING

CANARY = "CASE_CANARY_333_DO_NOT_LEAK"
client = TestClient(app)


def _meta(_session: CaseSession) -> dict:
    return {"sampling_rate": 500, "n_samples": 200, "lead_order": ["II"]}


def _evaluate(_session: CaseSession) -> dict:
    return {"candidates": [{"id": "dx", "math_status": MATH_STATUS_PENDING, "missing_patient": []}]}


def test_fixture_session_persists_stages_children_and_drops_text(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "generated"
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", root)
    clear_case_sessions()
    lead = tmp_path / "lead"
    lead.mkdir()
    (lead / "run_manifest.json").write_text(
        json.dumps({"kind": "mapping_lead", "status": "completed", "note": "original-lead"}) + "\n",
        encoding="utf-8",
    )
    seen: dict = {}

    def assign(session: CaseSession) -> dict:
        worker = Path(session.record_dir) / "work" / "mapping" / "doc"
        worker.mkdir(parents=True)
        (worker / "cost.jsonl").write_text('{"usd": 0.1, "model": "fake"}\n', encoding="utf-8")
        return {"assignments": [], "lead_run_dir": str(lead), "run_dirs": [str(worker)]}

    def tabs(_session: CaseSession, request: dict) -> dict:
        seen["run_dir"] = request["run_dir"]
        folder = Path(request["run_dir"])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "continuation.json").write_text(
            json.dumps({"status": "completed", "text": CANARY}) + "\n",
            encoding="utf-8",
        )
        return {"tabs": [{"id": "t1", "title": CANARY, "scope": request.get("kind")}], "status": "finished"}

    session = start_case_session(
        patient_id="patient-e",
        signal_id="uploaded:ludb/55",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 200}]),
        evaluate_fn=_evaluate,
        assign_fn=assign,
        context_tabs_fn=tabs,
        context_cache_root=tmp_path / "ctx-cache",
        patient_records={"notes": CANARY},
        synchronous=True,
    )
    session._emit("report", "error", detail={"error": CANARY, "beats": 3})
    log = events_since(session.id, 0)
    assert [row["seq"] for row in log] == list(range(1, len(log) + 1))
    assert any(row["stage"] == "reasoning" and row["state"] == "queued" for row in log)
    assert any(CANARY in json.dumps(row) for row in log)
    record = Path(session.record_dir)
    text = (record / "run_log.jsonl").read_text(encoding="utf-8")
    assert CANARY not in text
    persisted = [json.loads(line) for line in text.splitlines() if line.strip()]
    stage_events = [row for row in persisted if row.get("event") == "stage"]
    disk_by_seq = {row["seq"]: row for row in stage_events}
    assert set(disk_by_seq) == {row["seq"] for row in log}
    for row in log:
        saved = disk_by_seq[row["seq"]]
        assert saved["stage"] == row["stage"]
        assert saved["state"] == row["state"]
    assert any(row.get("detail") == {"beats": 3} for row in stage_events)
    names = {row["stage"] for row in stage_events}
    assert names >= {"signal", "delineation", "mapping", "context", "math", "reasoning", "report"}
    children = [row for row in persisted if row.get("event") == "child_run"]
    stages = {row["stage"] for row in children}
    assert "mapping" in stages
    assert "context" in stages
    assert "reasoning" not in stages
    context_refs = [str(row["run_ref"]) for row in children if row["stage"] == "context"]
    assert any(ref.endswith("context/patient_context") for ref in context_refs)
    assert any(ref.endswith("context/signal_context") for ref in context_refs)
    manifest = json.loads((record / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["kind"] == "case_session"
    assert manifest["status"] == "completed"
    for ref in context_refs:
        opened = client.get(f"/api/runs/{ref}/tree")
        assert opened.status_code == 200
        body = opened.json()
        assert body["kind"] == "reasoning"
        assert CANARY not in json.dumps(body)
    reasoning_root = tmp_path / "reasoning-runs"
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", reasoning_root)
    reasoning_run = reasoning_root / "kb" / "uploaded" / "patient-e" / "55"
    reasoning_run.mkdir(parents=True)
    (reasoning_run / "continuation.json").write_text(
        json.dumps({"status": "completed"}) + "\n",
        encoding="utf-8",
    )

    class _State:
        run_dir = reasoning_run

    session.attach_reasoning_run(_State(), run_id="kb/uploaded/patient-e/55")
    after_run = [
        json.loads(line)
        for line in (record / "run_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reasoning_children = [
        row for row in after_run if row.get("event") == "child_run" and row.get("stage") == "reasoning"
    ]
    assert len(reasoning_children) == 1
    assert reasoning_children[0]["run_ref"].startswith("reasoning:")
    snapshot = record / "children" / "mapping-lead" / "run_manifest.json"
    assert "original-lead" in snapshot.read_text(encoding="utf-8")
    (lead / "run_manifest.json").write_text('{"kind": "mapping_lead", "note": "LATER_OVERWRITE"}\n', encoding="utf-8")
    assert "LATER_OVERWRITE" not in snapshot.read_text(encoding="utf-8")
    monkeypatch.setattr("app.inspector_service.case_runs_root", lambda: root / "case_sessions")
    empty = tmp_path / "empty"
    empty.mkdir()
    for name in (
        "reasoning_runs_root",
        "build_runs_root",
        "evaluation_runs_root",
        "mapping_runs_root",
        "mapping_lead_runs_root",
    ):
        monkeypatch.setattr("app.inspector_service." + name, lambda path=empty: path)
    listed = client.get("/api/runs?source=case")
    assert listed.status_code == 200
    assert len(listed.json()["runs"]) == 1
    run_id = listed.json()["runs"][0]["run_id"]
    tree = client.get(f"/api/runs/{run_id}/tree").json()
    assert CANARY not in json.dumps(tree)
    assert [phase["phase_id"] for phase in tree["phases"]] == [
        "signal",
        "delineation",
        "mapping",
        "context",
        "math",
        "reasoning",
        "report",
    ]
    by_phase = {phase["phase_id"]: phase for phase in tree["phases"]}
    assert by_phase["signal"]["status"] == "done"
    assert by_phase["reasoning"]["status"] == "queued"
    assert by_phase["report"]["status"] == "error"
    assert by_phase["mapping"]["child_runs"]
    assert by_phase["context"]["child_runs"]
    assert by_phase["reasoning"]["child_runs"]
    assert "reasoning:" in json.dumps(by_phase["reasoning"]["child_runs"])
    # Restart: the manifest is still running only when finalize did not run.
    from app.case_session import _SESSIONS
    from run_records.manifest import start_manifest

    orphan = root / "case_sessions" / "patient-e" / "orphan"
    start_manifest(orphan, kind="case_session", run_id="orphan", metadata={"session_id": "gone", "patient_id": "patient-e"})
    assert "gone" not in _SESSIONS
    orphan_tree = client.get("/api/runs/case:patient-e/orphan/tree").json()
    assert orphan_tree["status"] == "interrupted"
    from app.case_session_records import close_session_record

    close_session_record(session)
    before = list(record.rglob("*"))
    session._emit("math", "running", detail={"error": CANARY, "beats": 9})
    assert list(record.rglob("*")) == before
    assert "mkdtemp" not in Path("src/reasoning/context_tabs.py").read_text(encoding="utf-8")


def test_document_delete_route_drops_reasoning_runs(tmp_path: Path, monkeypatch) -> None:
    from app.patients import assign_signal

    generated = tmp_path / "generated"
    reasoning_root = tmp_path / "reasoning-runs"
    cache = tmp_path / "cache"
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", reasoning_root)
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", cache)
    monkeypatch.setattr(settings, "signal_root", tmp_path / "builtin")
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path / "uploaded")
    (tmp_path / "builtin").mkdir()
    (tmp_path / "uploaded").mkdir()
    calls = {"model": 0}

    def chat(*_a, **_k):
        calls["model"] += 1
        raise AssertionError("reopen called a model")

    monkeypatch.setattr("ecgpipeline.llm_settings.chat_openai", chat)
    created = client.post("/api/patients", json={"name": "Case Three"})
    assert created.status_code == 200
    patient_id = created.json()["id"]
    other = client.post("/api/patients", json={"name": "Other Patient"})
    assert other.status_code == 200
    docs = client.post(
        f"/api/patients/{patient_id}/documents",
        files=[
            ("files", ("one.txt", f"note one {CANARY}".encode(), "text/plain")),
            ("files", ("two.txt", b"note two", "text/plain")),
        ],
    )
    assert docs.status_code == 200
    link = docs.json()["documents"][0]["link"]
    signal_id = f"uploaded:{patient_id}/rec"
    assign_signal(settings.signal_root_resolved, settings.uploaded_signal_root_resolved, patient_id, signal_id)
    other_signal = f"uploaded:{other.json()['id']}/rec"
    assign_signal(settings.signal_root_resolved, settings.uploaded_signal_root_resolved, other.json()["id"], other_signal)

    def tabs(_session, request):
        folder = Path(request["run_dir"])
        (folder / "continuation.json").write_text("{}\n", encoding="utf-8")
        return {"tabs": [{"id": "t", "title": "tab"}], "status": "finished"}

    clear_case_sessions()
    session = start_case_session(
        patient_id=patient_id,
        signal_id=signal_id,
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
        load_signal_fn=_meta,
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 10}]),
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=tabs,
        context_cache_root=tmp_path / "ctx-cache",
        patient_records={"labs": [], "meds": [], "visits": []},
        synchronous=True,
    )
    kind, dataset, name = "uploaded", patient_id, "rec"
    run = reasoning_root / "kb" / kind / dataset / name
    run.mkdir(parents=True)
    (run / "continuation.json").write_text("{}\n", encoding="utf-8")
    other_run = reasoning_root / "kb" / "uploaded" / other.json()["id"] / "rec"
    other_run.mkdir(parents=True)
    (other_run / "continuation.json").write_text("{}\n", encoding="utf-8")

    class _State:
        run_dir = run

    session.attach_reasoning_run(_State(), run_id="kb/uploaded/" + patient_id + "/rec")
    cache_file = cache / "kb" / "uploaded" / patient_id / "rec_reasoning.pkl"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_bytes(b"cached")
    context_dir = Path(session.record_dir) / "context"
    assert (context_dir / "patient_context").is_dir()
    assert (context_dir / "signal_context").is_dir()
    # Starting the session resolves the context-tab model through chat_openai.
    # The reopen path below is what must stay at zero.
    calls["model"] = 0
    deleted = client.delete(f"/api/patients/{patient_id}/documents", params={"link": link})
    assert deleted.status_code == 200
    assert not Path(session.record_dir).exists()
    session._emit("math", "running", detail={"beats": 1, "error": CANARY})
    assert not Path(session.record_dir).exists()
    assert not run.exists()
    assert not cache_file.exists()
    assert other_run.is_dir()
    assert calls["model"] == 0
    reopened = client.get("/api/patients")
    assert reopened.status_code == 200
    client.get(f"/api/patients/{patient_id}/records")
    assert calls["model"] == 0


def _start_quiet(tmp_path: Path, patient_id: str, signal_id: str):
    def tabs(_session, request):
        Path(request["run_dir"]).joinpath("continuation.json").write_text("{}\n", encoding="utf-8")
        return {"tabs": [{"id": "t", "title": "tab"}], "status": "finished"}

    return start_case_session(
        patient_id=patient_id,
        signal_id=signal_id,
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
        load_signal_fn=_meta,
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 10}]),
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=tabs,
        context_cache_root=tmp_path / "ctx" / patient_id / signal_id.replace(":", "_"),
        patient_records={"labs": [], "meds": [], "visits": []},
        synchronous=True,
    )


def test_signal_and_patient_delete_routes_drop_only_matching_sessions(
    tmp_path: Path, monkeypatch
) -> None:
    from app.patients import assign_signal

    generated = tmp_path / "generated"
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    monkeypatch.setattr(settings, "signal_root", tmp_path / "builtin")
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path / "uploaded")
    (tmp_path / "builtin").mkdir()
    (tmp_path / "uploaded").mkdir()
    clear_case_sessions()
    owner = client.post("/api/patients", json={"name": "Owner Patient"}).json()["id"]
    other = client.post("/api/patients", json={"name": "Kept Patient"}).json()["id"]
    first = f"uploaded:{owner}/one"
    second = f"uploaded:{owner}/two"
    kept = f"uploaded:{other}/one"
    for patient_id, signal_id in ((owner, first), (owner, second), (other, kept)):
        assign_signal(settings.signal_root_resolved, settings.uploaded_signal_root_resolved, patient_id, signal_id)
    first_session = _start_quiet(tmp_path, owner, first)
    second_session = _start_quiet(tmp_path, owner, second)
    kept_session = _start_quiet(tmp_path, other, kept)
    removed = client.delete(f"/api/patients/{owner}/signals", params={"signal_id": first})
    assert removed.status_code == 200
    assert not Path(first_session.record_dir).exists()
    assert Path(second_session.record_dir).is_dir()
    assert Path(kept_session.record_dir).is_dir()
    first_session._emit("report", "error", detail={"error": CANARY, "beats": 1})
    assert not Path(first_session.record_dir).exists()
    removed_two = client.delete(f"/api/patients/{owner}/signals", params={"signal_id": second})
    assert removed_two.status_code == 200
    assert not Path(second_session.record_dir).exists()
    deleted = client.delete(f"/api/patients/{owner}")
    assert deleted.status_code == 200
    assert not (generated / "case_sessions" / "Owner_Patient").exists()
    assert Path(kept_session.record_dir).is_dir()


def test_builtin_context_tabs_require_a_session_run_dir() -> None:
    from reasoning.context_tabs import builtin_context_tabs_fn

    with pytest.raises(ValueError, match="run_dir"):
        builtin_context_tabs_fn(None, {"kind": "patient_context", "records": {}})


def _quiet_session(tmp_path: Path, monkeypatch, patient_id: str = "patient-e"):
    root = tmp_path / "generated"
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", root)
    clear_case_sessions()
    session = start_case_session(
        patient_id=patient_id,
        signal_id="uploaded:ludb/55",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 200}]),
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=lambda _s, _request: {"tabs": []},
        context_cache_root=tmp_path / "ctx-cache",
        patient_records={"notes": "kept"},
        synchronous=True,
    )
    return root, session


def test_context_tab_after_delete_leaves_no_folder(tmp_path: Path, monkeypatch) -> None:
    from reasoning.context_tabs import builtin_context_tabs_fn
    from reasoning.harness import ScriptedChatModel, ai_stop

    monkeypatch.setattr(
        "ecgpipeline.llm_settings.chat_openai",
        lambda *_a, **_k: ScriptedChatModel(responses=[ai_stop("no")]),
    )
    root, session = _quiet_session(tmp_path, monkeypatch)
    session.context_tabs_fn = builtin_context_tabs_fn
    cache = tmp_path / "ctx-cache"
    if cache.exists():
        for path in cache.rglob("*"):
            if path.is_file():
                path.unlink()
    from app.case_session_records import delete_case_session_runs

    delete_case_session_runs(session.patient_id)
    session._run_context_kind("patient_context")
    case_root = root / "case_sessions"
    assert not case_root.exists() or not any(case_root.rglob("*"))
    assert not any(case_root.rglob("case.json")) if case_root.exists() else True


def test_emit_during_delete_does_not_recreate_the_folder(tmp_path: Path, monkeypatch) -> None:
    import threading

    root, session = _quiet_session(tmp_path, monkeypatch)
    folder = Path(session.record_dir)
    assert folder.is_dir()
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            session._emit("signal", "running")

    thread = threading.Thread(target=loop)
    thread.start()
    from app.case_session_records import delete_case_session_runs

    delete_case_session_runs(session.patient_id)
    stop.set()
    thread.join(2)
    assert not thread.is_alive()
    assert not folder.exists()
    assert not any((root / "case_sessions").rglob("*"))


def test_a_new_session_records_after_the_previous_one_is_closed(tmp_path: Path, monkeypatch) -> None:
    import gc

    from app.case_session_records import close_session_record

    _root, first = _quiet_session(tmp_path, monkeypatch, patient_id="patient-a")
    close_session_record(first)
    del first
    gc.collect()
    _root, second = _quiet_session(tmp_path, monkeypatch, patient_id="patient-b")
    third = start_case_session(
        patient_id="patient-c",
        signal_id="uploaded:ludb/56",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=tmp_path,
        uploaded_root=tmp_path,
        load_signal_fn=_meta,
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 200}]),
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=lambda _s, _request: {"tabs": []},
        context_cache_root=tmp_path / "ctx-cache-c",
        patient_records={"notes": "kept"},
        synchronous=True,
    )
    assert (Path(second.record_dir) / "run_manifest.json").is_file()
    assert (Path(third.record_dir) / "run_manifest.json").is_file()


def test_patient_folder_keeps_ids_that_differ_only_by_case(tmp_path: Path, monkeypatch) -> None:
    from app.case_session_records import _patient_folder, case_sessions_root, delete_case_session_runs

    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", tmp_path / "generated")
    direct = case_sessions_root() / "bob"
    direct.mkdir(parents=True)
    (direct / "patient_id.txt").write_text("Bob\n", encoding="utf-8")
    chosen = _patient_folder("bob")
    assert chosen != direct
    assert chosen.name.startswith("bob-")
    assert delete_case_session_runs("bob") == 0
    assert direct.is_dir()


def test_case_variant_patients_starting_together_do_not_share_a_folder(
    tmp_path: Path, monkeypatch
) -> None:
    """Bob and bob starting at the same moment each get their own folder."""
    import threading
    from types import SimpleNamespace

    from app.case_session_records import start_session_record

    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", tmp_path / "generated")
    barrier = threading.Barrier(2)
    found: dict[str, Path] = {}
    errors: list[BaseException] = []

    def run(patient_id: str) -> None:
        try:
            barrier.wait(5)
            session = SimpleNamespace(
                patient_id=patient_id,
                id=patient_id,
                signal_id="uploaded:x/rec",
                graph_path="tiny.graphml",
                record_dir=None,
                _records_closed=False,
            )
            start_session_record(session)
            found[patient_id] = Path(session.record_dir)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(name,)) for name in ("Bob", "bob")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert errors == []
    assert set(found) == {"Bob", "bob"}
    parents = {path.parent.resolve() for path in found.values()}
    assert len(parents) == 2
    for name, path in found.items():
        assert (path / "run_manifest.json").is_file()
        assert (path.parent / "patient_id.txt").read_text(encoding="utf-8").strip() == name


def test_delete_surfaces_a_locked_case_folder(tmp_path: Path, monkeypatch) -> None:
    _root, session = _quiet_session(tmp_path, monkeypatch)
    folder = Path(session.record_dir)

    def boom(src, dst):
        if ".trash" in Path(dst).parts:
            raise PermissionError("locked")
        return os.replace(src, dst)

    monkeypatch.setattr(os, "replace", boom)
    from app.case_session_records import delete_case_session_runs
    from app.tree_delete import TreeBusy

    with pytest.raises(TreeBusy):
        delete_case_session_runs(session.patient_id)
    assert folder.is_dir()


def test_context_tab_blocked_during_delete_leaves_no_patient_folder(
    tmp_path: Path, monkeypatch
) -> None:
    """A tab that writes after the delete route returns does not recreate the folder."""
    import threading

    from app.case_session_records import case_sessions_root

    generated = tmp_path / "generated"
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    monkeypatch.setattr(settings, "signal_root", tmp_path / "builtin")
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path / "uploaded")
    (tmp_path / "builtin").mkdir()
    (tmp_path / "uploaded").mkdir()
    clear_case_sessions()
    created = client.post("/api/patients", json={"name": "Blocked Tab"})
    assert created.status_code == 200
    patient_id = created.json()["id"]
    docs = client.post(
        f"/api/patients/{patient_id}/documents",
        files=[("files", ("note.txt", b"age 70", "text/plain"))],
    )
    assert docs.status_code == 200
    link = docs.json()["documents"][0]["link"]
    ready = threading.Event()
    release = threading.Event()

    def tabs(_session, request):
        ready.set()
        assert release.wait(5)
        folder = Path(request["run_dir"])
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "case.json").write_text('{"patient_records": {"note": "secret"}}\n', encoding="utf-8")
        return {"tabs": [{"id": "t", "title": "tab"}], "status": "finished"}

    session = start_case_session(
        patient_id=patient_id,
        signal_id=f"uploaded:{patient_id}/rec",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
        load_signal_fn=_meta,
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 10}]),
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=tabs,
        context_cache_root=tmp_path / "ctx-blocked",
        patient_records={"labs": [], "meds": [], "visits": []},
        synchronous=False,
    )
    assert ready.wait(5)
    deleted = client.delete(f"/api/patients/{patient_id}/documents", params={"link": link})
    assert deleted.status_code == 200
    release.set()
    session._join_context(timeout=5)
    patient_root = case_sessions_root()
    leftover = [path for path in patient_root.rglob("*")] if patient_root.exists() else []
    assert leftover == []
    assert not (patient_root / patient_id).exists()


def test_public_state_caches_the_inspector_id(tmp_path: Path, monkeypatch) -> None:
    from app.inspector_service import run_id_for_path

    _root, session = _quiet_session(tmp_path, monkeypatch)
    calls = {"n": 0}
    real = run_id_for_path

    def counting(path):
        calls["n"] += 1
        return real(path)

    monkeypatch.setattr("app.inspector_service.run_id_for_path", counting)
    first = session.public_state()
    second = session.public_state()
    assert first["inspector_run_id"]
    assert second["inspector_run_id"] == first["inspector_run_id"]
    assert calls["n"] == 1


def _flaky_rmtree(monkeypatch):
    """The first rename into trash fails. A retry is allowed to finish."""
    import os

    real = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        if ".trash" in Path(dst).parts:
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError(src)
        return real(src, dst)

    monkeypatch.setattr(os, "replace", flaky)


def _listed_patient(patient_id: str) -> dict | None:
    payload = client.get("/api/patients")
    assert payload.status_code == 200
    return next((item for item in payload.json()["patients"] if item["id"] == patient_id), None)


def test_failed_patient_delete_stays_listed_until_retry(tmp_path: Path, monkeypatch) -> None:
    from app.case_session_records import case_sessions_root

    generated = tmp_path / "generated"
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    monkeypatch.setattr(settings, "signal_root", tmp_path / "builtin")
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path / "uploaded")
    (tmp_path / "builtin").mkdir()
    (tmp_path / "uploaded").mkdir()
    clear_case_sessions()
    created = client.post("/api/patients", json={"name": "Retry Patient"})
    assert created.status_code == 200
    patient_id = created.json()["id"]
    start_case_session(
        patient_id=patient_id,
        signal_id=f"uploaded:{patient_id}/rec",
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
        load_signal_fn=_meta,
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 10}]),
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=lambda _s, _request: {"tabs": []},
        context_cache_root=tmp_path / "ctx-retry-patient",
        patient_records={"labs": [], "meds": [], "visits": []},
        synchronous=True,
    )
    _flaky_rmtree(monkeypatch)
    first = client.delete(f"/api/patients/{patient_id}")
    assert first.status_code == 409
    assert _listed_patient(patient_id) is not None
    assert case_sessions_root().exists()
    second = client.delete(f"/api/patients/{patient_id}")
    assert second.status_code == 200
    assert _listed_patient(patient_id) is None
    assert not case_sessions_root().exists() or not any(case_sessions_root().rglob("*"))


def test_failed_document_delete_stays_listed_and_clears_the_cache(tmp_path: Path, monkeypatch) -> None:
    from app.case_session_records import case_sessions_root
    from app.patients import assign_signal

    generated = tmp_path / "generated"
    cache = tmp_path / "cache"
    monkeypatch.setattr("ecgpipeline.paths.GENERATED_ROOT", generated)
    monkeypatch.setattr("app.reasoning_cache.CACHE_DIR", cache)
    monkeypatch.setattr(settings, "signal_root", tmp_path / "builtin")
    monkeypatch.setattr(settings, "uploaded_signal_root", tmp_path / "uploaded")
    (tmp_path / "builtin").mkdir()
    (tmp_path / "uploaded").mkdir()
    clear_case_sessions()
    created = client.post("/api/patients", json={"name": "Retry Document"})
    assert created.status_code == 200
    patient_id = created.json()["id"]
    docs = client.post(
        f"/api/patients/{patient_id}/documents",
        files=[("files", ("note.txt", b"age 70", "text/plain"))],
    )
    assert docs.status_code == 200
    link = docs.json()["documents"][0]["link"]
    signal_id = f"uploaded:{patient_id}/rec"
    assign_signal(settings.signal_root_resolved, settings.uploaded_signal_root_resolved, patient_id, signal_id)
    start_case_session(
        patient_id=patient_id,
        signal_id=signal_id,
        graph_path="tiny.graphml",
        graph_root=tmp_path,
        signal_root=settings.signal_root_resolved,
        uploaded_root=settings.uploaded_signal_root_resolved,
        load_signal_fn=_meta,
        delineate_fn=lambda _s: iter([{"start_sample": 0, "end_sample": 10}]),
        evaluate_fn=_evaluate,
        assign_fn=lambda _s: {"assignments": []},
        context_tabs_fn=lambda _s, _request: {"tabs": []},
        context_cache_root=tmp_path / "ctx-retry-doc",
        patient_records={"labs": [], "meds": [], "visits": []},
        synchronous=True,
    )
    cache_file = cache / "kb" / "uploaded" / patient_id / "rec_reasoning.pkl"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_bytes(b"cached")
    _flaky_rmtree(monkeypatch)
    first = client.delete(f"/api/patients/{patient_id}/documents", params={"link": link})
    assert first.status_code == 409
    listed = _listed_patient(patient_id)
    assert listed is not None
    assert any(item["link"] == link for item in listed["documents"])
    assert not cache_file.exists()
    second = client.delete(f"/api/patients/{patient_id}/documents", params={"link": link})
    assert second.status_code == 200
    listed = _listed_patient(patient_id)
    assert listed is not None
    assert all(item["link"] != link for item in listed["documents"])
    assert not case_sessions_root().exists() or not any(case_sessions_root().rglob("*"))
