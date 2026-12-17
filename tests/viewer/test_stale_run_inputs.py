"""STA-224: a run whose inputs changed must stop and must not write caches."""

from __future__ import annotations

from pathlib import Path

import pytest

from symptom_detection.cache_input_versions import (
    INPUTS_CHANGED_REASON,
    bound_job,
    current,
    invalidate_kb,
    job_still_current,
    record_job,
    registered_jobs,
    reset_for_tests,
    still_current,
    write_if_current,
)
from app.cache_inputs import KB_HASH, KB_ID, SIGNAL_CONTEXT, signal_context_changed
from symptom_detection.delineation_cache import SignalDelineationCache
from app.patient_assignment_cache import (
    load_assignment_cache,
    save_assignment_cache,
)
from app.patients import create_patient, update_signal_context_text
from app.reasoning_cache import (
    disk_path as reasoning_path,
    save_reasoning_cache,
)
from symptom_detection.rule_cache import get_rule_cache, kb_dir, save_rule_cache
from symptom_detection.signal_catalog import CONTEXT_FILENAME, LABEL_FILENAME, SIGNAL_FILENAME
from reasoning.paths import REPORT_MD_FILENAME, reasoning_run_dir


GRAPH = "run_a/Graph.graphml"
STRATEGY = "NeurokitDwt"


@pytest.fixture(autouse=True)
def _reset_versions():
    reset_for_tests()
    yield
    reset_for_tests()


@pytest.fixture
def cache_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    from app import (
        context_tabs_cache,
        patient_assignment_cache,
        reasoning_cache,
    )
    from symptom_detection import delineation_cache, rule_cache
    from reasoning import paths as reasoning_paths

    roots = {
        "assignment": tmp_path / "assignment",
        "rules": tmp_path / "rules",
        "reasoning": tmp_path / "reasoning",
        "runs": tmp_path / "reasoning_runs",
        "tabs": tmp_path / "context_tabs",
        "delineation": tmp_path / "delineation",
    }
    monkeypatch.setattr(patient_assignment_cache, "CACHE_DIR", roots["assignment"])
    monkeypatch.setattr(rule_cache, "CACHE_DIR", roots["rules"])
    monkeypatch.setattr(reasoning_cache, "CACHE_DIR", roots["reasoning"])
    monkeypatch.setattr(reasoning_paths, "REASONING_RUNS_ROOT", roots["runs"])
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", roots["runs"])
    monkeypatch.setattr(context_tabs_cache, "CACHE_DIR", roots["tabs"])
    monkeypatch.setattr(delineation_cache, "CACHE_DIR", roots["delineation"])
    monkeypatch.setattr("app.kb_identity.DELETED_HASHES_PATH", tmp_path / "deleted_kb_hashes.json")
    rule_cache.clear_rule_cache()
    reasoning_cache.clear_reasoning_cache()
    yield roots
    rule_cache.clear_rule_cache()
    reasoning_cache.clear_reasoning_cache()
    context_tabs_cache.clear_memory()


def _recording(root: Path, dataset: str, name: str, context: str) -> None:
    folder = root / dataset / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SIGNAL_FILENAME).write_bytes(b"npy")
    (folder / LABEL_FILENAME).write_text(
        '{"fs": 500, "channels": ["I"], "subject": {}}',
        encoding="utf-8",
    )
    (folder / CONTEXT_FILENAME).write_text(context, encoding="utf-8", newline="\n")


def _rule_entry(signal_id: str, patient_id: str, label: str = "A_rule"):
    delin = SignalDelineationCache(source_mtime=1.0, n_samples=5000)
    entry = get_rule_cache(
        signal_id, GRAPH, 1.0, delin, STRATEGY, patient_id=patient_id,
    )
    entry.store.store(0, {"satisfied_rules": [label], "visualization": []}, 0, 400, [100])
    return entry


def _write_stale_outputs(patient_id: str, signal_id: str, run_dir: Path) -> None:
    from app.reasoning_cache import CACHE_INPUTS

    save_assignment_cache(
        GRAPH,
        patient_id,
        signal_id,
        [{"node_name": "age", "value": 99, "datatype": "number"}],
    )
    from tests.reasoning_cache_helpers import keyed_entry

    save_reasoning_cache(signal_id, kb_dir(GRAPH), keyed_entry(signal_id, GRAPH, log={"report": ["old"]}))
    save_rule_cache(signal_id, kb_dir(GRAPH), _rule_entry(signal_id, patient_id, "stale"))

    def _report() -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / REPORT_MD_FILENAME).write_text("old report", encoding="utf-8")

    write_if_current(CACHE_INPUTS, _report)


def test_current_includes_signal_context_generation_when_case_is_given():
    now = current(graph_path=GRAPH)
    assert now[KB_ID] == "run_a_Graph"
    assert now.get(KB_HASH)
    versions = current(graph_path=GRAPH, patient_id="ward", signal_id="uploaded:ward/ecg1")
    assert versions[KB_ID] == "run_a_Graph"
    assert versions[SIGNAL_CONTEXT] == "0"


def test_unchanged_text_does_not_advance_generation(tmp_path: Path, cache_roots: dict[str, Path]):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    ward = create_patient(builtin, uploaded, "Ward")
    patient_id = ward["id"]
    signal_id = f"uploaded:{patient_id}/ecg1"
    _recording(uploaded, patient_id, "ecg1", "age: 62\n")
    from app.patients import assign_signal

    assign_signal(builtin, uploaded, patient_id, signal_id)
    before = current(graph_path=GRAPH, patient_id=patient_id, signal_id=signal_id)[SIGNAL_CONTEXT]
    update_signal_context_text(builtin, uploaded, patient_id, signal_id, "age: 62\n")
    after = current(graph_path=GRAPH, patient_id=patient_id, signal_id=signal_id)[SIGNAL_CONTEXT]
    assert after == before == "0"


def test_run_started_before_edit_finishing_after_writes_nothing(
    tmp_path: Path,
    cache_roots: dict[str, Path],
):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    ward = create_patient(builtin, uploaded, "Ward")
    patient_id = ward["id"]
    signal_id = f"uploaded:{patient_id}/ecg1"
    _recording(uploaded, patient_id, "ecg1", "age: 62\n")
    from app.patients import assign_signal

    assign_signal(builtin, uploaded, patient_id, signal_id)
    run_dir = reasoning_run_dir(kb_dir(GRAPH), "uploaded", patient_id, "ecg1-run-old")
    snap = record_job(
        kind="reasoning",
        run_id=run_dir.relative_to(cache_roots["runs"]).as_posix(),
        graph_path=GRAPH,
        patient_id=patient_id,
        signal_id=signal_id,
    )
    assert snap.versions[SIGNAL_CONTEXT] == "0"

    saved = update_signal_context_text(builtin, uploaded, patient_id, signal_id, "age: 71\n")
    assert saved["text"] == "age: 71\n"
    assert current(graph_path=GRAPH, patient_id=patient_id, signal_id=signal_id)[SIGNAL_CONTEXT] == "1"
    assert still_current(snap) is False

    with bound_job(snap):
        _write_stale_outputs(patient_id, signal_id, run_dir)

    assert load_assignment_cache(GRAPH, patient_id, signal_id) is None
    assert not reasoning_path(signal_id, kb_dir(GRAPH)).is_file()
    from symptom_detection.rule_cache import disk_path as rule_path

    assert not rule_path(signal_id, kb_dir(GRAPH), patient_id, STRATEGY).is_file()
    assert not run_dir.exists()


def test_run_started_after_edit_saves(
    tmp_path: Path,
    cache_roots: dict[str, Path],
):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    ward = create_patient(builtin, uploaded, "Ward")
    patient_id = ward["id"]
    signal_id = f"uploaded:{patient_id}/ecg1"
    _recording(uploaded, patient_id, "ecg1", "age: 62\n")
    from app.patients import assign_signal

    assign_signal(builtin, uploaded, patient_id, signal_id)
    update_signal_context_text(builtin, uploaded, patient_id, signal_id, "age: 71\n")
    snap = record_job(
        kind="reasoning",
        run_id="run_a/uploaded/%s/ecg1-run-new" % patient_id,
        graph_path=GRAPH,
        patient_id=patient_id,
        signal_id=signal_id,
    )
    assert snap.versions[SIGNAL_CONTEXT] == "1"
    run_dir = reasoning_run_dir(kb_dir(GRAPH), "uploaded", patient_id, "ecg1-run-new")
    with bound_job(snap):
        _write_stale_outputs(patient_id, signal_id, run_dir)
    loaded = load_assignment_cache(GRAPH, patient_id, signal_id)
    assert loaded is not None
    assert loaded["assignments"][0]["value"] == 99
    assert list(cache_roots["reasoning"].glob("*.pkl"))
    assert list(cache_roots["rules"].glob("*.pkl"))
    assert (run_dir / REPORT_MD_FILENAME).is_file()


def test_input_change_stops_only_dependent_runs(
    tmp_path: Path,
    cache_roots: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    from app import reasoning_service

    stops: list[dict[str, str]] = []
    real_stop = reasoning_service.stop_reasoning_run

    def spy(run_id: str, mode: str = "checkpoint", reason: str = "user"):
        stops.append({"run_id": str(run_id), "mode": str(mode), "reason": str(reason)})
        return real_stop(run_id, mode=mode, reason=reason)

    monkeypatch.setattr(reasoning_service, "stop_reasoning_run", spy)

    patient_id = "ward"
    signal_id = "uploaded:ward/ecg1"
    other_signal = "uploaded:ward/other"
    other_patient = "other"
    other_patient_signal = "uploaded:other/ecg1"
    run_dir = reasoning_run_dir(kb_dir(GRAPH), "uploaded", "ward", "ecg1-run-dep")
    run_dir.mkdir(parents=True, exist_ok=True)
    other_dir = reasoning_run_dir(kb_dir(GRAPH), "uploaded", "ward", "other-run")
    other_dir.mkdir(parents=True, exist_ok=True)
    other_patient_dir = reasoning_run_dir(kb_dir(GRAPH), "uploaded", "other", "ecg1-run")
    other_patient_dir.mkdir(parents=True, exist_ok=True)
    dep = record_job(
        kind="reasoning",
        run_id=run_dir.relative_to(cache_roots["runs"]).as_posix(),
        graph_path=GRAPH,
        patient_id=patient_id,
        signal_id=signal_id,
    )
    other = record_job(
        kind="reasoning",
        run_id=other_dir.relative_to(cache_roots["runs"]).as_posix(),
        graph_path=GRAPH,
        patient_id=patient_id,
        signal_id=other_signal,
    )
    stranger = record_job(
        kind="reasoning",
        run_id=other_patient_dir.relative_to(cache_roots["runs"]).as_posix(),
        graph_path=GRAPH,
        patient_id=other_patient,
        signal_id=other_patient_signal,
    )
    analysis = record_job(
        kind="analysis",
        run_id="analysis:uploaded:ward/ecg1",
        graph_path=GRAPH,
        patient_id=patient_id,
        signal_id=signal_id,
    )
    dropped: list[str] = []
    monkeypatch.setattr("symptom_detection.cache_input_versions._DROP_JOB", lambda sid: dropped.append(str(sid)))

    signal_context_changed(patient_id, signal_id)
    assert [row["mode"] for row in stops] == ["immediate"]
    assert [row["reason"] for row in stops] == [INPUTS_CHANGED_REASON]
    assert [row["run_id"] for row in stops] == [dep.run_id]
    assert dropped == [signal_id]
    assert still_current(dep) is False
    assert still_current(other) is True
    assert still_current(stranger) is True
    assert still_current(analysis) is False
    assert other_dir.is_dir()
    assert other_patient_dir.is_dir()


def test_kb_switch_does_not_stop_or_discard(
    tmp_path: Path,
    cache_roots: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    from fastapi.testclient import TestClient

    from app import active_kb, reasoning_service
    from app.config import settings
    from app.main import app

    graph_root = tmp_path / "graphs"
    for relative in (GRAPH, "run_b/Graph.graphml"):
        path = graph_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('<?xml version="1.0"?><graphml></graphml>', encoding="utf-8")
    monkeypatch.setattr(active_kb, "SETTINGS_PATH", tmp_path / "active_kb.json")
    monkeypatch.setattr(settings, "graph_root", graph_root)

    stops: list[str] = []
    monkeypatch.setattr(
        reasoning_service,
        "stop_reasoning_run",
        lambda run_id, mode="checkpoint", reason="user": stops.append(str(run_id)) or {
            "id": run_id,
            "status": "stopped",
            "stop_mode": mode,
        },
    )
    patient_id = "demo"
    signal_id = "uploaded:demo/rec"
    snap = record_job(
        kind="reasoning",
        run_id="run_a/uploaded/demo/rec-run-1",
        graph_path=GRAPH,
        patient_id=patient_id,
        signal_id=signal_id,
    )
    client = TestClient(app)
    switched = client.post("/api/active-kb", json={"path": "run_b/Graph.graphml"})
    assert switched.status_code == 200
    assert switched.json()["kb_id"] != snap.versions[KB_ID]
    assert stops == []
    assert still_current(snap) is True
    assert job_still_current(snap.run_id) is True
    run_dir = reasoning_run_dir(kb_dir(GRAPH), "uploaded", "demo", "rec-run-1")
    with bound_job(snap):
        _write_stale_outputs(patient_id, signal_id, run_dir)
    assert load_assignment_cache(GRAPH, patient_id, signal_id) is not None
    assert (run_dir / REPORT_MD_FILENAME).is_file()


def test_deleted_or_republished_kb_stops_and_discards(
    tmp_path: Path,
    cache_roots: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
):
    from app import reasoning_service

    stops: list[dict[str, str]] = []
    real_stop = reasoning_service.stop_reasoning_run

    def spy(run_id: str, mode: str = "checkpoint", reason: str = "user"):
        stops.append({"run_id": str(run_id), "mode": str(mode), "reason": str(reason)})
        return real_stop(run_id, mode=mode, reason=reason)

    monkeypatch.setattr(reasoning_service, "stop_reasoning_run", spy)
    patient_id = "demo"
    signal_id = "uploaded:demo/rec"
    run_dir = reasoning_run_dir(kb_dir(GRAPH), "uploaded", "demo", "rec-run-1")
    run_dir.mkdir(parents=True, exist_ok=True)
    other_graph = "run_b/Graph.graphml"
    other_dir = reasoning_run_dir(kb_dir(other_graph), "uploaded", "demo", "rec-run-b")
    other_dir.mkdir(parents=True, exist_ok=True)
    snap = record_job(
        kind="reasoning",
        run_id=run_dir.relative_to(cache_roots["runs"]).as_posix(),
        graph_path=GRAPH,
        patient_id=patient_id,
        signal_id=signal_id,
    )
    other = record_job(
        kind="reasoning",
        run_id=other_dir.relative_to(cache_roots["runs"]).as_posix(),
        graph_path=other_graph,
        patient_id=patient_id,
        signal_id=signal_id,
    )
    invalidate_kb(GRAPH)
    assert [row["run_id"] for row in stops] == [snap.run_id]
    assert stops[0]["mode"] == "immediate"
    assert stops[0]["reason"] == INPUTS_CHANGED_REASON
    assert still_current(snap) is False
    assert still_current(other) is True
    with bound_job(snap):
        _write_stale_outputs(patient_id, signal_id, run_dir)
    assert load_assignment_cache(GRAPH, patient_id, signal_id) is None
    assert not reasoning_path(signal_id, kb_dir(GRAPH)).is_file()
    with bound_job(other):
        save_assignment_cache(
            other_graph,
            patient_id,
            signal_id,
            [{"node_name": "age", "value": 40, "datatype": "number"}],
        )
    assert load_assignment_cache(other_graph, patient_id, signal_id) is not None


def test_unbound_writes_still_store(tmp_path: Path, cache_roots: dict[str, Path]):
    save_assignment_cache(
        GRAPH,
        "demo",
        "uploaded:demo/rec",
        [{"node_name": "age", "value": 70, "datatype": "number"}],
    )
    assert load_assignment_cache(GRAPH, "demo", "uploaded:demo/rec")["assignments"][0]["value"] == 70


def test_abort_in_flight_model_closes_http_client():
    from app.reasoning_service import abort_in_flight_model

    class Client:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class Llm:
        def __init__(self) -> None:
            self.client = Client()

    llm = Llm()
    assert abort_in_flight_model(llm) is True
    assert llm.client.closed is True
    assert abort_in_flight_model(None) is False
    assert abort_in_flight_model(object()) is False


def test_immediate_stop_aborts_llm(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from app import reasoning_service
    from graph_building.continuation import write_continuation

    class Client:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class Llm:
        def __init__(self) -> None:
            self.client = Client()

    llm = Llm()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_continuation(run_dir, status="running", agent_name="V8", note="live")
    monkeypatch.setattr(reasoning_service, "_run_dir_for_id", lambda _run_id: run_dir)
    with reasoning_service._LOCK:
        reasoning_service._RUNS["live"] = {
            "id": "live",
            "status": "running",
            "agent": "V5",
            "thread": object(),
            "llm": llm,
        }
    try:
        record_job(
            kind="reasoning",
            run_id="live",
            graph_path=GRAPH,
            patient_id="demo",
            signal_id="uploaded:demo/rec",
        )
        invalidate_kb(GRAPH)
        stopped = reasoning_service.stop_reasoning_run(
            "live", mode="immediate", reason=INPUTS_CHANGED_REASON,
        )
        assert stopped["stop_mode"] == "immediate"
        assert llm.client.closed is True
    finally:
        with reasoning_service._LOCK:
            reasoning_service._RUNS.pop("live", None)


def test_registered_jobs_are_replaced_on_rerecord():
    first = record_job(
        kind="reasoning",
        run_id="same",
        graph_path=GRAPH,
        patient_id="a",
        signal_id="uploaded:a/x",
    )
    second = record_job(
        kind="reasoning",
        run_id="same",
        graph_path=GRAPH,
        patient_id="a",
        signal_id="uploaded:a/x",
    )
    jobs = registered_jobs()
    assert len(jobs) == 1
    assert jobs[0] is second
    assert first.run_id == second.run_id
