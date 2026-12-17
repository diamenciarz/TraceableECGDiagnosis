"""STA-420: every reasoning start goes through the current runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import ui_preferences
from app.main import app
from app.reasoning_service import _execute_run
from reasoning.harness import (
    RBBB_ID,
    STEMI_ID,
    ScriptedChatModel,
    ai_tool_call,
    zero_beat_039c_fixture,
    zero_beat_idle_script,
    zero_beat_submit_script,
)
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state
from run_records.manifest import load_manifest

client = TestClient(app)


@pytest.fixture
def reasoning_root(tmp_path, monkeypatch):
    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    yield root


def _write_case(run_dir: Path, *, signal_id: str, graph_path: str) -> None:
    state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        with state.write("seed") as tx:
            tx.replace(CASE_STORE, {"signal_id": signal_id, "graph_path": graph_path})
        state.persist(label="seed")
    finally:
        discard_reasoning_run_state(run_dir)


def _manifest(run_dir: Path, *, started_at: str | None, status: str = "completed") -> None:
    payload = {
        "run_id": run_dir.name,
        "kind": "reasoning",
        "status": status,
        "metadata": {},
    }
    if started_at is not None:
        payload["started_at"] = started_at
    (run_dir / "run_manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    (run_dir / "continuation.json").write_text(
        json.dumps({"status": status, "agent_name": run_dir.name}),
        encoding="utf-8",
    )


def test_latest_run_ranks_started_at_above_mtime_and_matches_the_case(reasoning_root):
    signal = "uploaded:demo/rec"
    graph = "demo/Graph.graphml"
    older = reasoning_root / "demo" / "uploaded" / "demo" / "rec" / "V10"
    newer = reasoning_root / "demo" / "uploaded" / "demo" / "rec-run-click" / "V9"
    missing = reasoning_root / "demo" / "uploaded" / "demo" / "rec-run-old" / "V8"
    for path in (older, newer, missing):
        path.mkdir(parents=True)
        _write_case(path, signal_id=signal, graph_path=graph)
    _manifest(older, started_at="2026-11-01T00:00:00+00:00")
    _manifest(newer, started_at="2026-11-02T00:00:00+00:00")
    _manifest(missing, started_at=None)
    response = client.get(
        "/api/reasoning/runs/latest",
        params={"graph_path": graph, "recording_id": signal},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["id"].endswith("/rec-run-click/V9")
    assert body["agent"] == "V9"
    assert body["status"] == "completed"

    other = client.get(
        "/api/reasoning/runs/latest",
        params={"graph_path": "other/Graph.graphml", "recording_id": signal},
    )
    assert other.json() is None


def test_failed_start_manifest_does_not_hide_the_original_error(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    finalized: list[str] = []

    def boom(*_args, **_kwargs):
        raise RuntimeError("manifest disk full")

    def fin(*_args, **_kwargs):
        finalized.append("fin")
        raise FileNotFoundError("run_manifest.json")

    monkeypatch.setattr("run_records.manifest.start_manifest", boom)
    monkeypatch.setattr("run_records.manifest.finalize_manifest", fin)
    _execute_run(
        run_dir,
        agent_name="V10",
        recording_id="uploaded:demo/rec",
        graph_label="demo/Graph.graphml",
        slot_range="all",
        operator_goal="",
    )
    assert finalized == []
    note = json.loads((run_dir / "continuation.json").read_text(encoding="utf-8"))
    assert "manifest disk full" in note["note"]
    assert "FileNotFoundError" not in note["note"]


def _release_running_runs() -> None:
    from app.reasoning_service import _LOCK, _RUNS

    with _LOCK:
        _RUNS.clear()


def _start_run(name: str = "prefs") -> dict:
    posted = client.post(
        "/api/reasoning/runs",
        json={
            "graph_run_key": "demo",
            "kind": "uploaded",
            "dataset": "demo",
            "name": name,
            "recording_id": f"uploaded:demo/{name}",
            "graph_path": "demo/Graph.graphml",
            "slot_range": "all",
        },
    )
    assert posted.status_code == 200, posted.text
    return posted.json()


def test_preferences_choose_the_agent_through_the_http_routes(tmp_path, monkeypatch, reasoning_root):
    del reasoning_root
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)
    graph_root, signals, uploaded = _install_recording(tmp_path, monkeypatch, "prefs")
    from app.config import settings

    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(settings, "signal_root", signals)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    try:
        clean = _start_run()
        assert clean["agent"] == "V10"

        stored = client.put("/api/ui-preferences", json={"case_session_reasoning_agent": "V8"})
        assert stored.status_code == 200, stored.text
        fetched = client.get("/api/ui-preferences")
        assert fetched.status_code == 200
        assert fetched.json()["case_session_reasoning_agent"] == "V8"
        assert fetched.json().get("case_session_reasoning_agent_chosen") is not True
        _release_running_runs()
        unchosen = _start_run()
        assert unchosen["agent"] == "V10"

        chosen = client.put(
            "/api/ui-preferences",
            json={"case_session_reasoning_agent": "V9", "case_session_reasoning_agent_chosen": True},
        )
        assert chosen.status_code == 200, chosen.text
        again = client.get("/api/ui-preferences")
        assert again.json()["case_session_reasoning_agent"] == "V9"
        assert again.json()["case_session_reasoning_agent_chosen"] is True
        _release_running_runs()
        picked = _start_run()
        assert picked["agent"] == "V9"

        partial = client.put("/api/ui-preferences", json={"builder_left_ratio": 0.2})
        assert partial.status_code == 200, partial.text
        kept = client.get("/api/ui-preferences")
        assert kept.json()["case_session_reasoning_agent"] == "V9"
        assert kept.json()["case_session_reasoning_agent_chosen"] is True
        _release_running_runs()
        after_partial = _start_run()
        assert after_partial["agent"] == "V9"
    finally:
        _release_running_runs()


def test_in_process_reasoning_run_reports_runtime_running(reasoning_root, tmp_path):
    del tmp_path
    from graph_building.continuation import write_continuation
    from graph_building.run_metadata import note_run_started

    run_dir = reasoning_root / "demo" / "uploaded" / "demo" / "livecheck" / "V10"
    run_dir.mkdir(parents=True)
    write_continuation(run_dir, status="running", agent_name="V10", note="running")
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"status": "running", "elapsed_s": 0}),
        encoding="utf-8",
    )
    note_run_started(run_dir)
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    (run_dir / "reasoning.pid").write_text(
        json.dumps({"pid": holder.pid, "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}),
        encoding="utf-8",
    )
    run_id = "demo/uploaded/demo/livecheck/V10"
    try:
        live = client.get(f"/api/reasoning/runs/{run_id}")
        assert live.status_code == 200, live.text
        assert live.json()["status"] == "running"
        assert live.json()["runtime"]["running"] is True
        assert json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8")).get(
            "segment_started_at"
        )

        holder.kill()
        holder.wait(timeout=5)
        gone = client.get(f"/api/reasoning/runs/{run_id}")
        assert gone.status_code == 200, gone.text
        assert gone.json()["runtime"]["running"] is False

        note_run_started(run_dir)
        (run_dir / "reasoning.pid").unlink()
        from app.reasoning_service import _LOCK, _RUNS

        with _LOCK:
            _RUNS[run_id] = {"id": run_id, "status": "running", "agent": "V10"}
        owned = client.get(f"/api/reasoning/runs/{run_id}")
        assert owned.status_code == 200, owned.text
        assert owned.json()["runtime"]["running"] is True
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=5)
        _release_running_runs()


def test_status_and_continue_do_not_signal_a_live_reasoning_pid(reasoning_root, monkeypatch):
    import traceback

    from app import reasoning_service
    from graph_building.continuation import write_continuation
    from graph_building.run_metadata import note_run_started

    real_kill = os.kill

    def refuse(pid, sig, *_args, **_kwargs):
        caller = traceback.extract_stack()[-2]
        if caller.filename.endswith("reasoning_service.py"):
            raise AssertionError(f"os.kill({pid}, {sig}) from reasoning_service")
        return real_kill(pid, sig)

    monkeypatch.setattr(os, "kill", refuse)
    run_dir = reasoning_root / "demo" / "uploaded" / "demo" / "nosignal" / "V10"
    run_dir.mkdir(parents=True)
    write_continuation(run_dir, status="running", agent_name="V10", note="running")
    (run_dir / "run_manifest.json").write_text(
        json.dumps({"status": "running", "elapsed_s": 0}),
        encoding="utf-8",
    )
    note_run_started(run_dir)
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    (run_dir / "reasoning.pid").write_text(
        json.dumps({"pid": holder.pid, "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}),
        encoding="utf-8",
    )
    run_id = "demo/uploaded/demo/nosignal/V10"
    try:
        live = client.get(f"/api/reasoning/runs/{run_id}")
        assert live.status_code == 200, live.text
        assert live.json()["runtime"]["running"] is True
        continued = client.post(f"/api/reasoning/runs/{run_id}/continue", json={})
        assert continued.status_code == 409, continued.text
        assert holder.poll() is None
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=5)
        _release_running_runs()


def test_agent_picker_list_skips_previews_and_rules_only():
    light = client.get("/api/reasoning/agents", params={"preview": False})
    assert light.status_code == 200, light.text
    assert light.json()["preview"] is False
    assert {item["name"] for item in light.json()["agents"]} == {"V8", "V9", "V10"}
    for agent in light.json()["agents"]:
        assert set(agent) == {"name", "description"}


def _install_recording(tmp_path, monkeypatch, name: str):
    from symptom_detection import delineation_cache as delin_mod
    from app import reasoning_cache as reason_mod
    from symptom_detection import rule_cache as rule_mod
    from symptom_detection.delineation_cache import clear_cache
    from symptom_detection.rule_cache import clear_rule_cache

    graph_root = tmp_path / "graphs"
    uploaded = tmp_path / "uploaded"
    signals = tmp_path / "signals"
    signals.mkdir(exist_ok=True)
    fs = 100
    n_samples = 4000
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    channel = np.zeros(n_samples, dtype=np.float64)
    channel[fs // 2 :: fs] = 1.0
    folder = uploaded / "demo" / name
    folder.mkdir(parents=True)
    np.save(folder / "signal.npy", np.vstack([channel] * 12))
    (folder / "label.json").write_text(
        json.dumps({"fs": fs, "channels": leads, "record_id": name}),
        encoding="utf-8",
    )
    graph_file = graph_root / "demo" / "Graph.graphml"
    graph_file.parent.mkdir(parents=True, exist_ok=True)
    if not graph_file.is_file():
        graph = zero_beat_039c_fixture().graph.copy()
        for _node, data in graph.nodes(data=True):
            if data.get("type") == "Rule":
                data["formula"] = "1 >= 0"
            elif data.get("type") == "ECG":
                data["type"] = "Note"
        nx.write_graphml(graph, graph_file)

    class _Settings:
        graph_root_resolved = graph_root
        signal_root_resolved = signals
        uploaded_signal_root_resolved = uploaded

    monkeypatch.setattr("reasoning.seed._settings", lambda: _Settings())
    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "generated" / "delineation")
    monkeypatch.setattr(rule_mod, "CACHE_DIR", tmp_path / "generated" / "rules")
    monkeypatch.setattr(reason_mod, "CACHE_DIR", tmp_path / "generated" / "reasoning")
    clear_cache()
    clear_rule_cache()
    return graph_root, signals, uploaded


def _submit_all_open_rows():
    """The zero-beat script closes Long_QT. A real seed leaves the other rows open."""
    script = zero_beat_submit_script()
    extra = [
        ai_tool_call(
            "decide",
            {"diagnosis": diagnosis, "status": "undetermined", "missing": ["age"]},
            thought=f"Close {diagnosis}.",
            call_id=f"h-close-{diagnosis}",
        )
        for diagnosis in (STEMI_ID, RBBB_ID)
    ]
    return script[:4] + extra + script[4:]


def test_runtime_run_keeps_manifest_budget_and_writes_the_corrections_snapshot(
    reasoning_root, tmp_path, monkeypatch
):
    graph_root, signals, uploaded = _install_recording(tmp_path, monkeypatch, "spiky")
    from app.config import settings

    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(settings, "signal_root", signals)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    import inspect

    from app import reasoning_service
    from reasoning.context_tabs import IdleContextTabsModel
    from reasoning.qualifier_eval import IdleQualifierEvalModel
    from reasoning.signal_check import IdleSignalCheckModel

    real_load = reasoning_service.load_package_run

    def _load(agent_name: str):
        fn = real_load(agent_name)
        accepted = inspect.signature(fn).parameters

        def run(*args, **kwargs):
            if "signal_check_llm" in accepted and kwargs.get("signal_check_llm") is None:
                kwargs["signal_check_llm"] = IdleSignalCheckModel()
            if "qualifier_eval_llm" in accepted and kwargs.get("qualifier_eval_llm") is None:
                kwargs["qualifier_eval_llm"] = IdleQualifierEvalModel()
            if "context_tabs_llm" in accepted and kwargs.get("context_tabs_llm") is None:
                kwargs["context_tabs_llm"] = IdleContextTabsModel()
            return fn(*args, **kwargs)

        return run

    monkeypatch.setattr(reasoning_service, "load_package_run", _load)
    monkeypatch.setattr(
        "app.reasoning_service.LLM_FACTORY",
        lambda: ScriptedChatModel(responses=list(_submit_all_open_rows())),
    )
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)
    recording = "uploaded:demo/spiky"
    math_first = client.post(
        "/api/signals/evaluate",
        json={"graph_path": "demo/Graph.graphml", "signal_id": recording},
    )
    assert math_first.status_code == 200, math_first.text
    response = client.post(
        "/api/reasoning/runs",
        json={
            "graph_run_key": "demo",
            "kind": "uploaded",
            "dataset": "demo",
            "name": "spiky",
            "recording_id": recording,
            "graph_path": "demo/Graph.graphml",
            "slot_range": "1000-3000",
            "cost_limit_usd": 2.0,
        },
    )
    assert response.status_code == 200, response.text
    run_id = response.json()["id"]
    assert response.json()["agent"] == "V10"
    run_dir = reasoning_root.joinpath(*run_id.split("/"))
    manifest = load_manifest(run_dir)
    assert manifest["kind"] == "reasoning"
    assert manifest.get("started_at")
    meta = manifest.get("metadata") or {}
    assert meta.get("cost_limit_usd") == 2.0
    started = manifest["started_at"]
    case = client.get("/api/reasoning/case", params={"path": run_id})
    assert case.status_code == 200
    assert case.json().get("slot_range") == "1000-3000"
    from app.reasoning_cache import clear_reasoning_cache, load_exact_entry
    from reasoning.run_scope import load_run_scope

    # The run's own agent and the strategy its scope recorded: the exact key, no fallback.
    entry = load_exact_entry(
        recording,
        "demo/Graph.graphml",
        agent_version="V10",
        strategy=str(load_run_scope(run_dir).get("delineation_strategy") or ""),
    )
    assert entry is not None and entry.corrected_values
    clear_reasoning_cache()
    applied = client.post(
        "/api/signals/reason/applied",
        json={"graph_path": "demo/Graph.graphml", "signal_id": recording, "applied": "reasoning"},
    )
    assert applied.status_code == 200, applied.text
    again = client.post(
        "/api/signals/evaluate",
        json={"graph_path": "demo/Graph.graphml", "signal_id": recording},
    )
    assert again.json().get("diagnosis_applied") == "reasoning"
    math = client.post(
        "/api/signals/reason/applied",
        json={"graph_path": "demo/Graph.graphml", "signal_id": recording, "applied": "math"},
    )
    assert math.status_code == 200
    math_view = client.post(
        "/api/signals/evaluate",
        json={"graph_path": "demo/Graph.graphml", "signal_id": recording},
    )
    assert math_view.json().get("diagnosis_applied") == "math"
    continued = client.post(f"/api/reasoning/runs/{run_id}/continue", json={})
    assert continued.status_code == 200, continued.text
    assert load_manifest(run_dir)["started_at"] == started


def _idle_executor(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.reasoning_service.LLM_FACTORY",
        lambda: ScriptedChatModel(responses=list(zero_beat_idle_script())),
    )
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)


def test_cli_window_seeds_the_same_slot_range_as_the_api(
    reasoning_root, tmp_path, monkeypatch, capsys
):
    from app.config import settings
    from ecgpipeline import cli

    graph_root, signals, uploaded = _install_recording(tmp_path, monkeypatch, "spiky")
    _install_recording(tmp_path, monkeypatch, "cliwin")
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(settings, "signal_root", signals)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    _idle_executor(monkeypatch)
    posted = client.post(
        "/api/reasoning/runs",
        json={
            "graph_run_key": "demo",
            "kind": "uploaded",
            "dataset": "demo",
            "name": "spiky",
            "recording_id": "uploaded:demo/spiky",
            "graph_path": "demo/Graph.graphml",
            "slot_range": "1000-3000",
        },
    )
    assert posted.status_code == 200, posted.text
    assert posted.json()["agent"] == "V10"
    api_case = client.get("/api/reasoning/case", params={"path": posted.json()["id"]})
    code = cli.main(
        [
            "signals",
            "reason",
            "--kb",
            "demo/Graph.graphml",
            "--signal",
            "uploaded:demo/cliwin",
            "--window",
            "1000:3000",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    start = captured.out.rfind("\n{")
    payload = json.loads(captured.out[start + 1 :] if start >= 0 else captured.out)
    assert str(payload.get("id") or "").endswith("/V10")
    cli_case = client.get("/api/reasoning/case", params={"path": payload["id"]})
    assert cli_case.status_code == 200, cli_case.text
    assert cli_case.json().get("slot_range") == api_case.json().get("slot_range") == "1000-3000"


def test_missing_patient_values_reach_the_seeded_case(reasoning_root, tmp_path, monkeypatch):
    from app.config import settings
    from app.patient_assignment_cache import save_assignment_cache
    from app.patients import identities_for_signals
    from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state

    graph_root, signals, uploaded = _install_recording(tmp_path, monkeypatch, "spiky")
    monkeypatch.setattr(settings, "graph_root", graph_root)
    monkeypatch.setattr(settings, "signal_root", signals)
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    monkeypatch.setattr(
        "app.patient_assignment_cache.CACHE_DIR",
        tmp_path / "generated" / "patient_assignment_cache",
    )
    _idle_executor(monkeypatch)
    recording = "uploaded:demo/spiky"
    owner_id, _name = identities_for_signals(signals, uploaded)[recording]
    from app.patient_assignment_cache import cached_patient_values

    saved = save_assignment_cache(
        "demo/Graph.graphml",
        owner_id,
        recording,
        [
            {
                "node_name": "age",
                "subject_key": "age",
                "value": 77,
                "datatype": "int",
            }
        ],
    )
    assert cached_patient_values("demo/Graph.graphml", owner_id, recording) == {"age": 77}, saved
    posted = client.post(
        "/api/reasoning/runs",
        json={
            "graph_run_key": "demo",
            "kind": "uploaded",
            "dataset": "demo",
            "name": "spiky",
            "recording_id": recording,
            "graph_path": "demo/Graph.graphml",
            "slot_range": "all",
        },
    )
    assert posted.status_code == 200, posted.text
    run_dir = reasoning_root.joinpath(*posted.json()["id"].split("/"))
    state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        case = state.read().payload(CASE_STORE)
    finally:
        discard_reasoning_run_state(run_dir)
    patient = ((case.get("reads") or {}).get("patient") or {}).get("age") or {}
    assert patient.get("value") == 77


def test_live_run_get_returns_the_started_run_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.live_session import clear_sessions, set_live_root
    from tests.viewer.test_sta414_live_windows import _isolate, _runner_session, _zeros

    _isolate(monkeypatch, tmp_path)
    calls: list[dict] = []

    def runner(request: dict) -> dict:
        calls.append(request)
        return {"id": "live-run-1", "status": "running", "tokens": 0}

    set_live_root(tmp_path / "live")
    clear_sessions()
    try:
        session = _runner_session(tmp_path, runner, reasoning_auto=False)
        session.ingest(_zeros(30))
        assert session.wait_idle()
        posted = client.post(f"/api/live/{session.id}/run")
        assert posted.status_code == 200, posted.text
        assert calls
        assert isinstance(calls[0]["covered_ranges"], list)
        assert "previous_run_id" in calls[0]
        fetched = client.get(f"/api/live/{session.id}")
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["last_reasoning_run_id"] == "live-run-1"
    finally:
        clear_sessions()
        set_live_root(None)
