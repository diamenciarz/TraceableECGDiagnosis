"""Reasoning run API routes (STA-122 / R12)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from graph_building.continuation import write_continuation, write_progress
from tests.helpers.step_fixtures import write_cost_rows, write_lead_rows
from reasoning.run_state import (
    CASE_STORE,
    CHECKS_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    MEMORY_STORE,
    REPORT_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)
from tests.reasoning.test_reasoning_run_state import _sample_payloads

client = TestClient(app)


@pytest.fixture
def reasoning_root(tmp_path, monkeypatch):
    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    return root


def _seed_fixture_run(root: Path, rel: str = "g1/offline/ds1/run_a") -> Path:
    run_dir = root.joinpath(*rel.split("/"))
    payloads = _sample_payloads()
    state = ReasoningRunState.load(run_dir)
    try:
        with state.write("seed") as tx:
            for name, payload in payloads.items():
                tx.replace(name, payload)
        state.persist()
    finally:
        discard_reasoning_run_state(run_dir)
    write_continuation(run_dir, status="stopped", agent_name="V8", note="fixture")
    write_progress(run_dir, 50.0, note="fixture")
    write_lead_rows(
        run_dir,
        [
            {
                "kind": "tool_call",
                "checkpoint_index": 0,
                "turn": 0,
                "name": "inspect_diagnosis",
                "arguments": {"diagnoses": ["Long_QT"]},
                "title": "inspect",
            },
            {
                "kind": "thought",
                "checkpoint_index": 0,
                "turn": 0,
                "title": "plan",
                "body": "check ledger",
            },
        ],
    )
    write_cost_rows(
        run_dir,
        [
            {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "cached_tokens": 40,
                "cache_write_tokens": 0,
                "usd": 0.002,
                "usd_source": "provider",
                "turn": 0,
                "checkpoint_index": 0,
                "category": "tools",
                "role": "lead",
            }
        ],
    )
    return run_dir


def test_reasoning_run_status_cost_shape(reasoning_root):
    rel = "g1/offline/ds1/run_a"
    _seed_fixture_run(reasoning_root, rel)
    response = client.get(f"/api/reasoning/runs/{rel}")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == rel
    assert data["agent"] == "V8"
    assert data["status"] == "stopped"
    cost = data["cost"]
    assert "points" in cost
    assert cost["prompt_tokens"] == 100
    assert cost["completion_tokens"] == 10
    assert cost["cost_known"] is True
    assert data["history"]["checkpoints"]
    assert data["subagents"]["workers"] == []


def test_reasoning_history_and_turn_context(reasoning_root):
    rel = "g1/offline/ds1/run_a"
    _seed_fixture_run(reasoning_root, rel)
    history = client.get(
        "/api/reasoning/history",
        params={"path": rel, "checkpoint": 0, "from_turn": 0, "to_turn": 100},
    )
    assert history.status_code == 200
    turns = history.json()["turns"]
    assert turns[0]["turn"] == 0
    ctx = client.get(
        "/api/reasoning/turn-context",
        params={"path": rel, "checkpoint": 0, "turn": 0},
    )
    assert ctx.status_code == 200
    assert ctx.json()["checkpoint"] == 0


def test_reasoning_memory_tasks(reasoning_root):
    rel = "g1/offline/ds1/run_a"
    _seed_fixture_run(reasoning_root, rel)
    response = client.get("/api/reasoning/memory", params={"path": rel})
    assert response.status_code == 200
    data = response.json()
    assert data["memory"][0]["note"] == "check QTc"
    assert data["tasks"][0]["id"] == "t1"


def test_reasoning_coverage_ledger_rows(reasoning_root):
    rel = "g1/offline/ds1/run_a"
    _seed_fixture_run(reasoning_root, rel)
    response = client.get("/api/reasoning/coverage", params={"path": rel})
    assert response.status_code == 200
    data = response.json()
    assert data["ledger_rows"]
    row = data["ledger_rows"][0]
    assert row["diagnosis"] == "Long_QT"
    assert row["status"] == "present"
    assert row["decided_by"] == "code"
    assert data["section_visits"]
    visit = data["section_visits"][0]
    assert visit["file_name"] == "Long_QT"
    assert "present:code" in visit["version"]


def test_reasoning_case_excludes_ledger(reasoning_root):
    rel = "g1/offline/ds1/run_a"
    _seed_fixture_run(reasoning_root, rel)
    response = client.get("/api/reasoning/case", params={"path": rel})
    assert response.status_code == 200
    data = response.json()
    assert "rows" not in data
    assert data["candidates"]
    assert data["evaluability"]["analysable_beats"] == 12


def test_reasoning_report_draft_while_running(reasoning_root):
    rel = "g1/offline/ds1/run_a"
    run_dir = _seed_fixture_run(reasoning_root, rel)
    write_continuation(run_dir, status="running", agent_name="V8")
    response = client.get("/api/reasoning/report", params={"path": rel})
    assert response.status_code == 200
    data = response.json()
    assert data["draft"] is True
    assert data["submitted"] is False
    assert "findings" in data["sections"]
    document = data.get("document") or {}
    section_ids = [item.get("id") for item in document.get("sections") or [] if isinstance(item, dict)]
    assert "header_note" in section_ids
    assert "findings" in section_ids


def test_reasoning_decision_changes(reasoning_root):
    rel = "g1/offline/ds1/run_a"
    run_dir = _seed_fixture_run(reasoning_root, rel)
    state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        with state.write("changes") as tx:
            report = dict(state.read().payload(REPORT_STORE))
            report["decision_changes"] = [
                {"diagnosis": "Long_QT", "from": "open", "to": "present", "by": "code"}
            ]
            tx.replace(REPORT_STORE, report)
        state.persist()
    finally:
        discard_reasoning_run_state(run_dir)
    response = client.get("/api/reasoning/decision-changes", params={"path": rel})
    assert response.status_code == 200
    body = response.json()
    assert body["decision_changes"][0]["diagnosis"] == "Long_QT"
    assert body["check_warnings"] == []


def test_reasoning_status_exposes_check_warnings(reasoning_root):
    rel = "g1/offline/ds1/run_a"
    run_dir = _seed_fixture_run(reasoning_root, rel)
    state = ReasoningRunState.load(run_dir, register=False, acquire_lock=False)
    try:
        with state.write("warn") as tx:
            checks = dict(state.read().payload(CHECKS_STORE) or {})
            checks["warnings"] = [
                {
                    "tool": "submit_report",
                    "check": "embeds",
                    "error": "Error: feature: qrs_widht is not a feature. Allowed: qrs_duration.",
                    "count": 3,
                    "downgraded": True,
                }
            ]
            tx.replace(CHECKS_STORE, checks)
        state.persist()
    finally:
        discard_reasoning_run_state(run_dir)
    status = client.get(f"/api/reasoning/runs/{rel}")
    assert status.status_code == 200
    warnings = status.json()["check_warnings"]
    assert warnings[0]["downgraded"] is True
    changes = client.get("/api/reasoning/decision-changes", params={"path": rel})
    assert changes.json()["check_warnings"][0]["check"] == "embeds"


def test_start_requires_loadable_inputs(reasoning_root):
    rel = "g1/offline/empty/new_run"
    response = client.post(
        "/api/reasoning/runs",
        json={
            "agent": "V8",
            "graph_run_key": "g1",
            "kind": "offline",
            "dataset": "empty",
            "name": "new_run",
        },
    )
    assert response.status_code == 409
    detail = str(response.json().get("detail") or "")
    assert "graph" in detail.lower()
    assert "Case store is empty" not in detail


def test_start_stop_with_seeded_case(reasoning_root, monkeypatch):
    rel = "g1/offline/ds1/run_a"
    _seed_fixture_run(reasoning_root, rel)

    def keep_existing(run_dir, **kwargs):
        return ReasoningRunState.for_run(run_dir)

    def noop_executor(*args, **kwargs):
        return None

    monkeypatch.setattr("app.reasoning_service.seed_reasoning_run", keep_existing)
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", noop_executor)
    started = client.post(
        "/api/reasoning/runs",
        json={
            "agent": "V8",
            "graph_run_key": "g1",
            "kind": "offline",
            "dataset": "ds1",
            "name": "run_a",
            "recording_id": "uploaded:x/y",
        },
    )
    assert started.status_code == 200
    assert started.json()["status"] == "running"
    run_id = str(started.json().get("id") or f"{rel}/V8")
    stopped = client.post(f"/api/reasoning/runs/{run_id}/stop", json={"mode": "checkpoint"})
    assert stopped.status_code == 200
    assert stopped.json()["status"] == "stopped"


def test_list_reasoning_agents_includes_v8():
    response = client.get("/api/reasoning/agents")
    assert response.status_code == 200
    names = [item["name"] for item in response.json()["agents"]]
    assert "V8" in names
    assert "V9" in names
    assert "V10" in names
    assert "rules_only" not in names
    assert "V5" not in names
    assert "V6" not in names
    assert "V7" not in names
