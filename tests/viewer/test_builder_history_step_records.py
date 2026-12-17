"""The run-history view Stan judges builds by renders from a standalone run's step records."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import builder_service
from app.main import app
from graph_building.continuation import write_continuation
from graph_building.run_state import RunState, discard_run_state, persist_run
from graph_building.GraphBuilder import GraphBuilder
from tests.graph_building.test_builder_step_records import SCRIPT, run_scripted_builder

client = TestClient(app)


@pytest.fixture()
def built(tmp_path: Path, monkeypatch) -> str:
    run_id = "run_history_steps"
    run_dir = tmp_path / run_id
    run_scripted_builder(run_dir)
    state = RunState.load(run_dir)
    state.attach_graph(GraphBuilder())
    persist_run(run_dir)
    discard_run_state(run_dir)
    write_continuation(run_dir, status="completed", agent_name="V8")
    monkeypatch.setattr(builder_service, "RUNS_DIR", tmp_path)
    builder_service._STATUS_CACHE.clear()
    yield run_id
    builder_service._STATUS_CACHE.clear()


def test_history_cost_and_subagents_payloads_render_from_step_records(built: str, tmp_path: Path) -> None:
    run_dir = tmp_path / built
    assert not (run_dir / "cost.jsonl").exists() and not (run_dir / "execution_log.jsonl").exists()
    response = client.get("/api/builder/graph-stats", params={"path": f"{built}/Graph.graphml"})
    assert response.status_code == 200
    data = response.json()

    # history: the lead's three turns, from its step record
    assert data["history"]["checkpoints"][0]["turn_count"] == 3
    assert set(data["history"]["checkpoints"][0]["tools"]) == {"get_section", "define_ecg_node"}

    # cost: every model call of every step, with the scripted totals
    cost = data["cost"]
    assert len(cost["points"]) == len(SCRIPT) + 1
    assert cost["prompt_tokens"] == sum(call.prompt for call in SCRIPT) + 50
    assert cost["completion_tokens"] == sum(call.completion for call in SCRIPT)
    assert cost["cost_known"] is False  # one scripted worker call is unpriced
    assert cost["lead_prompt_tokens"] == sum(call.prompt for call in SCRIPT if call.role == "builder") + 50

    # subagents: both workers with their tokens and USD, from the same step records
    workers = {worker["id"]: worker for worker in data["subagents"]["workers"]}
    assert set(workers) == {"worker-1", "worker-2"}
    assert workers["worker-1"]["prompt_tokens"] == 310 + 450
    assert workers["worker-1"]["completion_tokens"] == 40 + 25
    assert workers["worker-1"]["usd"] == pytest.approx(0.0007 + 0.0009)
    assert workers["worker-2"]["prompt_tokens"] == 275
    assert workers["worker-2"]["usd"] is None


def test_history_window_and_turn_context_read_the_lead_record(built: str) -> None:
    window = client.get(
        "/api/builder/history",
        params={"path": f"{built}/Graph.graphml", "checkpoint": 0, "from_turn": 0, "to_turn": 100},
    )
    assert window.status_code == 200
    kinds = [item["kind"] for turn in window.json()["turns"] for item in turn["items"]]
    assert kinds.count("tool_call") == 2 and kinds.count("tool_result") == 2
    context = client.get(
        "/api/builder/turn-context",
        params={"path": f"{built}/Graph.graphml", "checkpoint": 0, "turn": 1},
    )
    assert context.status_code == 200
    assert context.json()["turn"] == 1
    assert context.json()["prompt_tokens"] == SCRIPT[1].prompt


def test_status_stamp_follows_the_step_records(built: str, tmp_path: Path) -> None:
    run_dir = tmp_path / built
    before = builder_service._status_inputs_stamp(run_dir)
    from ecgpipeline import step_records

    step_records.write_record(run_dir / "work", "lead", "tool_result", note="more")
    assert builder_service._status_inputs_stamp(run_dir) != before
