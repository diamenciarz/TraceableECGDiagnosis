"""Diagnosis Reasoning agent catalog (STA-140)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, SystemMessage

from app.main import app
from app.reasoning_service import HUMAN_PROMPT_PENDING_NOTE, _execute_run
from graph_building.context_offload import STATE_MESSAGE_ID
from reasoning.harness import (
    ZERO_BEAT_SIGNAL_ID,
    ScriptedChatModel,
    zero_beat_039c_fixture,
    zero_beat_idle_script,
)
from reasoning.tool_catalog import lead_tool_names
from tests.reasoning.test_api_dry_run import (
    _inputs_from_fixture,
    _patch_window,
    _run_id,
    _start_body,
)

client = TestClient(app)


@pytest.fixture
def reasoning_root(tmp_path, monkeypatch):
    root = tmp_path / "reasoning_runs"
    root.mkdir()
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", root)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", root)
    yield root
    from app import reasoning_service

    with reasoning_service._LOCK:
        reasoning_service._RUNS.clear()


def _v8_agent(payload: dict) -> dict:
    for item in payload["agents"]:
        if item["name"] == "V8":
            return item
    raise AssertionError("V8 missing from /api/reasoning/agents")


def _prompt(agent: dict, prompt_id: str) -> str:
    return next(item["content"] for item in agent["prompts"] if item["id"] == prompt_id)


def _tool_ids(agent: dict) -> set[str]:
    names: set[str] = set()
    for role in agent.get("tools") or []:
        for group in role.get("groups") or []:
            for tool in group.get("tools") or []:
                names.add(tool["id"])
    return names


def _captured_system_human(messages) -> tuple[str, str]:
    system = ""
    human = ""
    for message in messages:
        text = message.content if isinstance(message.content, str) else str(message.content or "")
        if isinstance(message, SystemMessage) and getattr(message, "id", None) != STATE_MESSAGE_ID and not system:
            system = text
        elif isinstance(message, HumanMessage) and not human:
            human = text
    return system, human


def test_reasoning_agents_v5_system_prompt_is_built():
    response = client.get("/api/reasoning/agents")
    assert response.status_code == 200
    payload = response.json()
    assert payload.get("preview") is True
    agent = _v8_agent(payload)
    assert agent.get("preview") is True
    system = _prompt(agent, "system_prompt")
    assert "{skill_index}" not in system
    assert "case_inputs" in system or "Built-in skills" in system
    human = _prompt(agent, "human_prompt")
    assert HUMAN_PROMPT_PENDING_NOTE in human
    assert "{{recording_id}}" in human


def test_reasoning_agents_v5_preview_fills_human_task():
    response = client.get(
        "/api/reasoning/agents",
        params={
            "recording_id": "uploaded:demo/zero_beat_039c",
            "graph": "demo/Graph.graphml",
            "slot_range": "0-5000",
            "operator_goal": "Focus on QT",
        },
    )
    assert response.status_code == 200
    human = _prompt(_v8_agent(response.json()), "human_prompt")
    assert "uploaded:demo/zero_beat_039c" in human
    assert "demo/Graph.graphml" in human
    assert "0-5000" in human
    assert "Focus on QT" in human
    assert "{{recording_id}}" not in human
    assert HUMAN_PROMPT_PENDING_NOTE not in human


def test_reasoning_agents_v5_tools_match_turn_loop():
    response = client.get("/api/reasoning/agents")
    assert response.status_code == 200
    agent = _v8_agent(response.json())
    listed = _tool_ids(agent)
    expected = set(lead_tool_names("V8"))
    assert listed == expected
    assert "inspect_diagnosis" in listed
    assert "worker_status" in listed
    assert "ask_worker" in listed
    assert "wait_for" in listed
    assert "reopen" in listed
    assert "decide" in listed
    assert "submit_report" in listed


def test_v5_bound_tool_names_do_not_include_quote_tool():
    names = lead_tool_names("V8")
    assert names
    assert all("quote" not in name.lower() for name in names)


def test_reasoning_agents_list_v8_and_rules_only():
    response = client.get("/api/reasoning/agents")
    assert response.status_code == 200
    names = {item["name"] for item in response.json()["agents"]}
    assert names == {"V8", "V9", "V10"}
    listed = lead_tool_names("V8")
    assert "wait_for_workers" in listed
    assert "worker_status" in listed
    assert "decide" in listed


def test_run_agent_docs_match_fake_model_messages(reasoning_root, monkeypatch):
    fixture = zero_beat_039c_fixture()
    _patch_window(monkeypatch, _inputs_from_fixture(fixture, beats=[]))
    holder: dict[str, ScriptedChatModel] = {}

    def factory() -> ScriptedChatModel:
        model = ScriptedChatModel(responses=list(zero_beat_idle_script()))
        holder["model"] = model
        return model

    monkeypatch.setattr("app.reasoning_service.LLM_FACTORY", factory)
    monkeypatch.setattr("app.reasoning_service.RUN_EXECUTOR", _execute_run)

    body = _start_body(recording_id=ZERO_BEAT_SIGNAL_ID)
    body["operator_goal"] = "Review open rows"
    started = client.post("/api/reasoning/runs", json=body)
    assert started.status_code == 200, started.text
    run_id = _run_id(ZERO_BEAT_SIGNAL_ID)

    model = holder["model"]
    assert model.captured_messages
    captured_system, captured_human = _captured_system_human(model.captured_messages[0])
    assert captured_human
    assert captured_system

    docs = client.get(f"/api/reasoning/runs/{run_id}/agent")
    assert docs.status_code == 200, docs.text
    agent = docs.json()
    assert agent.get("preview") is False
    assert _prompt(agent, "system_prompt") == captured_system
    assert _prompt(agent, "human_prompt") == captured_human
    assert "{{recording_id}}" not in _prompt(agent, "human_prompt")
    panel_tools = _tool_ids(agent)
    assert panel_tools
    if model.captured_tool_names:
        assert panel_tools == set(model.captured_tool_names)
    else:
        assert panel_tools == set(lead_tool_names("V8"))
    assert "inspect_diagnosis" in panel_tools
    assert "decide" in panel_tools
