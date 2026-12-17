"""Case B item 3: once every worker finished and was delivered, the wait result says so.

Real lead tools (``make_worker_lead_tools``), real ``WorkerPool`` attached to the
run config, real worker fan-out and worker index. Only the workers' model is a
``ScriptedChatModel``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_harness.worker_pool import WorkerPool
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.lead_tools import make_worker_lead_tools
from reasoning.run_state import discard_reasoning_run_state
from reasoning.worker_lifecycle import forget_worker_lifecycle
from reasoning.worker_wait import forget_worker_wait
from tests.reasoning.test_sta360_wait_for_workers import _DX, _seed_three
from tests.reasoning.test_sta370_worker_stall import _patch_open_workers, _v7_config

FINAL_JSON = {
    "all_workers_finished": True,
    "finished": 3,
    "failed": 0,
    "undelivered": 0,
    "message": (
        "All 3 workers are finished and every result was already delivered. "
        "Nothing is running. Continue with your decisions."
    ),
}


def _factory(item: str):
    diagnosis = str(item)
    return ScriptedChatModel(
        responses=[
            ai_tool_call(
                "return_result",
                {
                    "verdict": "undetermined",
                    "reasoning": f"{diagnosis} stays open because age is missing.",
                    "concerns": [],
                    "report_snippet": f"{diagnosis} is undetermined.",
                },
                call_id=f"ret-{diagnosis}",
            ),
            ai_stop("done"),
        ]
    )


@pytest.fixture()
def lead_tools(tmp_path: Path, monkeypatch):
    state, graph = _seed_three(tmp_path)
    config = _v7_config()
    pool = WorkerPool.from_config(config)
    assert WorkerPool.attached(config) is pool
    _patch_open_workers(monkeypatch, _factory)
    tools = {
        item.name: item
        for item in make_worker_lead_tools(
            state, graph=graph, agent_name="V8", config=config, llm=object()
        )
    }
    try:
        yield tools, state
    finally:
        pool.shutdown(wait=True)
        forget_worker_wait(state.run_dir)
        forget_worker_lifecycle(state.run_dir)
        discard_reasoning_run_state(state.run_dir)


def _call(tool) -> dict:
    return json.loads(str(tool.invoke({})))


def test_all_done_returns_final_message(lead_tools) -> None:
    tools, _state = lead_tools
    first = _call(tools["wait_for_workers"])
    assert {row["diagnosis"] for row in first["workers"]} == set(_DX)
    assert first["finished"] == 3 and first["failed"] == 0 and first["still_running"] == 0
    assert first["done"] is True
    second = _call(tools["wait_for_workers"])
    assert second == FINAL_JSON
    third = _call(tools["wait_for_workers"])
    assert third == FINAL_JSON


def test_status_after_delivery_gives_the_final_text(lead_tools) -> None:
    tools, _state = lead_tools
    _call(tools["wait_for_workers"])
    assert _call(tools["worker_status"]) == FINAL_JSON


def test_status_is_a_table(lead_tools) -> None:
    tools, state = lead_tools
    from reasoning.worker_wait import _SEEN, _run_key

    _call(tools["wait_for_workers"])
    _SEEN.pop(_run_key(state.run_dir), None)  # the lead has not received them

    table = _call(tools["worker_status"])
    assert "all_workers_finished" not in table
    assert {row["diagnosis"] for row in table["workers"]} == set(_DX)
    assert {row["state"] for row in table["workers"]} == {"done"}
    assert {row["verdict"] for row in table["workers"]} == {"undetermined"}
    assert all(row["last_event_at"] for row in table["workers"])
    assert table["finished"] == 3 and table["failed"] == 0 and table["still_running"] == 0
    # The table carried the results: from now on both tools say everything is delivered.
    assert _call(tools["wait_for_workers"]) == FINAL_JSON
    assert _call(tools["worker_status"]) == FINAL_JSON


def test_undelivered_results_then_final(lead_tools) -> None:
    tools, state = lead_tools
    from reasoning.worker_wait import _SEEN, _run_key

    _call(tools["wait_for_workers"])
    # Two results the lead has not seen yet.
    seen = dict(_SEEN[_run_key(state.run_dir)])
    for worker_id in sorted(seen)[:2]:
        seen.pop(worker_id)
    _SEEN[_run_key(state.run_dir)] = seen

    delivered = _call(tools["wait_for_workers"])
    assert len(delivered["workers"]) == 2
    assert delivered["finished"] == 3 and delivered["still_running"] == 0
    assert delivered["done"] is True
    assert "Nothing is running" in delivered["message"]
    assert _call(tools["wait_for_workers"]) == FINAL_JSON


def test_docstrings_do_not_tell_the_model_not_to_call(lead_tools) -> None:
    tools, _state = lead_tools
    for name in ("wait_for_workers", "worker_status"):
        text = tools[name].description.lower()
        assert "do not call" not in text and "don't call" not in text, name
        assert "all_workers_finished" in text, name
