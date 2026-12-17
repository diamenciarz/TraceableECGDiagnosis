"""Turn loop, logging, and turn context (STA-120 / R9)."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from graph_building.context_editing import STATE_MESSAGE_ID
from ecgpipeline.step_records import cost_rows, execution_rows, record_model_call
from reasoning.case_builder import build_case_store
from reasoning.context_editing import (
    REASONING_TASK_ID,
    ReasoningContextEditingMiddleware,
    stub_committed_write_results,
    write_tool_committed,
)
from reasoning.preclose import apply_preclose
from reasoning.run_state import CASE_STORE, LEDGER_STORE, ReasoningRunState, discard_reasoning_run_state
from reasoning.turn_context import turn_context_for_run
from reasoning.harness import ScriptedChatModel
from reasoning.turn_loop import load_package_config, run_turn_loop, stub_decide_tool, stub_write_report_tool
from tests.graph_building.test_context_editing import _apply, _prefix_dump, _text


def _graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Long_QT", type="Diagnosis")
    graph.add_node("qt_interval_lead_V2", type="ECG")
    graph.add_node("long_qt_rule", type="Rule", formula="qt_interval >= 480")
    graph.add_edge("qt_interval_lead_V2", "long_qt_rule", relationship="triggers")
    graph.add_edge("long_qt_rule", "Long_QT", relationship="results_in")
    return graph


def _seed_run(tmp_path: Path) -> ReasoningRunState:
    run = tmp_path / "reason_run"
    state = ReasoningRunState.load(run)
    graph = _graph()
    case = build_case_store(graph, visualization=[], beats=[], signal_id="uploaded:demo/039c")
    with state.write("case") as tx:
        tx.replace(CASE_STORE, case)
    apply_preclose(state, graph=graph, visualization=[], config=load_package_config())
    return state


def test_write_tool_committed_rejects_errors():
    assert not write_tool_committed("Error: status: bad input.")


def test_write_tool_committed_accepts_success():
    assert write_tool_committed("Recorded E1 for Long_QT.")
    assert not write_tool_committed("")


def test_prefix_is_byte_stable_across_state_refresh(tmp_path: Path):
    state = _seed_run(tmp_path)
    try:
        cfg = load_package_config()
        cfg["context_length"] = 1_000_000
        record_model_call(
            state.run_dir, "lead", {"prompt_tokens": 500, "context_length": 1_000_000, "call_id": "seed-1"}
        )
        middleware = ReasoningContextEditingMiddleware(
            state,
            package_dir=Path(__file__).resolve().parents[2] / "data" / "reasoning_agents" / "V8",
            config=cfg,
        )
        original = [
            SystemMessage(content="SYSTEM-RULES", id="reasoning-system"),
            HumanMessage(content="TASK-SENTINEL", id=REASONING_TASK_ID),
        ]
        first = _apply(middleware.before_model({"messages": original}), original)
        assert getattr(first[-1], "id", None) == STATE_MESSAGE_ID
        prefix = _prefix_dump(first)
        with state.write("touch") as tx:
            from graph_building.run_state import thaw

            ledger = thaw(tx.current(LEDGER_STORE))
            rows = dict(ledger.get("rows") or {})
            row = dict(rows.get("Long_QT") or {})
            row["note"] = "agent still working"
            rows["Long_QT"] = row
            ledger["rows"] = rows
            tx.replace(LEDGER_STORE, ledger)
        second_input = [item for item in first if getattr(item, "id", None) != STATE_MESSAGE_ID]
        second = _apply(middleware.before_model({"messages": second_input}), second_input)
        assert _prefix_dump(second) == prefix
        assert _text(first[-1]) != _text(second[-1])
        assert "Case facts" in _text(second[-1])
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_stub_committed_write_replaces_tool_bodies():
    messages = [
        AIMessage(
            content="",
            id="ai-1",
            tool_calls=[
                {
                    "name": "decide",
                    "args": {"diagnosis": "Long_QT", "status": "undetermined"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(content="Recorded E1.", tool_call_id="call-1", name="decide", id="tm-1"),
    ]
    updated, changed = stub_committed_write_results(messages, ["call-1"])
    assert changed
    assert _text(updated[1]).startswith("Cleared decide")
    assert updated[0].tool_calls[0]["args"].get("committed")


from graph_building.cost import RunCostCallback, take_cache_turn_log
from graph_building.context_editing import estimate_lead_request_size
from reasoning.progress import ReasoningProgressLogger


def test_lead_cost_row_includes_request_size(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    state = _seed_run(tmp_path)
    try:
        take_cache_turn_log()
        cfg = load_package_config()
        cfg["context_length"] = 1_000_000
        middleware = ReasoningContextEditingMiddleware(
            state,
            package_dir=Path(__file__).resolve().parents[2] / "data" / "reasoning_agents" / "V8",
            config=cfg,
        )
        original = [
            SystemMessage(content="SYSTEM-RULES", id="reasoning-system"),
            HumanMessage(content="TASK-SENTINEL", id=REASONING_TASK_ID),
        ]
        placed = middleware.before_model({"messages": original}) or {}
        messages = placed.get("messages") or original
        if messages and messages[0].__class__.__name__ == "RemoveMessage":
            messages = list(messages[1:])

        class _NamedTool:
            name = "read_patient"
            description = "Read patient fields."

        class _SizeRequest:
            def __init__(self, tools, msgs, system_message=None):
                self.tools = list(tools)
                self.messages = list(msgs)
                self.system_message = system_message

            def override(self, **kwargs):
                return _SizeRequest(
                    kwargs.get("tools", self.tools),
                    kwargs.get("messages", self.messages),
                    kwargs.get("system_message", self.system_message),
                )

        middleware.wrap_model_call(
            _SizeRequest([_NamedTool()], messages, system_message=original[0]),
            lambda item: item,
        )
        logger = ReasoningProgressLogger(state, print_to_stdout=False)
        callback = RunCostCallback(state.run_dir, "fake-test-model", logger, context_length=1_000_000)
        token_usage = {"prompt_tokens": 4321, "completion_tokens": 9, "cost": 0.01}
        message = SimpleNamespace(tool_calls=[], usage_metadata={}, response_metadata={})
        response = SimpleNamespace(
            llm_output={"token_usage": token_usage},
            generations=[[SimpleNamespace(message=message)]],
        )
        from run_records.context import bound_agent

        with bound_agent(state.run_dir, agent_id="V5", role="lead"):
            callback.on_llm_end(response)
        row = cost_rows(state.run_dir)[0]
        assert row["prompt_tokens"] == 4321
        assert row["role"] == "lead"
        assert row["estimated_tokens"] == estimate_lead_request_size(
            messages,
            [_NamedTool()],
            system_text="SYSTEM-RULES",
        )
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_turn_loop_logs_thought_and_cost_with_fake_model(tmp_path: Path):
    state = _seed_run(tmp_path)
    try:
        responses = [
            AIMessage(
                content="Check evaluability first.",
                tool_calls=[
                    {
                        "name": "read_patient",
                        "args": {"fields": []},
                        "id": "call-read",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Nothing else to do this turn."),
        ]
        fake = ScriptedChatModel(responses=responses)
        config = load_package_config()
        config["max_iterations"] = 5
        result = run_turn_loop(
            state,
            llm=fake,
            model_name="fake-test-model",
            extra_tools=[stub_decide_tool(), stub_write_report_tool()],
            config=config,
            recording_id="uploaded:demo/039c",
            graph_label="run_x/Graph.graphml",
            slot_range="0-10s",
        )
        assert result.turns >= 1
        log_rows = execution_rows(state.run_dir)
        thoughts = [row for row in log_rows if row.get("kind") == "thought"]
        tool_calls = [row for row in log_rows if row.get("kind") == "tool_call"]
        assert thoughts
        assert tool_calls
        replay = turn_context_for_run(state.run_dir, checkpoint=0, turn=0)
        assert replay["checkpoint"] == 0
        assert replay["turn"] == 0
        assert replay["request_recorded"] is True
        assert replay["items"]
    finally:
        discard_reasoning_run_state(state.run_dir)
