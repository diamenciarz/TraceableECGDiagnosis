"""Shared high-mark clear step on builder and reasoning context-editing middlewares."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.load import load as load_lc
from langchain_core.messages import HumanMessage, SystemMessage

from graph_building.context_editing import ContextEditingMiddleware
from reasoning.context_editing import ReasoningContextEditingMiddleware
from reasoning.run_state import ReasoningRunState, discard_reasoning_run_state
from tests.helpers.step_fixtures import write_cost_rows
from tests.graph_building.test_context_editing import WINDOW, _cost, _events, _pair

_V8 = Path(__file__).resolve().parents[2] / "data" / "reasoning_agents" / "V8"
_RECORDED_FIXTURE = (
    Path(__file__).resolve().parents[1] / "fixtures" / "sta267_context_clear_messages" / "messages.json"
)

_CLEAR_KWARGS = {
    "clear_high_tokens": 100_000,
    "clear_low_tokens": 0,
    "keep_pairs": 1,
    "context_length": WINDOW,
}


def _messages() -> list:
    return [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        *_pair("p1", "search"),
        *_pair("p2", "search"),
        *_pair("p3", "search"),
    ]


def _recorded_messages() -> list:
    payload = json.loads(_RECORDED_FIXTURE.read_text(encoding="utf-8"))
    return [load_lc(item, allowed_objects="messages") for item in payload]


def _run_builder_and_reasoning_clear(
    tmp_path: Path,
    original: list,
) -> tuple[list[list[str]], dict, dict]:
    builder_dir = tmp_path / "builder"
    builder_dir.mkdir()
    _cost(builder_dir, 800_000)
    builder = ContextEditingMiddleware(
        builder_dir,
        stub_cleared=True,
        **_CLEAR_KWARGS,
    )
    builder_hooks: list[list[str]] = []
    builder_on_reset = builder._on_reset

    def _builder_reset(messages, edited):
        builder_hooks.append(list(builder._last_cleared_ids))
        return builder_on_reset(messages, edited)

    builder._on_reset = _builder_reset
    builder._edit(list(original))

    state = ReasoningRunState.load(tmp_path / "reason")
    try:
        # a reasoning run's money rows are step records beside its run folder, not a builder's work/steps
        write_cost_rows(state.run_dir, [{"prompt_tokens": 800_000, "context_length": WINDOW}])
        reasoning = ReasoningContextEditingMiddleware(
            state,
            package_dir=_V8,
            config={
                "context_length": WINDOW,
                "context_editing": {
                    "clear_high_tokens": _CLEAR_KWARGS["clear_high_tokens"],
                    "clear_low_tokens": _CLEAR_KWARGS["clear_low_tokens"],
                    "keep_pairs": _CLEAR_KWARGS["keep_pairs"],
                },
            },
        )
        reasoning_hooks: list[list[str]] = []
        reasoning_on_reset = reasoning._on_reset

        def _reasoning_reset(messages, edited):
            reasoning_hooks.append(list(reasoning._last_cleared_ids))
            return reasoning_on_reset(messages, edited)

        reasoning._on_reset = _reasoning_reset
        reasoning._edit(list(original))

        builder_cleared = _events(builder_dir, "context_cleared")
        reasoning_cleared = _events(state.run_dir, "context_cleared")
        return builder_hooks, reasoning_hooks, builder_cleared[0], reasoning_cleared[0]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_builder_and_reasoning_clear_same_ids_and_run_reset_hooks(tmp_path: Path):
    builder_hooks, reasoning_hooks, builder_event, reasoning_event = _run_builder_and_reasoning_clear(
        tmp_path,
        _messages(),
    )
    assert builder_event["removed_tool_call_ids"] == reasoning_event["removed_tool_call_ids"]
    assert builder_event["removed_tool_call_ids"] == ["p1", "p2"]
    assert builder_hooks == [["p1", "p2"]]
    assert reasoning_hooks == [["p1", "p2"]]


def test_recorded_messages_clear_same_ids_and_run_reset_hooks(tmp_path: Path):
    builder_hooks, reasoning_hooks, builder_event, reasoning_event = _run_builder_and_reasoning_clear(
        tmp_path,
        _recorded_messages(),
    )
    removed = builder_event["removed_tool_call_ids"]
    assert removed
    assert builder_event["removed_tool_call_ids"] == reasoning_event["removed_tool_call_ids"]
    assert builder_hooks == [removed]
    assert reasoning_hooks == [removed]
