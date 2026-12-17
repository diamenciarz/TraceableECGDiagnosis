"""V8 lead request prefix is append-only up to the last cache breakpoint."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage

from agent_harness.context import ContextEditingMiddleware
from agent_harness.context_clear import STATE_MESSAGE_ID, assemble_cache_markers
from agent_harness.prompt_cache import (
    configure_prompt_cache,
    enable_worker_tail_cache,
    _CACHE_BREAKPOINT,
    kb_cache_breakpoint,
    set_kb_cache_breakpoint,
)
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from graph_building.paths import COST_FILENAME
from reasoning.context_editing import REASONING_TASK_ID, reasoning_context_kwargs, reasoning_injections
from reasoning.turn_loop import REASONING_SYSTEM_ID, load_package_config
from run_records.context import bound_agent
from tests.agent_harness.test_sta315_prompt_cache import _breakpoint_texts
from tests.reasoning.test_turn_loop import _seed_run
from reasoning.run_state import discard_reasoning_run_state


def _lead_llm() -> ResilientChatOpenAI:
    model = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        extra_body={"cache_control": {"type": "ephemeral"}},
    )
    configure_prompt_cache(model, "run_v8_lead_prefix", isolate=True)
    return model


def _apply(update, original: list) -> list:
    if not update:
        return list(original)
    messages = list(update["messages"])
    if messages and isinstance(messages[0], RemoveMessage):
        return messages[1:]
    return messages


def _pair(call_id: str, name: str, content: str) -> list:
    return [
        AIMessage(
            content="",
            id=f"ai-{call_id}",
            tool_calls=[{
                "name": name,
                "id": call_id,
                "args": {},
                "type": "tool_call",
            }],
        ),
        ToolMessage(content=content, name=name, tool_call_id=call_id, id=f"tm-{call_id}"),
    ]


def _payload_messages_to_breakpoint(payload: dict) -> list:
    messages = list(payload.get("messages") or [])
    last = -1
    for index, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            extras = block.get("extras") or {}
            if (
                "prompt_cache_breakpoint" in block
                or extras.get("prompt_cache_breakpoint")
                or block.get("cache_control") == {"type": "ephemeral"}
            ):
                last = index
    assert last >= 0, payload
    return messages[: last + 1]


def _middleware(state, config: dict) -> ContextEditingMiddleware:
    handoff, state_panel, committed_writes, closed_work = reasoning_injections(
        state, config=config
    )
    return ContextEditingMiddleware(
        state.run_dir,
        handoff=handoff,
        state_panel=state_panel,
        committed_writes=committed_writes,
        closed_work=closed_work,
        context_length=config.get("context_length"),
        **reasoning_context_kwargs(config),
    )


def test_lead_request_prefix_is_byte_identical_through_last_breakpoint(tmp_path: Path) -> None:
    state = _seed_run(tmp_path / "prefix")
    try:
        cfg = load_package_config()
        cfg["context_length"] = 1_000_000
        (state.run_dir / COST_FILENAME).write_text(
            json.dumps({"prompt_tokens": 800, "context_length": 1_000_000}) + "\n",
            encoding="utf-8",
        )
        llm = _lead_llm()
        middleware = _middleware(state, cfg)
        system = SystemMessage(content="Review one recording.", id=REASONING_SYSTEM_ID)
        task = HumanMessage(content="Write the diagnostic ECG report.", id=REASONING_TASK_ID)
        turn_n = [system, task, *_pair("w1", "inspect_diagnosis", '{"diagnoses":["Long_QT"]}')]
        with bound_agent(state.run_dir, agent_id="V8", role="lead"):
            enable_worker_tail_cache(assemble_cache_markers, prefix=[system, task])
            set_kb_cache_breakpoint(None)
            first_placed = _apply(middleware.before_model({"messages": turn_n}), turn_n)
            # before_model must not set the ContextVar: LangGraph runs it in a
            # different context copy than the model node.
            assert _CACHE_BREAKPOINT.get() == ()
            first_ids = list(middleware._cache_breakpoint_ids)
            middleware._apply_cache_context()
            assert list(_CACHE_BREAKPOINT.get()) == first_ids
            first = llm._get_request_payload(first_placed)
            turn_n1 = [
                item
                for item in first_placed
                if getattr(item, "id", None) != STATE_MESSAGE_ID
            ]
            turn_n1.extend(_pair("w2", "wait_for_workers", '{"still_running":1,"done":false}'))
            set_kb_cache_breakpoint(None)
            second_placed = _apply(middleware.before_model({"messages": turn_n1}), turn_n1)
            second_ids = list(middleware._cache_breakpoint_ids)
            middleware._apply_cache_context()
            assert list(_CACHE_BREAKPOINT.get()) == second_ids
            second = llm._get_request_payload(second_placed)
            assert second_ids != first_ids
        first_prefix = _payload_messages_to_breakpoint(first)
        second_messages = list(second.get("messages") or [])
        assert first_prefix
        assert second_messages[: len(first_prefix)] == first_prefix
        assert STATE_MESSAGE_ID not in first_ids
        assert STATE_MESSAGE_ID not in second_ids
        assert REASONING_TASK_ID in first_ids or "prompt-cache-task" in first_ids
        assert "Write the diagnostic ECG report." in _breakpoint_texts(first)
        assert "Write the diagnostic ECG report." in _breakpoint_texts(second)
        assert getattr(first_placed[-1], "id", None) == STATE_MESSAGE_ID
        assert getattr(second_placed[-1], "id", None) == STATE_MESSAGE_ID
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_lead_breakpoints_skip_state_and_mark_stable_hosts(tmp_path: Path) -> None:
    state = _seed_run(tmp_path / "marks")
    try:
        cfg = load_package_config()
        cfg["context_length"] = 1_000_000
        middleware = _middleware(state, cfg)
        system = SystemMessage(content="Review one recording.", id=REASONING_SYSTEM_ID)
        task = HumanMessage(content="Write the diagnostic ECG report.", id=REASONING_TASK_ID)
        messages = [system, task, *_pair("s1", "worker_status", '{"running":2}')]
        with bound_agent(state.run_dir, agent_id="V8", role="lead"):
            enable_worker_tail_cache(assemble_cache_markers, prefix=[system, task])
            set_kb_cache_breakpoint(None)
            placed = _apply(middleware.before_model({"messages": messages}), messages)
            assert _CACHE_BREAKPOINT.get() == ()
            ids = list(middleware._cache_breakpoint_ids)
            middleware._apply_cache_context()
            assert list(_CACHE_BREAKPOINT.get()) == ids
        assert STATE_MESSAGE_ID not in ids
        assert REASONING_TASK_ID in ids
        assert "tm-s1" in ids or "ai-s1" in ids
        assert getattr(placed[-1], "id", None) == STATE_MESSAGE_ID
    finally:
        discard_reasoning_run_state(state.run_dir)
