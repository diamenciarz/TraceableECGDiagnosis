"""STA-496: stage-2 clear hysteresis on the real builder context wiring.

Real wiring (``create_agent`` + ``ContextEditingMiddleware`` + builder panel, writes and
closed work + ``ResilientChatOpenAI`` over ``httpx.MockTransport``). No paid model.
The trace keeps a protected floor near the high mark (build 3) and grows each turn.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import yaml
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool

from agent_harness.context import ContextEditingMiddleware
from agent_harness.prompt_cache import configure_prompt_cache
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from ecgpipeline.paths import REPO_ROOT
from graph_building.v7_context import (
    BuilderCommittedWrites,
    BuilderStatePanel,
    builder_closed_work,
    builder_context_kwargs,
    builder_handoff_policy,
)
from run_records.log import read_run_log

MODEL = "openai/gpt-test"
WINDOW = 524_288
MODEL_WINDOW = 1_050_000
TURNS = 60
FLOOR_CALLS = 7
FLOOR_TOKENS = 30_000  # per protected result (under the kept-result cap); 7 x 30k = 210k floor
STEP_TOKENS = 4_000  # growth per turn
BUILD_1_CLEARS = 9
SYSTEM = "You are the lead."
TASK = "Build the graph."
V8_CONFIG = REPO_ROOT / "data" / "graph_building" / "agents" / "V8" / "config.yaml"


def _text(tokens: int, tag: str) -> str:
    return (tag + " " + "x" * 400)[:400] * (tokens // 100)


def _completion(index: int) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": "working" if index < TURNS else "done"}
    if index < TURNS:
        message["tool_calls"] = [
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": "protected" if index < FLOOR_CALLS else "ask_sections", "arguments": json.dumps({"n": index} if index >= FLOOR_CALLS else {})},
            }
        ]
    return {
        "id": f"chatcmpl-{index}",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [
            {"index": 0, "message": message, "finish_reason": "tool_calls" if index < TURNS else "stop"}
        ],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010,
                  "prompt_tokens_details": {"cached_tokens": 0}, "cost": 0.001},
    }


def _run(tmp_path: Path, min_growth: int | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prefs = tmp_path / "preferences.json"
    prefs.write_text(json.dumps({"builder_context_tokens": WINDOW}), encoding="utf-8")
    config = yaml.safe_load(V8_CONFIG.read_text(encoding="utf-8"))
    kwargs = builder_context_kwargs(config)
    kwargs["exclude_tools"] = ["protected"]
    if min_growth is not None:
        kwargs["clear_min_growth_tokens"] = min_growth
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_completion(len(bodies) - 1))

    llm = ResilientChatOpenAI(
        model=MODEL, api_key="test", base_url="https://openrouter.test/api/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    configure_prompt_cache(llm, "test-session", isolate=True)
    editing = ContextEditingMiddleware(
        tmp_path,
        handoff=builder_handoff_policy(tmp_path),
        state_panel=BuilderStatePanel(tmp_path, context_length=MODEL_WINDOW, context_cap_path=prefs),
        committed_writes=BuilderCommittedWrites(tmp_path),
        closed_work=builder_closed_work(tmp_path),
        context_length=MODEL_WINDOW,
        **kwargs,
    )
    seen = {"n": 0}

    def ask_sections(n: int = 0) -> str:
        seen["n"] += 1
        return _text(STEP_TOKENS, f"r{seen['n']}")

    def protected() -> str:
        # Never cleared (excluded tool): seven of these keep the floor near the high mark.
        return _text(FLOOR_TOKENS, "floor")

    tools = [
        StructuredTool.from_function(ask_sections, name="ask_sections", description="Ask."),
        StructuredTool.from_function(protected, name="protected", description="Protected."),
    ]
    editing.set_request_overhead(SYSTEM, tools)
    agent = create_agent(llm, tools, system_prompt=SystemMessage(content=SYSTEM), middleware=[editing])
    agent.invoke({"messages": [HumanMessage(content=TASK)]}, {"recursion_limit": 500})
    events = [e for e in read_run_log(tmp_path) if e.get("event") == "context_cleared" and e.get("stage") == 2]
    return bodies, events


def _prefix(body: dict[str, Any]) -> str:
    """System prompt, tools, and the task message, as sent."""
    first = body["messages"][:2]
    return json.dumps([first, body.get("tools")], sort_keys=True)


def test_clear_count_bounded_and_prefix_unchanged(tmp_path: Path) -> None:
    bodies, events = _run(tmp_path, None)
    assert len(bodies) == TURNS + 1
    # Master clears 50 times on this trace (measured); build 1 cleared 9.
    assert 1 <= len(events) <= BUILD_1_CLEARS
    # Each clear is separated by at least the minimum growth.
    for earlier, later in zip(events, events[1:]):
        assert later["tokens_before"] >= earlier["tokens_after"] + 20_000
    # Cache-stable prefix is byte-identical across every request, clears included.
    assert len({_prefix(body) for body in bodies}) == 1


def test_clear_events_log_tokens_before_and_after(tmp_path: Path) -> None:
    _bodies, events = _run(tmp_path, None)
    assert events
    for event in events:
        assert isinstance(event["tokens_before"], int) and isinstance(event["tokens_after"], int)
        assert event["tokens_before"] >= 220_000
        assert event["tokens_after"] <= event["tokens_before"]
        assert {"removed_tool_call_ids", "removed_count", "kept_count", "clear_batch"} <= set(event)
