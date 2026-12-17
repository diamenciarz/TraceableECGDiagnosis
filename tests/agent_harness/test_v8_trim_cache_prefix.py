"""V8 lead: trimming an over-cap kept result must not move the cached prefix.

Real wiring (``create_agent`` + V8 middleware + ``ResilientChatOpenAI`` over an
``httpx.MockTransport``). A tool result far over the per-result cap is trimmed
with TRIM_NOTICE before the cache markers are placed; the next request must
carry the same trimmed bytes, so the prefix up to the last marker is identical.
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
from agent_harness.context_clear import TRIM_NOTICE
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

MODEL = "openai/gpt-test"
WINDOW = 524_288
MODEL_WINDOW = 1_050_000
RESULT_BYTES = 1_500_000
V8_CONFIG = REPO_ROOT / "data" / "graph_building" / "agents" / "V8" / "config.yaml"
NOTICE_HEAD = TRIM_NOTICE.split("{tool}")[0]


def _big(size: int = RESULT_BYTES) -> str:
    unit = json.dumps({"results": [{"section_id": "Doc/1", "answers": "x" * 90}]})
    return (unit * (size // len(unit) + 1))[:size]


def _completion(index: int) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": "working" if index < 3 else "done"}
    if index < 3:
        message["tool_calls"] = [
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {
                    "name": "ask_sections",
                    "arguments": json.dumps({"requests": [{"section_id": f"Doc{index}/1"}]}),
                },
            }
        ]
    return {
        "id": f"chatcmpl-{index}",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [
            {"index": 0, "message": message, "finish_reason": "tool_calls" if index < 3 else "stop"}
        ],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "total_tokens": 1010,
            "prompt_tokens_details": {"cached_tokens": 0},
            "cost": 0.001,
        },
    }


def _flat(messages: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    rows = []
    for m in messages:
        c = m.get("content")
        text = "".join(b.get("text", "") for b in c) if isinstance(c, list) else str(c)
        rows.append((m.get("role"), text, json.dumps(m.get("tool_calls"), sort_keys=True)))
    return rows


def _marked(body: dict[str, Any]) -> list[int]:
    return [
        index
        for index, message in enumerate(body["messages"])
        if isinstance(message.get("content"), list)
        and any(isinstance(b, dict) and "cache_control" in b for b in message["content"])
    ]


def test_over_cap_result_keeps_identical_prefix_up_to_last_marker(tmp_path: Path) -> None:
    prefs = tmp_path / "preferences.json"
    prefs.write_text(json.dumps({"builder_context_tokens": WINDOW}), encoding="utf-8")
    config = yaml.safe_load(V8_CONFIG.read_text(encoding="utf-8"))
    raw: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        raw.append(bytes(request.content))
        return httpx.Response(200, json=_completion(len(raw) - 1))

    llm = ResilientChatOpenAI(
        model=MODEL,
        api_key="test",
        base_url="https://openrouter.test/api/v1",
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
        **builder_context_kwargs(config),
    )
    calls: list[int] = []

    def ask_sections(requests: list) -> str:
        calls.append(1)
        return _big() if len(calls) == 1 else "small result"

    tool = StructuredTool.from_function(
        ask_sections, name="ask_sections", description="Ask sections."
    )
    agent = create_agent(
        llm,
        [tool],
        system_prompt=SystemMessage(content="You are the lead."),
        middleware=[editing],
    )
    agent.invoke({"messages": [HumanMessage(content="Build the graph.")]})

    assert len(raw) == 4
    bodies = [json.loads(item) for item in raw]
    # Request 2 is where the trim happens (the cache cut); requests 3 and 4 are
    # two consecutive requests after it, both carrying the over-cap result.
    cut_turn, first, second = bodies[1], bodies[2], bodies[3]

    def results(body: dict[str, Any]) -> list[str]:
        out = []
        for m in body["messages"]:
            if m.get("role") != "tool":
                continue
            c = m["content"]
            out.append("".join(b.get("text", "") for b in c) if isinstance(c, list) else str(c))
        return out

    # Trimmed once with the notice, then the same text on every later request.
    assert NOTICE_HEAD in results(cut_turn)[0]
    assert all(len(text) < RESULT_BYTES for text in results(second))
    assert results(first)[0] == results(cut_turn)[0]
    assert results(second)[: len(results(first))] == results(first)

    # The first request carries a marker; everything up to its last marker is
    # the same in the next request, and the marker is still present there.
    marked = _marked(first)
    assert marked, "no cache marker in the first over-cap request"
    last = marked[-1]
    # Markers move between turns and only change a message's block form, so
    # compare the content the model sees: role, flattened text, tool calls.
    assert _flat(second["messages"][: last + 1]) == _flat(first["messages"][: last + 1])
    assert last in _marked(second)
    # The tail the first request ended on (just before the state panel) is marked next.
    assert len(first["messages"]) - 2 in _marked(second)
