"""V8 lead: cache markers set in before_model must reach the OpenRouter request body.

Real wiring: ``create_agent`` + the V8 middleware stack + ``ResilientChatOpenAI``
over an ``httpx.MockTransport``. LangGraph runs ``before_model`` and the model
node in separate context copies, so a ContextVar set only in ``before_model``
never reaches the chat model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool

from agent_harness.context import ContextEditingMiddleware
from agent_harness.prompt_cache import configure_prompt_cache
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from graph_building.cost import RunCostCallback
from tests.helpers.step_fixtures import builder_cost_rows
from graph_building.streaming import run_agent_streaming
from graph_building.v7_context import (
    BuilderCommittedWrites,
    BuilderStatePanel,
    builder_closed_work,
    builder_handoff_policy,
)

MODEL = "openai/gpt-test"


@tool
def list_tasks() -> str:
    """List tasks."""
    return "no tasks"


def _completion(index: int) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": "working" if index < 2 else "done"}
    if index < 2:
        message["tool_calls"] = [
            {
                "id": f"call_{index}",
                "type": "function",
                "function": {"name": "list_tasks", "arguments": "{}"},
            }
        ]
    return {
        "id": f"chatcmpl-{index}",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if index < 2 else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 1000 + index,
            "completion_tokens": 10,
            "total_tokens": 1010 + index,
            "prompt_tokens_details": {"cached_tokens": 0},
            "cost": 0.001,
        },
    }


class _Recorder:
    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.raw: list[bytes] = []
        # Id of the cacheable tail (the message before the dynamic state panel)
        # of every outgoing request, read at the model call.
        self.tail_ids: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.raw.append(bytes(request.content))
        self.bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=_completion(len(self.bodies) - 1))


class _SpyContextEditing(ContextEditingMiddleware):
    recorder: _Recorder

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        self.recorder.tail_ids.append(request.messages[-2].id)
        return super().wrap_model_call(request, handler)

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        self.recorder.tail_ids.append(request.messages[-2].id)
        return await super().awrap_model_call(request, handler)


def _agent(run_path: Path, recorder: _Recorder, *, use_async: bool) -> Any:
    transport = httpx.MockTransport(recorder.handler)
    kwargs: dict[str, Any] = {
        "model": MODEL,
        "api_key": "test",
        "base_url": "https://openrouter.test/api/v1",
        "callbacks": [RunCostCallback(run_path, MODEL)],
    }
    if use_async:
        kwargs["http_async_client"] = httpx.AsyncClient(transport=transport)
    else:
        kwargs["http_client"] = httpx.Client(transport=transport)
    llm = ResilientChatOpenAI(**kwargs)
    configure_prompt_cache(llm, "test-session", isolate=True)
    editing = _SpyContextEditing(
        run_path,
        handoff=builder_handoff_policy(run_path),
        state_panel=BuilderStatePanel(run_path),
        committed_writes=BuilderCommittedWrites(run_path),
        closed_work=builder_closed_work(run_path),
    )
    editing.recorder = recorder
    return create_agent(
        llm,
        [list_tasks],
        system_prompt=SystemMessage(content="You are the lead."),
        middleware=[editing],
    )


def _marked_indexes(body: dict[str, Any]) -> list[int]:
    marked = []
    for index, message in enumerate(body["messages"]):
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(block, dict) and "cache_control" in block for block in content
        ):
            marked.append(index)
    return marked


def _unmarked(message: dict[str, Any]) -> dict[str, Any]:
    copied = json.loads(json.dumps(message))
    content = copied.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                block.pop("cache_control", None)
                block.pop("prompt_cache_breakpoint", None)
    return copied


def _canonical(messages: list[dict[str, Any]]) -> str:
    return json.dumps([_unmarked(m) for m in messages], sort_keys=True)


def _raw_prefix(raw: bytes, tail: int) -> bytes:
    """Serialized request bytes up to (not including) message ``tail``."""
    return raw[: _message_offsets(raw)[tail]]


def _message_offsets(raw: bytes) -> list[int]:
    decoder = json.JSONDecoder()
    text = raw.decode("utf-8")
    start = text.index('"messages"')
    pos = text.index("[", start) + 1
    offsets: list[int] = []
    while True:
        while text[pos] in " ,\n":
            pos += 1
        if text[pos] == "]":
            return offsets
        offsets.append(len(text[:pos].encode("utf-8")))
        _, pos = decoder.raw_decode(text, pos)


def _check(recorder: _Recorder, run_path: Path) -> None:
    bodies = recorder.bodies
    assert len(bodies) == 3
    for n in range(1, len(bodies)):
        previous, current = bodies[n - 1], bodies[n]
        # The last message of every request is the dynamic state panel, rebuilt
        # each turn. The cacheable tail is the message just before it.
        assert previous["messages"][-1]["role"] == "user"
        assert "Tasks:" in str(previous["messages"][-1]["content"])
        tail = len(previous["messages"]) - 2
        # Criterion 2: the previous request's tail carries a cache_control block.
        assert tail in _marked_indexes(current), (
            f"request {n + 1} has no cache_control on request {n}'s tail (index {tail})"
        )
        # Criterion 3: everything through the previous tail is identical.
        assert _canonical(current["messages"][: tail + 1]) == _canonical(
            previous["messages"][: tail + 1]
        )
        # ... and the serialized bytes, markers included, are equal up to the
        # previous tail. The tail itself differs only by the marker this
        # request adds (covered by the canonical comparison above).
        assert _raw_prefix(recorder.raw[n], tail) == _raw_prefix(recorder.raw[n - 1], tail)
        # ... and the marker sits on exactly that tail message in the new request.
        assert "cache_control" in json.dumps(current["messages"][tail], sort_keys=True)
    rows = builder_cost_rows(run_path)
    assert not (run_path / "cost.jsonl").exists()
    assert len(rows) == 3
    # Criterion 4: the cache log of each turn reaches its cost row.
    for n, row in enumerate(rows[1:], start=1):
        # Every row after the first carries the previous request's tail id.
        assert recorder.tail_ids[n - 1] in row["cache_marker_ids"], (n, row["cache_marker_ids"])
    assert len(recorder.tail_ids) == 3
    for row in rows:
        assert row["cache_marker_ids"]
        assert row["cache_marker_count"] == len(row["cache_marker_ids"])
    assert rows[1]["cache_marker_ids"] != rows[0]["cache_marker_ids"] or len(rows[1]["cache_marker_ids"]) > 1


@pytest.mark.parametrize("mode", ["invoke", "stream", "ainvoke", "astream"])
def test_lead_request_bodies_mark_previous_tail(tmp_path: Path, mode: str) -> None:
    import asyncio

    run_path = tmp_path / "run"
    run_path.mkdir()
    recorder = _Recorder()
    agent = _agent(run_path, recorder, use_async=mode.startswith("a"))
    state = {"messages": [("user", "Review the recording.")]}
    if mode == "invoke":
        run_agent_streaming(agent, "Review the recording.", run_path=run_path)
    elif mode == "stream":
        list(agent.stream(state, stream_mode="updates"))
    elif mode == "ainvoke":
        asyncio.run(agent.ainvoke(state))
    else:

        async def drain() -> None:
            async for _ in agent.astream(state, stream_mode="updates"):
                pass

        asyncio.run(drain())
    _check(recorder, run_path)
