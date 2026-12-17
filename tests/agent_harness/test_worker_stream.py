"""STA-281: worker streaming output and events match the master snapshot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agent_harness.worker_stream import stream_worker_messages
from graph_building.control import raise_if_checkpoint_stop, raise_if_stopped
from graph_building.lead_worker import _default_runner

GOLDEN = Path(__file__).resolve().parent / "goldens" / "master_worker_stream.json"
TASK = "Read section Book/V1/1"


class FakeMessage:
    def __init__(
        self,
        *,
        type: str = "ai",
        content: str = "",
        tool_calls: list | None = None,
        name: str = "tool",
        additional_kwargs: dict | None = None,
        id: str | None = None,
        tool_call_id: str | None = None,
    ):
        self.type = type
        self.content = content
        self.tool_calls = tool_calls or []
        self.name = name
        self.additional_kwargs = additional_kwargs or {}
        self.id = id
        self.tool_call_id = tool_call_id


class FakeAgent:
    def __init__(self, updates: list):
        self.updates = updates

    def stream(self, _state, stream_mode="updates"):
        yield from self.updates


class EventLogger:
    def __init__(self) -> None:
        self.events: list[Any] = []

    def consume_llm_turn(self) -> None:
        self.events.append(["consume_llm_turn"])

    def on_thought(self, text: str) -> None:
        self.events.append(["thought", text])

    def on_tool_start(self, name: str, args: Any, call_id: str = "") -> None:
        self.events.append(["tool_start", name, args, call_id])

    def on_tool_end(self, name: str, body: Any, call_id: str = "") -> None:
        self.events.append(["tool_end", name, str(body), call_id])


def mocked_updates() -> list[Any]:
    first = FakeMessage(
        id="ai-1",
        content="I'll open the section next.",
        tool_calls=[{"name": "get_section", "args": {"source_id": "Book/V1/1"}, "id": "c-get"}],
    )
    restamp = FakeMessage(
        id="ai-1",
        content="[#260]",
        tool_calls=[{"name": "get_section", "args": {"source_id": "Book/V1/1"}, "id": "c-get"}],
    )
    return [
        "not-a-dict",
        {"model": "not-a-payload"},
        {"model": {"messages": [first]}},
        {"middleware": {"messages": [restamp]}},
        {
            "tools": {
                "messages": [
                    FakeMessage(type="remove", content="gone", id="rm-1"),
                    FakeMessage(type="system", content="injected system", id="sys-stream"),
                    FakeMessage(
                        type="tool",
                        name="get_section",
                        content="section body",
                        id="tool-1",
                        tool_call_id="c-get",
                    ),
                ]
            }
        },
        {
            "model": {
                "messages": [
                    FakeMessage(type="human", content="should not log as thought", id="hum-1"),
                    FakeMessage(id="ai-2", content="Done with the section."),
                ]
            }
        },
        {
            "tools": {
                "messages": [
                    FakeMessage(
                        type="tool",
                        name="create_checkpoint",
                        content="checkpointed",
                        id="tool-ckpt",
                        tool_call_id="c-ckpt",
                    )
                ]
            }
        },
    ]


def _ser_message(message: Any) -> dict[str, Any]:
    tool_calls = getattr(message, "tool_calls", None) or []
    return {
        "type": getattr(message, "type", None),
        "content": getattr(message, "content", None),
        "id": getattr(message, "id", None),
        "name": getattr(message, "name", None),
        "tool_calls": tool_calls,
        "tool_call_id": getattr(message, "tool_call_id", None),
    }


def _golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_builder_worker_stream_matches_master() -> None:
    golden = _golden()["builder"]
    logger = EventLogger()
    thread = stream_worker_messages(
        FakeAgent(mocked_updates()),
        [HumanMessage(content=TASK)],
        progress_logger=logger,
        raise_if_stopped=raise_if_stopped,
        raise_if_checkpoint_stop=raise_if_checkpoint_stop,
    )
    output = getattr(thread[-1], "content", "") if thread else ""
    assert (output or "") == golden["output"]
    assert [_ser_message(message) for message in thread] == golden["messages"]
    assert logger.events == golden["events"]


def test_reasoning_worker_stream_matches_master() -> None:
    golden = _golden()["reasoning"]
    start = [
        SystemMessage(content="worker system", id="reasoning-worker-system"),
        HumanMessage(content="shared case", id="reasoning-worker-case"),
        HumanMessage(content="diagnose Long_QT", id="reasoning-worker-own"),
    ]
    thread = stream_worker_messages(
        FakeAgent(mocked_updates()),
        start,
        skip_system=True,
        raise_if_stopped=raise_if_stopped,
        raise_if_checkpoint_stop=raise_if_checkpoint_stop,
    )
    assert [_ser_message(message) for message in thread] == golden["messages"]
    assert golden["events"] == []


def test_builder_section_worker_runner_matches_master(monkeypatch) -> None:
    golden = _golden()["builder"]
    logger = EventLogger()

    def fake_create_agent(*_args, **_kwargs):
        return FakeAgent(mocked_updates())

    monkeypatch.setattr("langchain.agents.create_agent", fake_create_agent)
    output, messages = _default_runner(
        model=object(),
        tools=[],
        system_prompt="worker system",
        section_id="Book/V1/1",
        questions=[],
        briefing="brief",
        progress_logger=logger,
        message=TASK,
    )
    assert output == golden["output"]
    assert [_ser_message(message) for message in messages] == golden["messages"]
    assert logger.events == golden["events"]


def test_callers_use_the_shared_loop() -> None:
    root = Path(__file__).resolve().parents[2]
    builder = (root / "src/graph_building/lead_worker.py").read_text(encoding="utf-8")
    reasoning = (root / "src/reasoning/lead_worker.py").read_text(encoding="utf-8")
    assert "from agent_harness.worker_stream import stream_worker_messages" in builder
    assert "from agent_harness.worker_stream import stream_worker_messages" in reasoning
    assert "def _stream_messages(" not in reasoning
    assert "run_agent_streaming(" not in builder.split("def _default_runner", 1)[1].split(
        "def _reserve_worker_ids", 1
    )[0]
