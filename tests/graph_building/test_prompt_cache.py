"""Explicit prompt-cache breakpoint for the knowledge-base builder. No live provider calls."""

from __future__ import annotations

from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from ecgpipeline.llm_resilience import (
    ResilientChatOpenAI,
    configure_builder_prompt_cache,
    set_kb_cache_breakpoint,
)
from graph_building.context_offload import (
    CONTEXT_MESSAGE_ID,
    MEMORY_MESSAGE_ID,
    message_ctx_id,
    ContextOffloadMiddleware,
)
from graph_building.load_agents import AgentLoader


def _bodies(update):
    if update is None:
        return None
    return [item for item in update["messages"] if getattr(item, "id", None) != "__remove_all__"]


def _breakpoint_texts(payload: dict) -> list[str]:
    found: list[str] = []
    for message in payload["messages"]:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and "prompt_cache_breakpoint" in block:
                found.append(str(block.get("text") or ""))
    return found


def _llm() -> ResilientChatOpenAI:
    set_kb_cache_breakpoint(None)
    model = ResilientChatOpenAI(
        model="openai/gpt-6-luna-pro",
        api_key="test",
        extra_body={"cache_control": {"type": "ephemeral"}},
    )
    configure_builder_prompt_cache(model, "run_test")
    return model


def _without_status(messages):
    return [
        item for item in messages
        if getattr(item, "id", None) not in {CONTEXT_MESSAGE_ID, MEMORY_MESSAGE_ID}
    ]


def test_breakpoints_extend_and_offload_keeps_the_head(tmp_path):
    model = _llm()
    assert model.prompt_cache_options == {"mode": "explicit", "ttl": "30m"}
    assert model.model_kwargs["prompt_cache_key"] == "run_test"
    assert "cache_control" not in (model.extra_body or {})
    bare = model._get_request_payload([
        SystemMessage(content="You write the knowledge base.", id="sys"),
        HumanMessage(content="Build the graph from the books.", id="task"),
    ])
    assert bare["prompt_cache_key"] == "run_test"
    assert bare["prompt_cache_options"]["ttl"] == "30m"
    assert "cache_control" not in (bare.get("extra_body") or {})
    assert _breakpoint_texts(bare) == []

    middleware = ContextOffloadMiddleware(tmp_path, context_length=1000)
    system = SystemMessage(content="You write the knowledge base.", id="sys")
    task = HumanMessage(content="Build the graph from the books.", id="task")
    first = _bodies(middleware.before_model({"messages": [system, task]}))
    assert first is not None
    payload = model._get_request_payload(first)
    assert _breakpoint_texts(payload) == ["Build the graph from the books."]
    assert isinstance(task.content, str)
    system_payload = next(item for item in payload["messages"] if item["role"] == "system")
    assert isinstance(system_payload["content"], str)
    assert not any("Context:" in text for text in _breakpoint_texts(payload))

    section = ToolMessage(
        content="section body " * 30,
        name="get_sections",
        tool_call_id="g1",
        id="sec",
    )
    call = AIMessage(
        content="reading",
        id="ai1",
        tool_calls=[{
            "name": "get_sections",
            "id": "g1",
            "args": {"file": "Book"},
            "type": "tool_call",
        }],
    )
    second = _bodies(middleware.before_model({"messages": [*_without_status(first), call, section]}))
    assert second is not None
    extended = _breakpoint_texts(model._get_request_payload(second))
    assert extended[0] == "Build the graph from the books."
    assert any("section body" in text for text in extended)
    assert len(extended) == 2
    assert not any("Context:" in text for text in extended)

    live = next(item for item in second if getattr(item, "tool_call_id", None) == "g1")
    ctx_id = message_ctx_id(live)
    assert ctx_id is not None

    class Empty:
        tool_call = {"name": "offload_context", "id": "off0", "args": {"indexes": [99999]}}
        state = {"messages": second}

    middleware._run_tool(Empty(), lambda request: None)
    assert middleware._cache_cut_id is None
    held = _bodies(middleware.before_model({"messages": second}))
    held_messages = second if held is None else held
    assert _breakpoint_texts(model._get_request_payload(held_messages)) == extended

    extra = ToolMessage(content="node list", name="list_nodes", tool_call_id="n1", id="more")
    again = middleware.before_model({"messages": [*_without_status(held_messages), extra]})
    again_messages = [*_without_status(held_messages), extra] if again is None else _bodies(again)
    grown = _breakpoint_texts(model._get_request_payload(again_messages))
    assert grown[0] == "Build the graph from the books."
    assert any("section body" in text for text in grown)
    assert any("node list" in text for text in grown)
    assert len(grown) == 3

    class Request:
        tool_call = {"name": "offload_context", "id": "off1", "args": {"indexes": [ctx_id]}}
        state = {"messages": again_messages}

    command = middleware._run_tool(Request(), lambda request: None)
    updated = _bodies(command.update)
    assert updated is not None
    moved = _bodies(middleware.before_model({"messages": updated}))
    assert moved is not None
    moved_text = _breakpoint_texts(model._get_request_payload(moved))
    assert moved_text[0] == "Build the graph from the books."
    assert not any("section body" in text for text in moved_text)
    assert any("Offloaded" in text for text in moved_text)
    assert len(moved_text) == 2


def test_stub_stored_does_not_rewrite_the_frozen_prefix(tmp_path):
    middleware = ContextOffloadMiddleware(tmp_path, stub_stored=True)
    middleware._cache_breakpoint_ids = ["marker"]
    early_args = {"nodes": [{"node_name": "stemi", "quote": "x" * 40}]}
    mid_args = {"nodes": [{"node_name": "later", "quote": "y" * 40}]}
    messages = [
        HumanMessage(content="task", id="task"),
        AIMessage(
            content="write early",
            id="ai-early",
            tool_calls=[{"name": "propose_tree", "id": "p1", "type": "tool_call", "args": early_args}],
        ),
        ToolMessage(content="Wrote 1 node EARLY", name="propose_tree", tool_call_id="p1", id="early"),
        AIMessage(content="marker thought", id="marker"),
        AIMessage(
            content="write mid",
            id="ai-mid",
            tool_calls=[{"name": "propose_tree", "id": "p2", "type": "tool_call", "args": mid_args}],
        ),
        ToolMessage(content="Wrote 1 node MID", name="propose_tree", tool_call_id="p2", id="mid"),
        AIMessage(content="now", id="ai-last"),
    ]
    update = middleware.before_model({"messages": messages})
    placed = messages if update is None else _bodies(update)
    by_id = {item.tool_call_id: item for item in placed if isinstance(item, ToolMessage)}
    assert "Wrote 1 node EARLY" in str(by_id["p1"].content)
    assert "offloaded" not in str(by_id["p1"].content)
    assert "offloaded" in str(by_id["p2"].content)
    assert "Wrote 1 node MID" not in str(by_id["p2"].content)
    calls = {}
    for item in placed:
        if isinstance(item, AIMessage):
            for call in item.tool_calls or []:
                calls[call["id"]] = call
    assert calls["p1"]["args"]["nodes"][0]["node_name"] == "stemi"
    assert calls["p2"]["args"].get("_offloaded") is True
    assert "marker" in middleware._cache_breakpoint_ids


def test_kb_loader_drops_automatic_cache_control(monkeypatch):
    class FakeLLM:
        def __init__(self):
            self.extra_body = {"cache_control": {"type": "ephemeral"}}
            self.default_headers = {"X-Title": "KGBuilder"}
            self.model_kwargs = {}
            self.prompt_cache_options = None

    monkeypatch.setattr("graph_building.load_agents.chat_openai", lambda *args, **kwargs: FakeLLM())
    monkeypatch.setattr(
        "graph_building.load_agents.connection_for",
        lambda use_case: SimpleNamespace(openrouter=True),
    )
    monkeypatch.setattr("graph_building.load_agents.load_dotenv", lambda *args, **kwargs: None)
    loader = AgentLoader(run_name="run_cache")
    assert loader.llm.prompt_cache_options == {"mode": "explicit", "ttl": "30m"}
    assert "cache_control" not in (loader.llm.extra_body or {})
    assert loader.llm.model_kwargs["prompt_cache_key"] == "run_cache"
    assert loader.llm.default_headers["X-Session-Id"] == "run_cache"
