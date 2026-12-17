"""STA-89: cache markers, frozen prefix, batched clearing. No provider calls."""

from __future__ import annotations

from tests.helpers.step_fixtures import builder_cost_rows

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from ecgpipeline.llm_resilience import kb_cache_breakpoint, set_kb_cache_breakpoint
from graph_building.context_editing import (
    MAX_CACHE_MARKERS,
    STATE_MESSAGE_ID,
    ContextEditingMiddleware,
    assemble_cache_markers,
    clear_to_low_mark,
    opening_cache_host_id,
    priority_clear_candidates,
    tail_cache_host_id,
)
from graph_building.context_offload import call_args_offloaded
from graph_building.tool_args import args_cut_chars, args_cut_stub
from graph_building.cost import RunCostCallback, take_cache_turn_log
from tests.graph_building.test_context_editing import _apply, _call, _cost, _pair, _tool
from tests.graph_building.test_cost import _response


def _ai(call_id: str, name: str, args: dict | None = None, content: str = "go") -> AIMessage:
    return AIMessage(
        content=content,
        id=f"ai-{call_id}",
        tool_calls=[_call(call_id, name, args)],
    )


def test_markers_stable_across_a_non_clearing_turn(tmp_path: Path):
    set_kb_cache_breakpoint(None)
    _cost(tmp_path, 1_000)
    middleware = ContextEditingMiddleware(tmp_path, keep_pairs=3)
    first = [
        SystemMessage(content="sys", id="sys"),
        HumanMessage(content="TASK", id="task"),
        *_pair("a", "search"),
    ]
    after_first = _apply(middleware.before_model({"messages": first}), first)
    first_ids = list(kb_cache_breakpoint())
    assert opening_cache_host_id(after_first) in first_ids
    assert STATE_MESSAGE_ID not in first_ids
    assert len(first_ids) <= MAX_CACHE_MARKERS

    second = [*[item for item in after_first if getattr(item, "id", None) != STATE_MESSAGE_ID], *_pair("b", "search")]
    after_second = _apply(middleware.before_model({"messages": second}), second)
    second_ids = list(kb_cache_breakpoint())
    assert second_ids[0] == first_ids[0]
    assert opening_cache_host_id(after_second) == second_ids[0]
    assert STATE_MESSAGE_ID not in second_ids
    assert len(second_ids) <= MAX_CACHE_MARKERS
    assert tail_cache_host_id(after_second) in second_ids
    assert tail_cache_host_id(after_second) != tail_cache_host_id(after_first)


def test_markers_preserved_across_an_edit(tmp_path: Path):
    set_kb_cache_breakpoint(None)
    _cost(tmp_path, 1_000)
    middleware = ContextEditingMiddleware(
        tmp_path,
        keep_pairs=1,
        clear_high_tokens=50,
        clear_low_tokens=0,
        stub_cleared=True,
    )
    original = [
        SystemMessage(content="sys", id="sys"),
        HumanMessage(content="TASK", id="task"),
        *_pair("old", "search"),
        *_pair("new", "search"),
    ]
    held = _apply(middleware.before_model({"messages": original}), original)
    opening = opening_cache_host_id(held)
    assert opening in kb_cache_breakpoint()

    _cost(tmp_path, 50)
    edited = _apply(middleware.before_model({"messages": held}), held)
    ids = list(kb_cache_breakpoint())
    assert opening in ids
    assert STATE_MESSAGE_ID not in ids
    assert len(ids) <= MAX_CACHE_MARKERS
    assert any(
        isinstance(message, ToolMessage) and message.tool_call_id == "old" and str(message.content).startswith("Cleared")
        for message in edited
    )


def test_dynamic_state_never_carries_a_marker(tmp_path: Path):
    set_kb_cache_breakpoint(None)
    middleware = ContextEditingMiddleware(tmp_path, inject_status=True, inject_memory=True)
    original = [HumanMessage(content="TASK", id="task"), *_pair("a", "search")]
    placed = _apply(middleware.before_model({"messages": original}), original)
    assert getattr(placed[-1], "id", None) == STATE_MESSAGE_ID
    assert STATE_MESSAGE_ID not in kb_cache_breakpoint()
    ids, tail = assemble_cache_markers(placed)
    assert STATE_MESSAGE_ID not in ids
    assert tail != STATE_MESSAGE_ID
    assert len(ids) <= MAX_CACHE_MARKERS


def test_at_most_four_markers_after_many_turns(tmp_path: Path):
    set_kb_cache_breakpoint(None)
    _cost(tmp_path, 1_000)
    middleware = ContextEditingMiddleware(tmp_path, keep_pairs=3)
    messages: list = [
        SystemMessage(content="sys", id="sys"),
        HumanMessage(content="TASK", id="task"),
    ]
    for index in range(8):
        messages = [
            item
            for item in (_apply(middleware.before_model({"messages": messages}), messages))
            if getattr(item, "id", None) != STATE_MESSAGE_ID
        ]
        messages.extend(_pair(f"t{index}", "search"))
        placed = _apply(middleware.before_model({"messages": messages}), messages)
        ids = list(kb_cache_breakpoint())
        assert len(ids) <= MAX_CACHE_MARKERS
        assert STATE_MESSAGE_ID not in ids
        messages = [item for item in placed if getattr(item, "id", None) != STATE_MESSAGE_ID]


def test_batch_clear_waits_for_the_high_mark(tmp_path: Path):
    sid = "book/v9/1"
    ask_body = json.dumps(
        {
            "results": [
                {
                    "section_id": sid,
                    "ok": True,
                    "findings": [{"id": "w1/f1", "statement": "A criterion."}],
                }
            ]
        }
    )
    close_body = json.dumps({"results": [{"section_id": sid, "ok": True, "message": f"Finished {sid}."}]})
    original = [
        HumanMessage(content="TASK", id="task"),
        _ai("ask-1", "ask_sections"),
        _tool("ask-1", "ask_sections", ask_body),
        _ai("fin", "finish_sections", {"section_ids": [sid]}),
        _tool("fin", "finish_sections", close_body),
        *_pair("later", "search"),
    ]
    _cost(tmp_path, 10_000)
    middleware = ContextEditingMiddleware(tmp_path, stub_cleared=True, keep_pairs=1)
    held = _apply(middleware.before_model({"messages": original}), original)
    ask = next(message for message in held if isinstance(message, ToolMessage) and message.tool_call_id == "ask-1")
    assert not str(ask.content).startswith("Cleared")

    _cost(tmp_path, 220_000)
    cleared = _apply(middleware.before_model({"messages": held}), held)
    ask = next(message for message in cleared if isinstance(message, ToolMessage) and message.tool_call_id == "ask-1")
    assert str(ask.content).startswith("Cleared")


def test_clear_priority_order():
    ask_old = json.dumps(
        {
            "results": [
                {
                    "section_id": "book/v9/1",
                    "ok": True,
                    "findings": [{"id": "w1/f1", "statement": "A."}],
                }
            ]
        }
    )
    ask_open = json.dumps(
        {
            "results": [
                {
                    "section_id": "book/v9/2",
                    "ok": True,
                    "findings": [{"id": "w2/f1", "statement": "B."}],
                }
            ]
        }
    )
    close = json.dumps(
        {"results": [{"section_id": "book/v9/1", "ok": True, "message": "Finished book/v9/1."}]}
    )
    tree_args = {"nodes": [{"node_id": "n1"}, {"node_id": "n2"}]}
    messages = [
        HumanMessage(content="TASK", id="task"),
        _ai("ask-done", "ask_sections"),
        _tool("ask-done", "ask_sections", ask_old),
        _ai("tree", "propose_tree", tree_args),
        _tool("tree", "propose_tree", "Wrote 2 nodes, modified 0, 3 edges."),
        _ai("list-1", "list_sections"),
        _tool("list-1", "list_sections", "old list"),
        _ai("list-2", "list_sections"),
        _tool("list-2", "list_sections", "new list"),
        _ai("ask-open", "ask_sections"),
        _tool("ask-open", "ask_sections", ask_open),
        _ai("fin", "finish_sections", {"section_ids": ["book/v9/1"]}),
        _tool("fin", "finish_sections", close),
        *_pair("search-old", "search"),
        *_pair("search-new", "search"),
    ]
    rows = priority_clear_candidates(messages, keep_pairs=1, stub=True)
    kinds = [(priority, call_id, kind) for priority, call_id, kind in rows]
    assert kinds[0] == (0, "ask-done", "result")
    assert (1, "tree", "args") not in kinds
    assert (1, "list-1", "result") in kinds
    assert "ask-open" not in {call_id for _p, call_id, _k in kinds}
    assert (3, "search-old", "result") in kinds
    assert "search-new" not in {call_id for _p, call_id, _k in kinds}


def test_clear_to_low_mark_follows_priority_then_stops():
    tree_args = {"nodes": [{"node_id": "alpha"}, {"node_id": "beta"}]}
    messages = [
        HumanMessage(content="TASK", id="task"),
        _ai("tree", "propose_tree", tree_args, content="write"),
        _tool("tree", "propose_tree", "Wrote 2 nodes, modified 0, 4 edges."),
        _ai("list-1", "list_formulas"),
        _tool("list-1", "list_formulas", "formulas-old " * 40),
        _ai("list-2", "list_formulas"),
        _tool("list-2", "list_formulas", "formulas-new"),
        *_pair("keep", "search"),
    ]
    cleared, removed, cut_id = clear_to_low_mark(
        messages,
        prompt_tokens=50,
        low_tokens=0,
        keep_pairs=1,
        stub=True,
    )
    assert removed[0] == "list-1"
    assert "keep" not in removed
    stubbed = next(message for message in cleared if isinstance(message, AIMessage) and message.id == "ai-tree")
    stub_args = stubbed.tool_calls[0]["args"]
    assert isinstance(stub_args, dict)
    assert stub_args["nodes"][0]["node_id"] == "alpha"
    assert cut_id is not None


def test_args_cut_stub_keeps_tool_call_id_and_size():
    stub = args_cut_stub("propose_tree", "t1", 4821)
    assert call_args_offloaded(stub)
    text = stub["args_cut"]
    assert "propose_tree" in text and "t1" in text
    assert "4821 characters" in text
    assert "read_tool_args" in text
    assert args_cut_chars(stub) == 4821


def test_cost_row_logs_marker_offsets_and_clear_batch(tmp_path: Path):
    set_kb_cache_breakpoint(None)
    take_cache_turn_log()
    _cost(tmp_path, 1_000)
    middleware = ContextEditingMiddleware(tmp_path)
    original = [HumanMessage(content="TASK", id="task"), *_pair("a", "search")]
    _apply(middleware.before_model({"messages": original}), original)
    RunCostCallback(tmp_path, "openai/gpt-6-luna-pro").on_llm_end(_response(cost=0.01))
    row = builder_cost_rows(tmp_path)[-1]
    assert row["cache_marker_count"] == len(row["cache_marker_ids"])
    assert row["cache_marker_count"] <= MAX_CACHE_MARKERS
    assert len(row["cache_marker_offsets"]) == row["cache_marker_count"]
    assert row["cache_clear_batch"] is False
    assert STATE_MESSAGE_ID not in row["cache_marker_ids"]
