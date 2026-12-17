"""STA-97: recoverable propose_tree errors and non-copyable committed-tree arg stubs."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, messages_to_dict

from graph_building.GraphBuilder import GraphBuilder
from graph_building.context_editing import DEFAULT_CLEAR_HIGH_TOKENS, ContextEditingMiddleware
from graph_building.context_offload import call_args_offloaded
from graph_building.tool_args import args_cut_stub
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import SectionRecord
from graph_building.tool_schema import TOOL_SPECS
from tests.graph_building.test_context_editing import _apply, _call, _cost, _pair

S1 = "Book/V2/0"
QUOTE = "ST elevation in lead III exceeds lead II."


def _span(text=QUOTE, section_id=S1, body=QUOTE):
    start = body.find(text)
    assert start >= 0, text
    return {
        "section_id": section_id,
        "source_id": "Book",
        "source_version": "2",
        "section": "Criteria",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }


def _cite():
    return {
        "thoughts": "The section states this criterion.",
        "quote": _span(),
    }


def _bind(graph, body: str = QUOTE) -> None:
    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=body, source_version="2")

    graph.set_section_record_lookup(lookup)


def _diagnosis(node_id: str, **extra):
    return {
        "action": "add",
        "node_id": node_id,
        "type": "Diagnosis",
        "Name": node_id.replace("_", " ").title(),
        "description": node_id,
        **_cite(),
        **extra,
    }


def _tree(*nodes):
    return {"nodes": list(nodes)}


def _bound(tmp_path: Path):
    graph = GraphBuilder()
    _bind(graph)
    graph.set_persist_quotes(False)
    history = NodeHistoryLog(tmp_path, agent_name="test")
    tools = {item.name: item for item in get_history_graph_tools(graph, history, tmp_path)}
    return graph, tools["propose_tree"]


def test_args_cut_stub_is_a_dict_that_names_the_call_and_its_size():
    args = args_cut_stub("propose_tree", "t1", 55)
    assert isinstance(args, dict)
    text = args["args_cut"]
    assert isinstance(text, str)
    assert call_args_offloaded(args)
    assert "_offloaded" not in args
    assert "nodes" not in args
    assert "t1" in text
    assert "55 characters" in text


def test_args_cut_stub_aimessage_serializes_without_pydantic_warnings():
    stub_call = {
        "name": "propose_tree",
        "id": "t1",
        "type": "tool_call",
        "args": args_cut_stub("propose_tree", "t1", 40),
    }
    message = AIMessage(content="committed", id="ai-tree", tool_calls=[stub_call])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        message.model_dump()
        messages_to_dict([message])


def test_duplicate_name_error_keeps_draft_and_does_not_suggest_discard(tmp_path: Path):
    graph, propose = _bound(tmp_path)
    graph.define_diagnosis_node(
        "deep_anterior_t_wave_diagnosis",
        "prior pattern",
        [S1],
        quote=_span(),
        Name="Deep Anterior T-Wave Inversion Pattern",
    )
    message = propose.invoke(
        _tree(
            _diagnosis(
                "wellens_deep_anterior_t_inversion",
                Name="Deep Anterior T-Wave Inversion Pattern",
                description="draft duplicate name",
            )
        )
    )
    assert message.startswith("Nothing written. Draft kept")
    assert "deep_anterior_t_wave_diagnosis" in message
    assert "Deep Anterior T-Wave Inversion Pattern" in message
    assert "modify" in message.lower() or "Reuse" in message
    assert "discard_draft" not in message


def test_propose_tree_schema_says_formula_variables_are_node_labels():
    description = TOOL_SPECS["propose_tree"]["description"]
    assert isinstance(description, str)
    assert "Formula variables must be labels" in description
    assert "inferior_st_elevation" in description


def _tool_call_fingerprint(messages, call_id: str) -> str:
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or []:
            if str(call.get("id") or "") == call_id:
                return json.dumps(call, sort_keys=True, ensure_ascii=False)
    raise AssertionError(f"missing tool call {call_id!r}")


def test_committed_propose_tree_call_bytes_unchanged_until_batch_clear(tmp_path: Path):
    middleware = ContextEditingMiddleware(tmp_path, stub_cleared=True, keep_pairs=2)
    tree_args = {"nodes": [{"node_id": "alpha"}, {"node_id": "beta"}]}
    messages = [
        HumanMessage(content="TASK", id="task"),
        AIMessage(
            content="write",
            id="ai-tree",
            tool_calls=[_call("tree", "propose_tree", tree_args)],
        ),
        ToolMessage(
            content="Wrote 2 nodes, modified 0, 4 edges.",
            tool_call_id="tree",
            name="propose_tree",
            id="tm-tree",
        ),
        *_pair("later", "search"),
    ]
    fingerprint = _tool_call_fingerprint(messages, "tree")

    for prompt in (500, 800, 100_000):
        _cost(tmp_path, prompt)
        update = middleware.before_model({"messages": list(messages)})
        current = messages if update is None else _apply(update, messages)
        assert _tool_call_fingerprint(current, "tree") == fingerprint

    _cost(tmp_path, DEFAULT_CLEAR_HIGH_TOKENS + 5_000)
    cleared = _apply(middleware.before_model({"messages": list(messages)}), messages)
    assert _tool_call_fingerprint(cleared, "tree") == fingerprint
