"""Turn Context shows the request the model was sent, not the accumulated history."""

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_harness.context_clear import RESET_CONTINUATION_LINE, cleared_tool_stub
from graph_building.context_requests import load_request, record_request
from graph_building.cost import RunCostCallback
from graph_building.progress import RunProgressLogger
from graph_building.turn_context import turn_context_for_run
from tests.helpers.step_fixtures import write_builder_lead_rows, write_lead_rows
from reasoning.turn_context import turn_context_for_run as reasoning_turn_context_for_run

PRE_RESET = "PRE-RESET-SECTION-BODY " * 20
KEPT_RESULT = "KEPT-AFTER-RESET-RESULT"
HANDOFF = "Handoff 1: plan=finish RCA, next=validate_graph."


def _pair(turn: int, call_id: str, name: str, result: str) -> list[dict]:
    return [
        {"kind": "thought", "checkpoint_index": 0, "turn": turn, "body": f"thinking {turn}"},
        {
            "kind": "tool_call",
            "checkpoint_index": 0,
            "turn": turn,
            "name": name,
            "call_id": call_id,
            "body": {"section": turn},
        },
        {
            "kind": "tool_result",
            "checkpoint_index": 0,
            "turn": turn,
            "name": name,
            "call_id": call_id,
            "body": result,
        },
    ]


def _write_log(tmp_path, rows):
    """The builder reads its own ``work/steps``; the reasoning lead's turn rows are its step record."""
    write_builder_lead_rows(tmp_path, rows)
    write_lead_rows(tmp_path, rows)


def _write_run(tmp_path):
    rows = [
        {"kind": "system", "body": "SYSTEM PROMPT"},
        {"kind": "task", "body": "TASK TEXT"},
        *_pair(0, "call_a", "read_findings", PRE_RESET),
        *_pair(1, "call_b", "read_findings", PRE_RESET + "second"),
        *_pair(2, "call_c", "read_findings", KEPT_RESULT),
        *_pair(3, "call_d", "list_sections", "post reset own result"),
    ]
    write_builder_lead_rows(tmp_path, rows)
    seen: set[str] = set()
    stub = cleared_tool_stub("read_findings", PRE_RESET)
    # Turn 2: before the reset. One older result is a cleared stub.
    record_request(
        tmp_path,
        checkpoint=0,
        turn=2,
        seen=seen,
        messages=[
            SystemMessage(content="SYSTEM PROMPT"),
            HumanMessage(content="TASK TEXT", id="builder-task"),
            AIMessage(content="thinking 0", tool_calls=[{"name": "read_findings", "args": {}, "id": "call_a"}]),
            ToolMessage(content=stub, name="read_findings", tool_call_id="call_a"),
            AIMessage(content="thinking 1", tool_calls=[{"name": "read_findings", "args": {}, "id": "call_b"}]),
            ToolMessage(content=PRE_RESET + "second", name="read_findings", tool_call_id="call_b"),
        ],
    )
    # Turn 3: after the reset. Only the kept pair, the task with the
    # continuation line, and the handoff remain.
    record_request(
        tmp_path,
        checkpoint=0,
        turn=3,
        seen=seen,
        messages=[
            SystemMessage(content="SYSTEM PROMPT"),
            HumanMessage(content="TASK TEXT\n\n" + RESET_CONTINUATION_LINE, id="builder-task"),
            HumanMessage(content=HANDOFF, id="builder-state"),
            AIMessage(content="thinking 2", tool_calls=[{"name": "read_findings", "args": {}, "id": "call_c"}]),
            ToolMessage(content=KEPT_RESULT, name="read_findings", tool_call_id="call_c"),
        ],
    )


def _texts(context: dict) -> str:
    parts = [item["text"] for item in context["items"]]
    parts += [notice["text"] for notice in context["notices"]]
    return "\n".join(parts)


def test_post_reset_turn_excludes_pre_reset_history(tmp_path):
    _write_run(tmp_path)
    context = turn_context_for_run(tmp_path, checkpoint=0, turn=3)
    text = _texts(context)
    assert context["request_recorded"] is True
    assert "PRE-RESET-SECTION-BODY" not in text
    assert RESET_CONTINUATION_LINE in text
    assert HANDOFF in text
    assert KEPT_RESULT in text
    # The selected turn's own response follows the request.
    assert "post reset own result" in text
    state = {(row["turn"], row["index"]): row["in_context"] for row in context["membership"]}
    assert state[(0, 2)] is False
    assert state[(1, 2)] is False
    assert state[(2, 2)] is True


def test_pre_reset_turn_shows_cleared_stub_not_full_result(tmp_path):
    _write_run(tmp_path)
    context = turn_context_for_run(tmp_path, checkpoint=0, turn=2)
    text = _texts(context)
    assert cleared_tool_stub("read_findings", PRE_RESET) in text
    assert text.count("PRE-RESET-SECTION-BODY") == 20  # only the uncleared second result
    assert PRE_RESET + "second" in text
    stubbed = [item for item in context["items"] if item["offloaded"]]
    assert len(stubbed) == 1
    assert {(row["turn"], row["index"]): row["in_context"] for row in context["membership"]}[(0, 2)] is False


def test_request_log_writes_each_text_once(tmp_path):
    _write_run(tmp_path)
    lines = (tmp_path / "context_requests.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    texts = [entry["t"] for row in rows for entry in row["messages"] if "t" in entry]
    assert texts.count("SYSTEM PROMPT") == 1
    assert all(PRE_RESET + "second" not in line for line in lines)
    entries, resolved = load_request(tmp_path, 0, 3)
    assert [entry["r"] for entry in entries] == ["system", "human", "human", "ai", "tool"]
    assert "SYSTEM PROMPT" in resolved.values()


def test_cost_callback_records_the_request_it_is_given(tmp_path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    callback = RunCostCallback(tmp_path, "openai/gpt-test", logger, context_length=128000)
    sent = [SystemMessage(content="SYS"), HumanMessage(content="TASK", id="builder-task")]
    callback.on_chat_model_start({}, [sent])
    entries, texts = load_request(tmp_path, logger.checkpoint_index, logger.turn)
    assert [texts[entry["h"]] for entry in entries] == ["SYS", "TASK"]


OFFLOADED_BODY = "LONG-OFFLOADED-SECTION-BODY " * 20
PLACEHOLDER = "[#2 offloaded get_section 560 chars]"


def _write_offload_run(tmp_path):
    rows = [
        {"kind": "system", "body": "SYSTEM PROMPT"},
        {"kind": "task", "body": "TASK TEXT"},
        *_pair(0, "call_a", "get_section", OFFLOADED_BODY),
        *_pair(1, "call_b", "get_section", "still in context"),
        {"kind": "thought", "checkpoint_index": 0, "turn": 2, "body": "next"},
    ]
    _write_log(tmp_path, rows)
    record_request(
        tmp_path,
        checkpoint=0,
        turn=2,
        seen=set(),
        messages=[
            SystemMessage(content="SYSTEM PROMPT"),
            HumanMessage(content="TASK TEXT", id="builder-task"),
            AIMessage(content="thinking 0", tool_calls=[{"name": "get_section", "args": {}, "id": "call_a"}]),
            ToolMessage(content=PLACEHOLDER, name="get_section", tool_call_id="call_a"),
            AIMessage(content="thinking 1", tool_calls=[{"name": "get_section", "args": {}, "id": "call_b"}]),
            ToolMessage(content="still in context", name="get_section", tool_call_id="call_b"),
        ],
    )


def test_offloaded_tool_result_shows_the_placeholder_not_the_full_content(tmp_path):
    _write_offload_run(tmp_path)
    context = turn_context_for_run(tmp_path, checkpoint=0, turn=2)
    text = _texts(context)
    assert "LONG-OFFLOADED-SECTION-BODY" not in text
    assert PLACEHOLDER in text
    assert "still in context" in text
    offloaded = [item for item in context["items"] if item["offloaded"]]
    assert [item["text"] for item in offloaded] == [PLACEHOLDER]
    state = {(row["turn"], row["index"]): row["in_context"] for row in context["membership"]}
    assert state[(0, 2)] is False
    assert state[(1, 2)] is True


def test_turn_without_a_recorded_request_is_not_recorded(tmp_path):
    _write_offload_run(tmp_path)
    context = turn_context_for_run(tmp_path, checkpoint=0, turn=1)
    assert context["request_recorded"] is False
    assert context["items"] == []
    assert context["notices"] == []
    assert context["membership"] == []


def test_reasoning_turn_context_returns_the_recorded_request(tmp_path):
    _write_offload_run(tmp_path)
    context = reasoning_turn_context_for_run(tmp_path, checkpoint=0, turn=2)
    text = _texts(context)
    assert context["request_recorded"] is True
    assert PLACEHOLDER in text
    assert "LONG-OFFLOADED-SECTION-BODY" not in text
    assert "still in context" in text
    assert reasoning_turn_context_for_run(tmp_path, checkpoint=0, turn=1)["request_recorded"] is False


def test_pointer_row_reconstructs_the_pointer_not_the_true_body(tmp_path):
    from agent_harness.duplicate_results import pointer_text

    full = "TRUE-FULL-SECTION-BODY " * 30
    pointer = pointer_text("get_section", "call_a", len(full))
    rows = [
        {"kind": "system", "body": "SYSTEM PROMPT"},
        {"kind": "task", "body": "TASK TEXT"},
        *_pair(0, "call_a", "get_section", full),
        *_pair(1, "call_b", "get_section", full),
        {"kind": "thought", "checkpoint_index": 0, "turn": 2, "body": "next"},
    ]
    rows[-2]["pointer"] = pointer  # call_b's tool_result: true body plus the pointer sent
    _write_log(tmp_path, rows)
    messages = [
        SystemMessage(content="SYSTEM PROMPT"),
        HumanMessage(content="TASK TEXT", id="builder-task"),
        AIMessage(content="thinking 0", tool_calls=[{"name": "get_section", "args": {}, "id": "call_a"}]),
        ToolMessage(content=full, name="get_section", tool_call_id="call_a"),
        AIMessage(content="thinking 1", tool_calls=[{"name": "get_section", "args": {}, "id": "call_b"}]),
        ToolMessage(content=pointer, name="get_section", tool_call_id="call_b"),
    ]
    record_request(tmp_path, checkpoint=0, turn=2, seen=set(), messages=messages)
    for fn in (turn_context_for_run, reasoning_turn_context_for_run):
        context = fn(tmp_path, checkpoint=0, turn=2)
        assert context["request_recorded"] is True
        tools = [item for item in context["items"] if item["kind"] == "tool"]
        assert len(tools) == 2
        first, second = tools
        assert first["text"] == f"[#{first['id']}] {full}"
        assert first["chars"] == len(first["text"]) == len(full) + len(f"[#{first['id']}] ")
        assert second["text"] == f"[#{second['id']}] {pointer}"
        assert second["chars"] == len(pointer) + len(f"[#{second['id']}] ")
        assert full not in second["text"]
