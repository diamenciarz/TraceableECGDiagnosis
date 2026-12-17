"""Context editing: clear whole tool pairs, then reset to the task, ledger, note, open work, and last pairs."""

from __future__ import annotations

from tests.helpers.step_fixtures import builder_cost_rows

import json
from pathlib import Path

import yaml
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage

from ecgpipeline.paths import AGENTS_DIR
from graph_building.context_editing import (
    DEFAULT_CLEAR_HIGH_TOKENS,
    DEFAULT_CLEAR_LOW_TOKENS,
    HANDOFF_MESSAGE_ID,
    HANDOFF_RETRY_TURNS,
    LEDGER_MESSAGE_ID,
    OPEN_WORK_MESSAGE_ID,
    PROTECTED_CLEAR_TOOLS,
    RESET_CONTINUATION_LINE,
    RESET_FRACTION,
    SMALL_WINDOW_CLEAR_FRACTION,
    STATE_MESSAGE_ID,
    WARNING_ID,
    WARNING_TEXT,
    ContextEditingMiddleware as _ContextEditingMiddleware,
    clear_bounds,
    clear_closed_section_results,
    clear_old_tool_pairs,
    closed_section_ids,
    estimate_lead_request_size,
    latest_turn_pair_ids,
    reset_trigger_tokens,
)
from graph_building.context_offload import (
    cleared_tool_stub,
    last_context_usage,
)
from tests.helpers.step_fixtures import write_builder_cost_rows
from graph_building.section_ledger import (
    finish_section,
    latest_handoff,
    record_conflict,
    render_handoff,
    render_ledger_view,
    render_open_work,
    start_section,
    write_handoff,
)
from run_records.log import read_run_log

V4 = AGENTS_DIR / "V4"
WINDOW = 1_000_000


def ContextEditingMiddleware(*args, **kwargs):
    """These tests cover the V5 builder, which stubs cleared results."""
    kwargs.setdefault("stub_cleared", True)
    return _ContextEditingMiddleware(*args, **kwargs)


def _cost(run_path: Path, prompt_tokens: int, context_length: int = WINDOW) -> None:
    row = {"prompt_tokens": prompt_tokens, "context_length": context_length}
    write_builder_cost_rows(run_path, [row])


def _call(call_id: str, name: str, args: dict | None = None) -> dict:
    return {"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}


def _ai(call_id: str, name: str, content: str = "") -> AIMessage:
    return AIMessage(content=content, id=f"ai-{call_id}", tool_calls=[_call(call_id, name)])


def _tool(call_id: str, name: str, content: str = "result") -> ToolMessage:
    return ToolMessage(content=content, id=f"tm-{call_id}", tool_call_id=call_id, name=name)


def _pair(call_id: str, name: str, content: str = "") -> list:
    return [_ai(call_id, name, content), _tool(call_id, name, f"body-{call_id}")]


def _apply(update, original: list) -> list:
    if not update:
        return list(original)
    messages = list(update["messages"])
    if messages and isinstance(messages[0], RemoveMessage):
        return messages[1:]
    return messages


def _events(run_path: Path, name: str) -> list[dict]:
    return [row for row in read_run_log(run_path) if row.get("event") == name]


def _call_ids(messages: list) -> list[str]:
    ids: list[str] = []
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                ids.append(str(call.get("id") if isinstance(call, dict) else getattr(call, "id", "")))
        elif isinstance(message, ToolMessage):
            ids.append(str(message.tool_call_id or ""))
    return [item for item in ids if item]


def _text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return str(content)


def _tool_text(messages: list, call_id: str) -> str:
    for message in messages:
        if isinstance(message, ToolMessage) and message.tool_call_id == call_id:
            return _text(message)
    return ""


def _is_cleared(messages: list, call_id: str) -> bool:
    text = _tool_text(messages, call_id)
    return text.startswith("Cleared ")


def test_middleware_mounts_no_offload_tools(tmp_path: Path):
    middleware = ContextEditingMiddleware(tmp_path)
    assert middleware.tools == []
    assert middleware.exclude_tools == frozenset()
    explicit = ContextEditingMiddleware(tmp_path, exclude_tools=[])
    assert explicit.exclude_tools == frozenset()
    named = ContextEditingMiddleware(tmp_path, exclude_tools=["pinned", "  "])
    assert named.exclude_tools == frozenset({"pinned"})


def _state(messages: list):
    return next(message for message in messages if getattr(message, "id", None) == STATE_MESSAGE_ID)


def test_below_trigger_keeps_every_pair(tmp_path: Path):
    _cost(tmp_path, 99_999)
    middleware = ContextEditingMiddleware(
        tmp_path,
        clear_high_tokens=100_000,
        clear_low_tokens=0,
        keep_pairs=1,
    )
    original = [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        *_pair("a", "search"),
        *_pair("b", "search"),
    ]
    messages = _apply(middleware.before_model({"messages": original}), original)
    assert _call_ids(messages) == ["a", "a", "b", "b"]
    assert _events(tmp_path, "context_cleared") == []
    assert _events(tmp_path, "context_compacted") == []
    assert "[#" not in "".join(_text(message) for message in messages)


def test_clearing_removes_whole_pairs_and_keeps_the_last_n(tmp_path: Path):
    turns: list[int] = []
    _cost(tmp_path, 100_000)
    middleware = ContextEditingMiddleware(
        tmp_path,
        clear_high_tokens=100_000,
        clear_low_tokens=0,
        keep_pairs=3,
        exclude_tools=["pinned"],
        on_model_turn=lambda: turns.append(1),
    )
    original = [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        _ai("a", "search"),
        _tool("a", "search"),
        AIMessage(
            content="keep-me",
            id="ai-bc",
            tool_calls=[_call("b", "search"), _call("c", "search")],
        ),
        _tool("b", "search"),
        _tool("c", "search"),
        *_pair("f", "pinned"),
        *_pair("d", "search"),
        *_pair("e", "search"),
        _ai("g", "search", content="unfinished"),
        ToolMessage(content="orphan", id="tm-orphan", tool_call_id="orphan", name="search"),
    ]
    messages = _apply(middleware.before_model({"messages": original}), original)
    assert turns == [1]
    ids = _call_ids(messages)
    for kept in ("a", "b", "c", "f", "d", "e", "g", "orphan"):
        assert kept in ids
    partial = next(message for message in messages if getattr(message, "id", None) == "ai-bc")
    assert _text(partial) == "keep-me"
    assert [call["id"] for call in partial.tool_calls] == ["b", "c"]
    stub_a = next(message for message in messages if isinstance(message, ToolMessage) and message.tool_call_id == "a")
    stub_b = next(message for message in messages if isinstance(message, ToolMessage) and message.tool_call_id == "b")
    full_c = next(message for message in messages if isinstance(message, ToolMessage) and message.tool_call_id == "c")
    assert _text(stub_a).startswith("Cleared search result")
    assert "read_findings" not in _text(stub_a)
    assert _text(stub_b).startswith("Cleared search result")
    assert "read_findings" not in _text(stub_b)
    assert _text(full_c) == "result"
    blob = "".join(_text(message) for message in messages)
    assert "[#" not in blob
    assert any(isinstance(message, SystemMessage) and _text(message) == "SYSTEM-RULES" for message in messages)
    assert any(isinstance(message, HumanMessage) and _text(message) == "TASK-SENTINEL" for message in messages)
    cleared = _events(tmp_path, "context_cleared")
    assert len(cleared) == 1
    assert cleared[0]["removed_tool_call_ids"] == ["a", "b"]
    assert cleared[0]["removed_count"] == 2
    assert cleared[0]["kept_count"] == 4
    assert "event_id" in cleared[0]
    assert "at" in cleared[0]
    again = _apply(middleware.before_model({"messages": messages}), messages)
    assert _call_ids(again) == ids
    assert len(_events(tmp_path, "context_cleared")) == 1


def test_excluded_tool_stays_when_every_other_pair_is_cleared(tmp_path: Path):
    _cost(tmp_path, 100)
    middleware = ContextEditingMiddleware(
        tmp_path,
        clear_high_tokens=100,
        clear_low_tokens=0,
        keep_pairs=0,
        exclude_tools=["pinned"],
    )
    original = [*_pair("old", "search"), *_pair("keep", "pinned")]
    messages = _apply(middleware.before_model({"messages": original}), original)
    assert "old" in _call_ids(messages)
    stub = next(message for message in messages if isinstance(message, ToolMessage) and message.tool_call_id == "old")
    assert _text(stub).startswith("Cleared search result")
    assert "read_findings" not in _text(stub)
    keep = next(message for message in messages if isinstance(message, ToolMessage) and message.tool_call_id == "keep")
    assert _text(keep) == "body-keep"
    assert _call_ids(messages).count("keep") == 2
    cleared = _events(tmp_path, "context_cleared")
    assert cleared[0]["removed_tool_call_ids"] == ["old"]
    assert cleared[0]["removed_count"] == 1
    assert cleared[0]["kept_count"] == 1


def test_compaction_warns_then_resets_to_task_and_ledger(tmp_path: Path):
    _cost(tmp_path, 800_000)
    middleware = ContextEditingMiddleware(
        tmp_path,
        clear_high_tokens=100_000,
        clear_low_tokens=0,
        keep_pairs=1,
        inject_status=True,
        context_length=WINDOW,
    )
    original = [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        *_pair("p1", "search"),
        *_pair("p2", "search"),
        *_pair("p3", "search"),
    ]
    warned = _apply(middleware.before_model({"messages": original}), original)
    warning = next(message for message in warned if getattr(message, "id", None) == WARNING_ID)
    assert _text(warning) == WARNING_TEXT
    assert any(_text(message) == "SYSTEM-RULES" for message in warned if isinstance(message, SystemMessage))
    assert any(_text(message) == "TASK-SENTINEL" for message in warned)
    assert "p3" in _call_ids(warned)
    assert "p1" in _call_ids(warned)
    assert "p2" in _call_ids(warned)
    stub_p1 = next(message for message in warned if isinstance(message, ToolMessage) and message.tool_call_id == "p1")
    assert _text(stub_p1).startswith("Cleared search result")
    full_p3 = next(message for message in warned if isinstance(message, ToolMessage) and message.tool_call_id == "p3")
    assert _text(full_p3) == "body-p3"
    assert getattr(warning, "id", None) != LEDGER_MESSAGE_ID
    context = _state(warned)
    assert "Ledger:" in _text(context)
    assert "Coverage" not in _text(context)
    assert "Book:" not in _text(context)
    cleared = _events(tmp_path, "context_cleared")
    assert len(cleared) == 1
    assert cleared[0]["removed_tool_call_ids"] == ["p1", "p2"]
    assert _events(tmp_path, "context_compacted") == []

    start_section(tmp_path, "Pkg/V1/1", ["What is recorded?"])
    finish_section(tmp_path, "Pkg/V1/1", ["n1"], "Digest line.")
    recorded = write_handoff(
        tmp_path,
        "Keep the current plan.",
        "Finish the open section.",
        ["which name to keep"],
    )
    assert recorded.startswith("Recorded hand-off")
    _cost(tmp_path, 10)
    reset = _apply(middleware.before_model({"messages": warned}), warned)
    assert all(getattr(message, "id", None) != WARNING_ID for message in reset)
    systems = [message for message in reset if isinstance(message, SystemMessage)]
    assert [_text(message) for message in systems] == ["SYSTEM-RULES"]
    task = next(message for message in reset if getattr(message, "id", None) == "task")
    assert _text(task) == "TASK-SENTINEL\n\n" + RESET_CONTINUATION_LINE
    state = _state(reset)
    view = render_ledger_view(tmp_path)
    assert "Ledger:" in _text(state)
    assert "Pkg:" in _text(state)
    assert "done=1" in _text(state)
    assert view.splitlines()[0] in _text(state)
    assert "Digest line." not in _text(state)
    assert render_handoff(latest_handoff(tmp_path)) in _text(state)
    assert "Keep the current plan." in _text(state)
    assert "Finish the open section." in _text(state)
    assert "which name to keep" in _text(state)
    assert render_open_work(tmp_path) in _text(state)
    assert "Current sections: none." in _text(state)
    assert "What is recorded?" not in _text(state)
    kept_tools = [message for message in reset if isinstance(message, ToolMessage)]
    assert [(message.tool_call_id, _text(message)) for message in kept_tools] == [("p3", "body-p3")]
    kept_ai = [message for message in reset if isinstance(message, AIMessage)]
    assert len(kept_ai) == 1
    assert _text(kept_ai[0]) == ""
    assert [call["id"] for call in kept_ai[0].tool_calls] == ["p3"]
    order = [
        getattr(message, "id", None)
        for message in reset
        if getattr(message, "id", None) in {STATE_MESSAGE_ID, "ai-p3", "tm-p3"}
    ]
    assert order == ["ai-p3", "tm-p3", STATE_MESSAGE_ID]
    assert "Ledger:" in _text(state)
    assert "Last graph write:" in _text(state)
    assert "Tasks:" in _text(state)
    assert "Graph:" in _text(state)
    assert "Coverage" not in _text(state)
    blob = "".join(_text(message) for message in reset)
    assert "[#" not in blob
    compacted = _events(tmp_path, "context_compacted")
    assert len(compacted) == 1
    assert compacted[0]["handoff"] is True
    assert "summary" not in compacted[0]
    assert compacted[0]["removed_tool_call_ids"] == ["p1", "p2"]
    assert compacted[0]["removed_count"] == 2
    assert compacted[0]["kept_count"] == 1
    assert len(_events(tmp_path, "context_cleared")) == 1
    assert _events(tmp_path, "handoff_missing") == []


def test_compaction_reissues_the_warning_then_flags_a_missing_note(tmp_path: Path):
    assert HANDOFF_RETRY_TURNS == 1
    _cost(tmp_path, 800_000)
    write_handoff(tmp_path, "Earlier plan.", "Earlier step.", ["none"])
    middleware = ContextEditingMiddleware(
        tmp_path,
        keep_pairs=3,
    )
    original = [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        *_pair("p1", "search"),
    ]
    warned = _apply(middleware.before_model({"messages": original}), original)
    warning = next(message for message in warned if getattr(message, "id", None) == WARNING_ID)
    assert _text(warning) == WARNING_TEXT
    assert warning.additional_kwargs["handoff_count"] == 1
    assert warning.additional_kwargs["reissues"] == 0
    assert any(isinstance(message, AIMessage) for message in warned)
    assert _events(tmp_path, "context_compacted") == []

    retried = _apply(middleware.before_model({"messages": warned}), warned)
    again = next(message for message in retried if getattr(message, "id", None) == WARNING_ID)
    assert _text(again) == WARNING_TEXT
    assert again.additional_kwargs["reissues"] == 1
    assert any(isinstance(message, AIMessage) for message in retried)
    assert _events(tmp_path, "context_compacted") == []
    assert _events(tmp_path, "handoff_missing") == []

    start_section(tmp_path, "Pkg/V1/9", ["Still open?"])
    record_conflict(tmp_path, "Pkg/V1/9", "Two names.")
    reset = _apply(middleware.before_model({"messages": retried}), retried)
    assert all(getattr(message, "id", None) != WARNING_ID for message in reset)
    task = next(message for message in reset if getattr(message, "id", None) == "task")
    assert _text(task) == "TASK-SENTINEL\n\n" + RESET_CONTINUATION_LINE
    state = _state(reset)
    assert render_handoff(latest_handoff(tmp_path)) in _text(state)
    assert "Earlier plan." in _text(state)
    assert render_open_work(tmp_path) in _text(state)
    assert "Pkg/V1/9 in_progress" in _text(state)
    assert "Pkg/V1/9 question: Still open?" in _text(state)
    assert "Pkg/V1/9 conflict: Two names." in _text(state)
    kept_tools = [message for message in reset if isinstance(message, ToolMessage)]
    assert [(message.tool_call_id, _text(message)) for message in kept_tools] == [("p1", "body-p1")]
    kept_ai = [message for message in reset if isinstance(message, AIMessage)]
    assert len(kept_ai) == 1
    assert [call["id"] for call in kept_ai[0].tool_calls] == ["p1"]
    order = [
        getattr(message, "id", None)
        for message in reset
        if getattr(message, "id", None) in {STATE_MESSAGE_ID, "ai-p1", "tm-p1"}
    ]
    assert order == ["ai-p1", "tm-p1", STATE_MESSAGE_ID]
    compacted = _events(tmp_path, "context_compacted")
    assert len(compacted) == 1
    assert compacted[0]["handoff"] is False
    assert "summary" not in compacted[0]
    assert compacted[0]["removed_tool_call_ids"] == []
    assert compacted[0]["removed_count"] == 0
    assert compacted[0]["kept_count"] == 1
    missing = _events(tmp_path, "handoff_missing")
    assert len(missing) == 1
    assert missing[0]["retries"] == 1
    assert missing[0]["handoff_count"] == 1


def test_compaction_does_not_call_a_summary_model(tmp_path: Path, monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("summary model call")

    from langchain_core.language_models.chat_models import BaseChatModel

    monkeypatch.setattr(BaseChatModel, "invoke", fail)
    monkeypatch.setattr(BaseChatModel, "ainvoke", fail)
    _cost(tmp_path, 800_000)
    middleware = ContextEditingMiddleware(
        tmp_path,
        clear_high_tokens=100_000,
        clear_low_tokens=0,
        keep_pairs=1,
    )
    original = [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        *_pair("p1", "search"),
    ]
    warned = _apply(middleware.before_model({"messages": original}), original)
    write_handoff(tmp_path, "Plan stays.", "Do the next step.", ["none"])
    reset = _apply(middleware.before_model({"messages": warned}), warned)
    state = _state(reset)
    stored = latest_handoff(tmp_path)
    assert stored is not None
    assert render_handoff(stored) in _text(state)
    assert "Hand-off note written before the context reset:" in _text(state)
    assert "Current sections: none." in _text(state)
    assert any(
        isinstance(message, ToolMessage) and message.tool_call_id == "p1" and _text(message) == "body-p1"
        for message in reset
    )
    compacted = _events(tmp_path, "context_compacted")
    assert compacted[0]["handoff"] is True
    assert "summary" not in compacted[0]
    assert compacted[0]["kept_count"] == 1
    assert "p1" not in compacted[0]["removed_tool_call_ids"]


def test_reset_keeps_the_last_three_complete_pairs_word_for_word(tmp_path: Path):
    _cost(tmp_path, 800_000)
    middleware = ContextEditingMiddleware(
        tmp_path,
        keep_pairs=3,
    )
    ai_bc = AIMessage(
        content="note-bc",
        id="ai-bc",
        tool_calls=[_call("b", "search"), _call("c", "read")],
    )
    tool_b = _tool("b", "search", "body-b")
    tool_c = _tool("c", "read", "body-c")
    pair_d = _pair("d", "search", "ai-d")
    pair_e = _pair("e", "search", "ai-e")
    unfinished = _ai("g", "search", content="unfinished")
    orphan = ToolMessage(content="orphan-body", id="tm-orphan", tool_call_id="orphan", name="search")
    original = [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="STALE OPEN WORK", id=OPEN_WORK_MESSAGE_ID),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        *_pair("a", "search", "ai-a"),
        ai_bc,
        tool_b,
        tool_c,
        *pair_d,
        *pair_e,
        unfinished,
        orphan,
    ]
    warned = _apply(middleware.before_model({"messages": original}), original)
    warned_ids = _call_ids(warned)
    assert _is_cleared(warned, "a")
    assert _is_cleared(warned, "b")
    for kept in ("a", "b", "c", "d", "e", "g"):
        assert kept in warned_ids
    assert not _is_cleared(warned, "c")
    cleared = _events(tmp_path, "context_cleared")
    assert cleared[0]["removed_tool_call_ids"] == ["a", "b"]
    write_handoff(tmp_path, "Keep the current plan.", "Read the next section.", ["none"])
    reset = _apply(middleware.before_model({"messages": warned}), warned)

    assert any(isinstance(message, SystemMessage) and _text(message) == "SYSTEM-RULES" for message in reset)
    task = next(message for message in reset if getattr(message, "id", None) == "task")
    assert _text(task) == "TASK-SENTINEL\n\n" + RESET_CONTINUATION_LINE
    assert "STALE OPEN WORK" not in "".join(_text(message) for message in reset)
    assert render_open_work(tmp_path) in _text(_state(reset))
    assert "Current sections: none." in _text(_state(reset))

    kept_ai = [message for message in reset if isinstance(message, AIMessage)]
    kept_tools = [message for message in reset if isinstance(message, ToolMessage)]
    assert [getattr(message, "id", None) for message in kept_ai] == ["ai-bc", "ai-d", "ai-e"]
    assert [message.tool_call_id for message in kept_tools] == ["c", "d", "e"]
    assert _text(kept_ai[0]) == "note-bc"
    assert [call["id"] for call in kept_ai[0].tool_calls] == ["c"]
    assert kept_ai[0].tool_calls[0]["name"] == "read"
    assert _text(kept_ai[1]) == pair_d[0].content == "ai-d"
    assert [call["id"] for call in kept_ai[1].tool_calls] == ["d"]
    assert _text(kept_ai[2]) == pair_e[0].content == "ai-e"
    assert [call["id"] for call in kept_ai[2].tool_calls] == ["e"]
    assert kept_tools[0].content == tool_c.content == "body-c"
    assert kept_tools[0].tool_call_id == tool_c.tool_call_id == "c"
    assert kept_tools[0].name == tool_c.name
    assert kept_tools[1].content == pair_d[1].content == "body-d"
    assert kept_tools[1].tool_call_id == "d"
    assert kept_tools[2].content == pair_e[1].content == "body-e"
    assert kept_tools[2].tool_call_id == "e"
    blob = "".join(_text(message) for message in reset)
    for dropped in ("body-a", "body-b", "unfinished", "orphan-body"):
        assert dropped not in blob
    order = [
        getattr(message, "id", None)
        for message in reset
        if getattr(message, "id", None)
        in {STATE_MESSAGE_ID, "ai-bc", "tm-c", "ai-d", "tm-d", "ai-e", "tm-e"}
    ]
    assert order == [
        "ai-bc",
        "tm-c",
        "ai-d",
        "tm-d",
        "ai-e",
        "tm-e",
        STATE_MESSAGE_ID,
    ]
    compacted = _events(tmp_path, "context_compacted")
    assert len(compacted) == 1
    assert compacted[0]["handoff"] is True
    assert compacted[0]["removed_tool_call_ids"] == ["a", "b", "g", "orphan"]
    assert compacted[0]["removed_count"] == 4
    assert compacted[0]["kept_count"] == 3
    for kept in ("c", "d", "e"):
        assert kept not in compacted[0]["removed_tool_call_ids"]


def test_reset_keep_pairs_zero_keeps_no_pairs(tmp_path: Path):
    _cost(tmp_path, 800_000)
    middleware = ContextEditingMiddleware(
        tmp_path,
        keep_pairs=0,
    )
    original = [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        *_pair("p1", "search"),
        *_pair("p2", "search"),
        _ai("g", "search", content="unfinished"),
    ]
    warned = _apply(middleware.before_model({"messages": original}), original)
    assert _is_cleared(warned, "p1")
    assert not _is_cleared(warned, "p2")
    assert _tool_text(warned, "p2") == "body-p2"
    assert "p1" in _call_ids(warned)
    assert "p2" in _call_ids(warned)
    assert "g" in _call_ids(warned)
    write_handoff(tmp_path, "Keep the current plan.", "Read the next section.", ["none"])
    reset = _apply(middleware.before_model({"messages": warned}), warned)
    assert not any(isinstance(message, (AIMessage, ToolMessage)) for message in reset)
    assert "body-p1" not in "".join(_text(message) for message in reset)
    assert "unfinished" not in "".join(_text(message) for message in reset)
    assert "Current sections: none." in _text(_state(reset))
    task = next(message for message in reset if getattr(message, "id", None) == "task")
    assert _text(task) == "TASK-SENTINEL\n\n" + RESET_CONTINUATION_LINE
    compacted = _events(tmp_path, "context_compacted")
    assert compacted[0]["kept_count"] == 0
    assert compacted[0]["removed_tool_call_ids"] == ["p1", "p2", "g"]
    assert compacted[0]["removed_count"] == 3
    assert compacted[0]["handoff"] is True


def test_v4_config_uses_context_editing_defaults():
    config = yaml.safe_load((V4 / "config.yaml").read_text(encoding="utf-8"))
    editing = config["context_editing"]
    assert editing["clear_high_tokens"] == 220_000
    assert editing["clear_low_tokens"] == 120_000
    assert editing["keep_pairs"] == 3
    assert "compact_trigger_tokens" not in editing
    assert "clear_trigger_tokens" not in editing
    assert editing["exclude_tools"] == []
    v5 = yaml.safe_load((AGENTS_DIR / "V5" / "config.yaml").read_text(encoding="utf-8"))
    assert "compact_trigger_tokens" not in v5["context_editing"]
    assert v5["context_editing"]["clear_high_tokens"] == 220_000
    assert v5["context_editing"]["clear_low_tokens"] == 120_000
    assert "clear_trigger_tokens" not in v5["context_editing"]
    source = (V4 / "run.py").read_text(encoding="utf-8")
    assert "ContextEditingMiddleware" in source
    assert "ContextOffloadMiddleware" not in source
    assert "get_ledger_tools" in source
    pipeline = (V4 / "skills" / "pipeline.md").read_text(encoding="utf-8")
    assert "offload_context" not in pipeline
    assert "list_context" not in pipeline
    assert "section ledger" in pipeline
    assert "write_handoff" in pipeline
    assert "180000" not in pipeline
    assert "100,000" not in pipeline


def _warned(messages) -> bool:
    return any(getattr(message, "id", None) == WARNING_ID for message in messages)


def _sample(tmp_path: Path) -> list:
    return [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        *_pair("old", "search"),
        *_pair("new", "search"),
    ]


def test_clear_and_reset_fractions_for_capped_and_uncapped_limits():
    assert RESET_FRACTION == 0.8
    assert SMALL_WINDOW_CLEAR_FRACTION == 0.5
    assert DEFAULT_CLEAR_HIGH_TOKENS == 220_000
    assert DEFAULT_CLEAR_LOW_TOKENS == 120_000
    assert reset_trigger_tokens(1_000_000) == 800_000
    assert clear_bounds(1_000_000) == (220_000, 120_000)
    assert reset_trigger_tokens(400_000) == 320_000
    assert clear_bounds(400_000) == (220_000, 120_000)
    assert reset_trigger_tokens(120_000) == 96_000
    high_120, low_120 = clear_bounds(120_000)
    assert high_120 == 95_999
    assert 0 < low_120 < high_120
    assert reset_trigger_tokens(125_000) == 100_000
    high_125, low_125 = clear_bounds(125_000)
    assert high_125 == 99_999
    assert 0 < low_125 < high_125
    assert reset_trigger_tokens(125_001) == 100_001
    high_over, low_over = clear_bounds(125_001)
    assert high_over == 100_000
    assert 0 < low_over <= high_over
    assert reset_trigger_tokens(None) is None
    assert clear_bounds(None) == (220_000, 120_000)
    tiny_reset = reset_trigger_tokens(1)
    assert tiny_reset is not None
    assert clear_bounds(1)[0] < tiny_reset


def test_uncapped_limit_clears_at_220k_and_resets_at_80_percent(tmp_path: Path):
    middleware = ContextEditingMiddleware(tmp_path, keep_pairs=1, context_length=WINDOW)
    original = _sample(tmp_path)
    _cost(tmp_path, 219_999)
    held = _apply(middleware.before_model({"messages": original}), original)
    assert "old" in _call_ids(held)
    assert not _warned(held)
    assert _events(tmp_path, "context_cleared") == []

    _cost(tmp_path, 220_000)
    cleared = _apply(middleware.before_model({"messages": original}), original)
    assert _is_cleared(cleared, "old")
    assert "old" in _call_ids(cleared)
    assert "new" in _call_ids(cleared)
    assert not _is_cleared(cleared, "new")
    assert not _warned(cleared)

    _cost(tmp_path, 799_999)
    still = _apply(middleware.before_model({"messages": cleared}), cleared)
    assert not _warned(still)

    _cost(tmp_path, 800_000)
    warned = _apply(middleware.before_model({"messages": still}), still)
    assert _warned(warned)
    assert "offloaded" not in "".join(_text(message) for message in warned)


def test_capped_limit_uses_that_window_for_the_reset(tmp_path: Path):
    prefs = tmp_path / "ui_preferences.json"
    prefs.write_text(json.dumps({"builder_context_tokens": 400_000}), encoding="utf-8")
    middleware = ContextEditingMiddleware(
        tmp_path,
        keep_pairs=1,
        context_length=WINDOW,
        context_cap_path=prefs,
    )
    original = _sample(tmp_path)
    _cost(tmp_path, 220_000)
    cleared = _apply(middleware.before_model({"messages": original}), original)
    assert _is_cleared(cleared, "old")
    assert "old" in _call_ids(cleared)
    assert not _warned(cleared)

    _cost(tmp_path, 319_999)
    below = _apply(middleware.before_model({"messages": cleared}), cleared)
    assert not _warned(below)

    _cost(tmp_path, 320_000)
    warned = _apply(middleware.before_model({"messages": below}), below)
    assert _warned(warned)


def test_small_cap_clears_just_under_the_reset(tmp_path: Path):
    prefs = tmp_path / "ui_preferences.json"
    prefs.write_text(json.dumps({"builder_context_tokens": 120_000}), encoding="utf-8")
    middleware = ContextEditingMiddleware(
        tmp_path,
        keep_pairs=1,
        context_length=WINDOW,
        context_cap_path=prefs,
    )
    original = _sample(tmp_path)
    high, _low = clear_bounds(120_000)
    _cost(tmp_path, high - 1)
    held = _apply(middleware.before_model({"messages": original}), original)
    assert "old" in _call_ids(held)
    assert _events(tmp_path, "context_cleared") == []

    _cost(tmp_path, high)
    cleared = _apply(middleware.before_model({"messages": original}), original)
    assert _is_cleared(cleared, "old")
    assert "old" in _call_ids(cleared)
    assert not _warned(cleared)

    _cost(tmp_path, 95_999)
    below = _apply(middleware.before_model({"messages": cleared}), cleared)
    assert not _warned(below)

    _cost(tmp_path, 96_000)
    warned = _apply(middleware.before_model({"messages": below}), below)
    assert _warned(warned)


def test_window_at_or_below_256k_ignores_the_stored_cap(tmp_path: Path):
    prefs = tmp_path / "ui_preferences.json"
    prefs.write_text(json.dumps({"builder_context_tokens": 50_000}), encoding="utf-8")
    middleware = ContextEditingMiddleware(
        tmp_path,
        keep_pairs=1,
        context_length=120_000,
        context_cap_path=prefs,
    )
    original = _sample(tmp_path)
    high, _low = clear_bounds(120_000)
    _cost(tmp_path, high - 1, 120_000)
    held = _apply(middleware.before_model({"messages": original}), original)
    assert "old" in _call_ids(held)

    _cost(tmp_path, high, 120_000)
    cleared = _apply(middleware.before_model({"messages": original}), original)
    assert _is_cleared(cleared, "old")
    assert "old" in _call_ids(cleared)
    assert not _warned(cleared)

    _cost(tmp_path, 96_000, 120_000)
    warned = _apply(middleware.before_model({"messages": cleared}), cleared)
    assert _warned(warned)


def test_limits_are_reread_every_turn(tmp_path: Path):
    prefs = tmp_path / "ui_preferences.json"
    prefs.write_text(json.dumps({"builder_context_tokens": 500_000}), encoding="utf-8")
    middleware = ContextEditingMiddleware(
        tmp_path,
        keep_pairs=1,
        context_length=WINDOW,
        context_cap_path=prefs,
    )
    original = _sample(tmp_path)
    _cost(tmp_path, 350_000)
    first = _apply(middleware.before_model({"messages": original}), original)
    # M is 500k: clear at 100k, reset at 400k.
    assert _is_cleared(first, "old")
    assert "old" in _call_ids(first)
    assert not _warned(first)

    prefs.write_text(json.dumps({"builder_context_tokens": None}), encoding="utf-8")
    second = _apply(middleware.before_model({"messages": first}), first)
    # M is the full 1_000_000. 350k is below 80%.
    assert not _warned(second)

    prefs.write_text(json.dumps({"builder_context_tokens": 400_000}), encoding="utf-8")
    third = _apply(middleware.before_model({"messages": second}), second)
    # M is 400k. 350k is at least 80%.
    assert _warned(third)


def test_last_context_usage_ignores_worker_and_finding_check_rows(tmp_path: Path):
    mixed = tmp_path / "mixed"
    write_builder_cost_rows(
        mixed,
        [
            {"prompt_tokens": 416_000, "context_length": WINDOW, "role": "lead"},
            {"prompt_tokens": 8_000, "context_length": WINDOW, "role": "worker", "parent_id": "lead-1"},
            {"prompt_tokens": 5_000, "context_length": WINDOW, "role": "finding_check", "parent_id": "w1"},
        ],
    )
    prompt, window = last_context_usage(mixed)
    assert prompt == 416_000
    assert window == WINDOW
    workers_only = tmp_path / "workers_only"
    write_builder_cost_rows(
        workers_only,
        [{"prompt_tokens": 9_000, "context_length": WINDOW, "role": "worker", "parent_id": "lead-1"}],
    )
    assert last_context_usage(workers_only) == (None, None)
    _cost(workers_only, 12_000)
    prompt, window = last_context_usage(workers_only)
    assert prompt == 12_000
    assert window == WINDOW


def test_latest_turn_keeps_every_pair_even_over_keep_pairs():
    last = AIMessage(
        content="",
        id="ai-last",
        tool_calls=[
            _call("p1", "search"),
            _call("p2", "search"),
            _call("p3", "search"),
            _call("p4", "search"),
        ],
    )
    messages = [
        HumanMessage(content="task", id="task"),
        *_pair("old1", "search"),
        *_pair("old2", "search"),
        last,
        _tool("p1", "search", "body-p1"),
        _tool("p2", "search", "body-p2"),
        _tool("p3", "search", "body-p3"),
        _tool("p4", "search", "body-p4"),
    ]
    assert latest_turn_pair_ids(messages) == {"p1", "p2", "p3", "p4"}
    kept, removed = clear_old_tool_pairs(messages, keep_pairs=3, stub=True)
    assert set(removed) == {"old1", "old2"}
    for call_id in ("p1", "p2", "p3", "p4"):
        assert not _is_cleared(kept, call_id)
        assert _tool_text(kept, call_id) == f"body-{call_id}"
    assert _is_cleared(kept, "old1")
    assert _is_cleared(kept, "old2")


def test_cleared_stub_text_depends_on_tool_kind():
    ask_body = json.dumps(
        {
            "results": [
                {
                    "section_id": "book/v9/1",
                    "ok": True,
                    "findings": [{"id": "w1/f1", "statement": "A criterion."}],
                }
            ]
        }
    )
    ask = cleared_tool_stub("ask_sections", ask_body)
    read = cleared_tool_stub("read_findings", ask_body)
    search = cleared_tool_stub("search", "12 matching section titles")
    empty = cleared_tool_stub("list_files", "")
    assert ask.startswith("Cleared ask_sections result for")
    assert "book/v9/1" in ask
    assert "w1/f1" in ask
    assert "read_findings" in ask
    assert "read_findings" in read
    assert search.startswith("Cleared search result:")
    assert "12 matching section titles" in search
    assert "read_findings" not in search
    assert empty == "Cleared list_files result."
    assert "read_findings" not in empty


def test_protected_tools_are_never_stubbed():
    for name in (
        "write_memory",
        "add_task",
        "record_global_rule",
    ):
        assert name in PROTECTED_CLEAR_TOOLS
    # read_ledger is not protected: older reads stub at the clear. The newest read stays.
    assert "read_ledger" not in PROTECTED_CLEAR_TOOLS
    messages = [
        HumanMessage(content="task", id="task"),
        *_pair("mem", "write_memory"),
        *_pair("led", "read_ledger"),
        *_pair("task1", "add_task"),
        *_pair("rule", "record_global_rule"),
        *_pair("old", "search"),
        *_pair("new", "search"),
    ]
    kept, removed = clear_old_tool_pairs(messages, keep_pairs=0, stub=True)
    assert removed == ["old"]
    for call_id in ("mem", "led", "task1", "rule", "new"):
        assert not _is_cleared(kept, call_id)
    assert _is_cleared(kept, "old")
    assert "read_findings" not in _tool_text(kept, "old")


def _ask_result(section_id: str, finding_id: str = "w1/f1") -> str:
    return json.dumps(
        {
            "results": [
                {
                    "section_id": section_id,
                    "ok": True,
                    "findings": [{"id": finding_id, "statement": "A criterion."}],
                }
            ]
        }
    )


def test_closed_section_results_are_stubbed_without_token_trigger(tmp_path: Path):
    sid = "book/v9/1"
    other = "book/v9/2"
    original = [
        HumanMessage(content="TASK-SENTINEL", id="task"),
        AIMessage(
            content="",
            id="ai-ask",
            tool_calls=[_call("ask-1", "ask_sections")],
        ),
        _tool("ask-1", "ask_sections", _ask_result(sid)),
        AIMessage(
            content="",
            id="ai-other",
            tool_calls=[_call("ask-2", "ask_sections")],
        ),
        _tool("ask-2", "ask_sections", _ask_result(other)),
        *_pair("mem", "write_memory"),
        AIMessage(
            content="",
            id="ai-fin",
            tool_calls=[_call("fin", "finish_sections", {"section_ids": [sid]})],
        ),
        _tool(
            "fin",
            "finish_sections",
            json.dumps(
                {
                    "results": [
                        {"section_id": sid, "ok": True, "message": f"Finished {sid}."}
                    ]
                }
            ),
        ),
        *_pair("later", "search"),
    ]
    assert closed_section_ids(original) == {sid}
    kept, removed = clear_closed_section_results(original, stub=True)
    assert removed == ["ask-1"]
    assert _is_cleared(kept, "ask-1")
    assert "read_findings" in _tool_text(kept, "ask-1")
    assert not _is_cleared(kept, "ask-2")
    assert not _is_cleared(kept, "mem")
    assert not _is_cleared(kept, "fin")
    assert not _is_cleared(kept, "later")

    middleware = ContextEditingMiddleware(tmp_path, keep_pairs=3, clear_high_tokens=220_000)
    _cost(tmp_path, 10_000)
    messages = _apply(middleware.before_model({"messages": original}), original)
    assert not _is_cleared(messages, "ask-1")
    assert not _is_cleared(messages, "ask-2")
    assert not _is_cleared(messages, "mem")
    assert not _is_cleared(messages, "later")
    assert _events(tmp_path, "context_cleared") == []


def test_multi_section_result_stays_until_every_section_closes():
    first, second = "book/v9/1", "book/v9/2"
    both = json.dumps(
        {
            "results": [
                {"section_id": first, "ok": True, "findings": [{"id": "w1/f1", "statement": "A."}]},
                {"section_id": second, "ok": True, "findings": [{"id": "w2/f1", "statement": "B."}]},
            ]
        }
    )

    def history(*closed: str):
        messages = [
            HumanMessage(content="TASK-SENTINEL", id="task"),
            AIMessage(content="", id="ai-ask", tool_calls=[_call("ask-1", "ask_sections")]),
            _tool("ask-1", "ask_sections", both),
        ]
        for index, sid in enumerate(closed):
            messages += [
                AIMessage(
                    content="",
                    id=f"ai-fin-{index}",
                    tool_calls=[
                        _call(f"fin-{index}", "finish_sections", {"section_ids": [sid]})
                    ],
                ),
                _tool(
                    f"fin-{index}",
                    "finish_sections",
                    json.dumps(
                        {
                            "results": [
                                {
                                    "section_id": sid,
                                    "ok": True,
                                    "message": f"Finished {sid}.",
                                }
                            ]
                        }
                    ),
                ),
            ]
        messages += _pair("later", "search")
        return messages

    _kept, removed = clear_closed_section_results(history(first), stub=True)
    assert removed == []
    _kept, removed = clear_closed_section_results(history(first, second), stub=True)
    assert removed == ["ask-1"]


def _prefix_dump(messages: list) -> str:
    parts = []
    for message in messages[:-1]:
        payload = {
            "type": type(message).__name__,
            "id": getattr(message, "id", None),
            "content": _text(message),
        }
        if isinstance(message, AIMessage):
            payload["tool_calls"] = message.tool_calls
        if isinstance(message, ToolMessage):
            payload["tool_call_id"] = message.tool_call_id
            payload["name"] = message.name
        parts.append(payload)
    return json.dumps(parts, ensure_ascii=False, default=str)


class _NamedTool:
    def __init__(self, name: str, description: str = "search the graph") -> None:
        self.name = name
        self.description = description


class _SizeRequest:
    def __init__(self, tools, messages, system_message=None):
        self.tools = list(tools)
        self.messages = list(messages)
        self.system_message = system_message

    def override(self, **kwargs):
        return _SizeRequest(
            kwargs.get("tools", self.tools),
            kwargs.get("messages", self.messages),
            kwargs.get("system_message", self.system_message),
        )


def test_state_message_is_last_and_prefix_is_byte_stable(tmp_path: Path):
    _cost(tmp_path, 1_000)
    middleware = ContextEditingMiddleware(tmp_path, inject_status=True)
    original = [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        *_pair("a", "search"),
    ]
    first = _apply(middleware.before_model({"messages": original}), original)
    assert getattr(first[-1], "id", None) == STATE_MESSAGE_ID
    prefix = _prefix_dump(first)
    tools = [_NamedTool("search")]
    captured: list = []

    def handler(request):
        captured.append(request)
        return request

    first_req = middleware.wrap_model_call(
        _SizeRequest(tools, first, system_message=original[0]),
        handler,
    )
    start_section(tmp_path, "Pkg/V1/9", ["Still open?"])
    second_input = [item for item in first if getattr(item, "id", None) != STATE_MESSAGE_ID]
    second = _apply(middleware.before_model({"messages": second_input}), second_input)
    assert getattr(second[-1], "id", None) == STATE_MESSAGE_ID
    assert _prefix_dump(second) == prefix
    assert _text(first[-1]) != _text(second[-1])
    assert "Current sections:" in _text(second[-1])
    captured.clear()
    second_req = middleware.wrap_model_call(
        _SizeRequest(tools, second, system_message=original[0]),
        handler,
    )
    assert [item.name for item in first_req.tools] == [item.name for item in second_req.tools]
    assert _text(first_req.system_message) == _text(second_req.system_message) == "SYSTEM-RULES"


def test_lead_request_size_is_logged_on_the_cost_row(tmp_path: Path):
    from graph_building.cost import RunCostCallback, take_cache_turn_log
    from tests.graph_building.test_cost import _response

    take_cache_turn_log()
    _cost(tmp_path, 1_000)
    middleware = ContextEditingMiddleware(tmp_path, inject_status=True)
    original = [
        SystemMessage(content="SYSTEM-RULES", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        *_pair("a", "search"),
    ]
    placed = _apply(middleware.before_model({"messages": original}), original)
    tools = [_NamedTool("search")]
    request = _SizeRequest(tools, placed, system_message=original[0])
    middleware.wrap_model_call(request, lambda item: item)
    RunCostCallback(tmp_path, "openai/gpt-6-luna-pro").on_llm_end(_response(cost=0.01, prompt=4321))
    row = builder_cost_rows(tmp_path)[-1]
    estimates = row["estimated_tokens"]
    expected = estimate_lead_request_size(
        placed,
        tools,
        system_text="SYSTEM-RULES",
    )
    assert estimates == expected
    assert set(estimates) == {
        "system",
        "tools",
        "tool_results",
        "tool_call_args",
        "state_message",
        "total",
    }
    assert estimates["state_message"] > 0
    assert estimates["system"] > 0
    assert estimates["total"] >= estimates["state_message"]
    assert row["prompt_tokens"] == 4321
