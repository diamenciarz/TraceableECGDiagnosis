"""Agent-controlled context indexes and offload for Knowledge Base Builder V2.

Indexes are stable integers on tool results and assistant thoughts. The agent
drops spent items by id (and optional bulk tool-name filters) without an
automatic summarizer rewriting history.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Callable
from typing import Any, Sequence

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import tool
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command

from ecgpipeline.file_queue import file_access
from ecgpipeline.llm_resilience import set_kb_cache_breakpoint
from graph_building.paths import (
    CONTEXT_OFFLOAD_FILENAME,
    MEMORY_FILENAME,
    TASKS_FILENAME,
)
from agent_harness.context_clear import (
    CLEARED_STUB_PREFIX,
    FINDING_RESULT_TOOLS,
    cleared_tool_stub,
    extract_section_findings,
    is_cleared_stub,
)
from graph_building.tools import render_memory_text, load_memory_entries

CTX_KEY = "ctx_id"
MEMORY_MESSAGE_ID = "builder-memory"
# Legacy: transcripts from before STA-410 may still carry this id.
PLAYBOOK_MESSAGE_ID = "builder-playbook"
CONTEXT_MESSAGE_ID = "builder-context"
STATE_MESSAGE_ID = "builder-state"
OPEN_WORK_MESSAGE_ID = "builder-open-work"
WARNING_ID = "builder-context-warning"
LEDGER_MESSAGE_ID = "builder-ledger"
HANDOFF_MESSAGE_ID = "builder-handoff"
_PREFIX_RE = re.compile(r"^\[#(\d+)\](?:\s|$)")
_OFFLOADED_RE = re.compile(r"^\[#(\d+)\s+offloaded")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict):
                for key in ("text", "content", "reasoning", "thinking"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        parts.append(value)
                        break
                continue
            value = getattr(item, "text", None) or getattr(item, "content", None)
            if isinstance(value, str) and value.strip():
                parts.append(value)
        return "\n".join(parts)
    return str(content)


def _set_text(message: BaseMessage, text: str) -> None:
    message.content = text


def message_ctx_id(message: BaseMessage) -> int | None:
    kwargs = getattr(message, "additional_kwargs", None) or {}
    raw = kwargs.get(CTX_KEY)
    if raw is not None:
        try:
            return int(raw)
        except (TypeError, ValueError):
            pass
    text = _as_text(getattr(message, "content", ""))
    match = _PREFIX_RE.match(text) or _OFFLOADED_RE.match(text)
    if match:
        return int(match.group(1))
    return None


def is_offloaded(message: BaseMessage) -> bool:
    return bool(_OFFLOADED_RE.match(_as_text(getattr(message, "content", ""))))


ARGS_CUT_KEY = "args_cut"


def call_args_offloaded(args: Any) -> bool:
    """True when this call's arguments were replaced by a short stub."""
    if not isinstance(args, dict):
        return False
    if args.get("_offloaded"):
        return True
    return isinstance(args.get(ARGS_CUT_KEY), str)


def _call_dict(call: Any) -> dict[str, Any]:
    if isinstance(call, dict):
        return dict(call)
    return {
        "name": getattr(call, "name", "") or "",
        "args": getattr(call, "args", None) or {},
        "id": getattr(call, "id", "") or "",
        "type": getattr(call, "type", "tool_call") or "tool_call",
    }


def _stub_call(call: Any) -> dict[str, Any]:
    """Keep id and name. Arguments become the label or Name, plus an offload mark."""
    updated = _call_dict(call)
    args = updated.get("args") if isinstance(updated.get("args"), dict) else {}
    stub: dict[str, Any] = {"_offloaded": True}
    label = args.get("label")
    name = args.get("Name")
    if isinstance(label, str) and label.strip():
        stub["label"] = label.strip()
    if isinstance(name, str) and name.strip():
        stub["Name"] = name.strip()
    updated["args"] = stub
    return updated


def _stub_stored_call(call: Any, *, result_text: str = "") -> dict[str, Any]:
    """Stub a stored write call."""
    _ = result_text
    return _stub_call(call)


def _arg_chars(message: BaseMessage) -> int:
    if not isinstance(message, AIMessage):
        return 0
    total = 0
    for call in message.tool_calls or []:
        args = _call_dict(call).get("args") or {}
        total += len(json.dumps(args, ensure_ascii=False, default=str))
    return total


def _call_names(message: BaseMessage) -> str:
    if not isinstance(message, AIMessage):
        return ""
    names: list[str] = []
    for call in message.tool_calls or []:
        name = str(_call_dict(call).get("name") or "").strip()
        if name and name not in names:
            names.append(name)
    return ", ".join(names)


def last_context_usage(run_path: Path) -> tuple[int | None, int | None]:
    """Last billed lead prompt and window from a graph-builder run's ``model_call`` step records.

    Worker and finding_check rows are ignored: a 5–10k subagent row must not
    hide a 400k lead prompt. Both values are None when the run has no usable
    lead row. The window is this run's context_length, not a process-wide setting.
    """
    from ecgpipeline.step_records import cost_rows, standalone_work_dir

    return last_context_usage_of_rows(cost_rows(standalone_work_dir(run_path)))


def last_context_usage_of_rows(rows: Any) -> tuple[int | None, int | None]:
    """The same, from money rows already read (a case B run reads its ``model_call`` rows)."""
    from graph_building.workers import is_subagent_row

    last: dict[str, Any] | None = None
    for row in rows:
        if isinstance(row, dict) and not is_subagent_row(row):
            last = row
    if last is None:
        return None, None
    return _optional_int(last.get("prompt_tokens")), _optional_int(last.get("context_length"))


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


# One Max context step. 256 × 1024 tokens. A model window this size or smaller
# has no slider and ignores any stored cap.
CONTEXT_STEP_TOKENS = 262_144
OPERATOR_CONTEXT_CAP_KEY = "builder_context_tokens"
REASONING_CONTEXT_CAP_KEY = "reasoning_context_tokens"


def _context_tokens(value: Any) -> int | None:
    """Positive token cap. Missing and invalid values are unset (the full window)."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text.isdigit():
            return None
        number = int(text)
    elif isinstance(value, float):
        if not value.is_integer():
            return None
        number = int(value)
    elif isinstance(value, int):
        number = value
    else:
        return None
    if number < 1:
        return None
    return number


def operator_context_cap(
    path: Path | None,
    key: str = OPERATOR_CONTEXT_CAP_KEY,
) -> int | None:
    """Stored token cap from ui preferences, or None when unset or unreadable.

    The file is re-read on every call so a slider change during a run applies
    on the next model turn. None means the full model window. ``key`` selects
    the builder or reasoning slider; they are independent stored values.
    """
    if path is None:
        return None
    target = Path(path)
    with file_access(target):
        if not target.is_file():
            return None
        try:
            raw = target.read_text(encoding="utf-8")
        except OSError:
            return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return _context_tokens(payload.get(key))


def agent_context_window(model_window: int | None, cap_tokens: int | None) -> tuple[int | None, bool]:
    """Window shown to the agent, and whether an operator cap narrowed it.

    M is min(stored tokens, model window) when a positive cap is below the
    window. Missing, invalid, and above-window caps leave the full model window.
    A model window of 262_144 tokens or less ignores the stored cap.
    """
    window = _optional_int(model_window)
    if window is None:
        return None, False
    if window <= CONTEXT_STEP_TOKENS:
        return window, False
    cap = _context_tokens(cap_tokens)
    if cap is None or cap >= window:
        return window, False
    return cap, True


def context_status_line(
    prompt_tokens: int | None,
    window: int | None,
) -> str:
    """One line for the prompt. Empty when this run has neither number."""
    if prompt_tokens is not None and window is not None:
        return f"Context: {int(prompt_tokens)} of {int(window)} tokens."
    if window is not None:
        return f"Context window: {int(window)} tokens."
    if prompt_tokens is not None:
        return f"Context: {int(prompt_tokens)} tokens."
    return ""


_STORED_WRITE_EXACT = frozenset({
    "propose_tree",
    "remove_from_draft",
    "discard_draft",
    "link_qualifier",
    "trigger_qualifier",
    "add_or_update_edge",
    "delete_node",
})
_INSPECT_TOOLS = frozenset({
    "literature_coverage",
    "list_nodes",
    "list_formulas",
    "list_disconnected_nodes",
    "get_graph_summary",
    "validate_graph",
    "list_tasks",
    "concept_list",
    "view_draft",
})
def stored_write(name: str) -> bool:
    """A graph write whose successful result the graph already holds."""
    return (
        name in _STORED_WRITE_EXACT
        or name.startswith("define_")
        or name.startswith("modify_")
    )


def _result_is_error(message: BaseMessage) -> bool:
    if str(getattr(message, "status", "") or "") == "error":
        return True
    text = _as_text(getattr(message, "content", ""))
    if "Nothing written" in text:
        return True
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Error") or stripped.startswith("ArithmeticError"):
            return True
    return False


def _current_tool_ids(messages: Sequence[BaseMessage]) -> set[str]:
    """Tool results the model has not answered yet: those after the last assistant message."""
    last_ai = -1
    for index, message in enumerate(messages):
        if isinstance(message, AIMessage):
            last_ai = index
    if last_ai < 0:
        return set()
    ids: set[str] = set()
    for message in list(messages)[last_ai + 1 :]:
        if isinstance(message, ToolMessage):
            call_id = str(getattr(message, "tool_call_id", "") or "")
            if call_id:
                ids.add(call_id)
    return ids


def _later_same_tool(messages: Sequence[BaseMessage], index: int, name: str) -> bool:
    for message in list(messages)[index + 1 :]:
        if isinstance(message, ToolMessage) and _tool_name(message) == name:
            return True
    return False


def _frozen_through(messages: Sequence[BaseMessage], freeze_through_id: str | None) -> int | None:
    """Index of the cache breakpoint. Messages at or before it stay byte-stable."""
    if not freeze_through_id:
        return None
    for index, message in enumerate(messages):
        if str(getattr(message, "id", None) or "") == freeze_through_id:
            return index
    return None


def _message_positions(messages: Sequence[BaseMessage]) -> dict[str, int]:
    return {
        str(getattr(message, "id", None) or ""): index
        for index, message in enumerate(messages)
        if getattr(message, "id", None)
    }


def _breakpoints_before_cut(
    messages: Sequence[BaseMessage],
    breakpoint_ids: Sequence[str],
    cut_id: str | None,
) -> list[str]:
    """Keep markers whose messages are unchanged and sit before an offload edit."""
    positions = _message_positions(messages)
    cut_at = positions.get(cut_id) if cut_id else None
    skipped = {
        CONTEXT_MESSAGE_ID,
        MEMORY_MESSAGE_ID,
        STATE_MESSAGE_ID,
        OPEN_WORK_MESSAGE_ID,
        WARNING_ID,
        LEDGER_MESSAGE_ID,
        HANDOFF_MESSAGE_ID,
    }
    kept: list[str] = []
    for message_id in breakpoint_ids:
        index = positions.get(message_id)
        if index is None or message_id in skipped:
            continue
        if cut_at is not None and index >= cut_at:
            continue
        kept.append(message_id)
    return kept


def _cache_host_id(messages: Sequence[BaseMessage], *, opening: bool) -> str | None:
    """A message with text that can carry an explicit cache breakpoint.

    The opening host is the task (first human), else the system message.
    The tail host is the last transcript message. Context and memory stay
    after the prefix because their text changes every turn.
    """
    skipped = {
        CONTEXT_MESSAGE_ID,
        MEMORY_MESSAGE_ID,
        PLAYBOOK_MESSAGE_ID,
        STATE_MESSAGE_ID,
        OPEN_WORK_MESSAGE_ID,
        WARNING_ID,
        LEDGER_MESSAGE_ID,
        HANDOFF_MESSAGE_ID,
    }
    system_id: str | None = None
    tail_id: str | None = None
    for message in messages:
        message_id = str(getattr(message, "id", None) or "")
        if not message_id or message_id in skipped:
            continue
        if not _as_text(message.content).strip():
            continue
        tail_id = message_id
        if opening and isinstance(message, HumanMessage):
            return message_id
        if opening and isinstance(message, SystemMessage) and system_id is None:
            system_id = message_id
    if opening:
        return system_id
    return tail_id


def stub_stored_messages(
    messages: Sequence[BaseMessage],
    *,
    freeze_through_id: str | None = None,
) -> bool:
    """Replace stored write results and older inspect results with the usual stubs.

    The latest turn's results stay. ``get_sections`` and ``list_sections`` stay.
    An error, or a result that says nothing was written, stays. Indexes stay.
    Messages at or before ``freeze_through_id`` stay, so a cached prefix still matches.
    Returns whether any message changed.
    """
    frozen_at = _frozen_through(messages, freeze_through_id)
    current = _current_tool_ids(messages)
    result_by_id = {
        str(getattr(message, "tool_call_id", "") or ""): _as_text(message.content)
        for message in messages
        if isinstance(message, ToolMessage) and str(getattr(message, "tool_call_id", "") or "")
    }
    drop_ids: set[str] = set()
    for index, message in enumerate(messages):
        if frozen_at is not None and index <= frozen_at:
            continue
        if not isinstance(message, ToolMessage) or is_offloaded(message):
            continue
        call_id = str(getattr(message, "tool_call_id", "") or "")
        if not call_id or call_id in current:
            continue
        name = _tool_name(message)
        if stored_write(name):
            if not _result_is_error(message):
                drop_ids.add(call_id)
            continue
        if name in _INSPECT_TOOLS and _later_same_tool(messages, index, name):
            drop_ids.add(call_id)
    if not drop_ids:
        return False
    changed = False
    for index, message in enumerate(messages):
        if frozen_at is not None and index <= frozen_at:
            continue
        if not isinstance(message, AIMessage) or not message.tool_calls:
            continue
        new_calls: list[dict[str, Any]] = []
        touched = False
        for call in message.tool_calls:
            payload = _call_dict(call)
            call_id = str(payload.get("id") or "")
            name = str(payload.get("name") or "")
            if (
                call_id in drop_ids
                and stored_write(name)
                and not call_args_offloaded(payload.get("args"))
            ):
                new_calls.append(
                    _stub_stored_call(call, result_text=result_by_id.get(call_id, ""))
                )
                touched = True
            else:
                new_calls.append(payload)
        if touched:
            message.tool_calls = new_calls
            changed = True
    for index, message in enumerate(messages):
        if frozen_at is not None and index <= frozen_at:
            continue
        if not isinstance(message, ToolMessage) or is_offloaded(message):
            continue
        call_id = str(getattr(message, "tool_call_id", "") or "")
        if call_id not in drop_ids:
            continue
        ctx_id = message_ctx_id(message)
        if ctx_id is None:
            continue
        _set_text(message, _offload_stub(message, ctx_id))
        kwargs = dict(getattr(message, "additional_kwargs", None) or {})
        kwargs[CTX_KEY] = ctx_id
        message.additional_kwargs = kwargs
        changed = True
    return changed


def is_indexable(message: BaseMessage) -> bool:
    if isinstance(message, ToolMessage):
        return True
    if isinstance(message, AIMessage):
        return bool(_as_text(message.content).strip()) or bool(message.tool_calls)
    return False


def _tool_name(message: BaseMessage) -> str:
    if isinstance(message, ToolMessage):
        return str(getattr(message, "name", None) or getattr(message, "tool", "") or "")
    return ""


def _source_id_from_text(text: str) -> str:
    match = re.search(r"source=([A-Za-z0-9_./-]+)", text)
    if match:
        return match.group(1)
    match = re.search(r"([A-Za-z0-9_.-]+/V\d+(?:_[^/\s]+)?/\d+)", text)
    if match:
        return match.group(1)
    return ""


def _kind(message: BaseMessage) -> str:
    if isinstance(message, ToolMessage):
        return "tool"
    if isinstance(message, AIMessage):
        return "assistant"
    if isinstance(message, HumanMessage):
        return "human"
    if isinstance(message, SystemMessage):
        return "system"
    return "other"


def _ensure_id(message: BaseMessage, fallback: str) -> None:
    if not getattr(message, "id", None):
        message.id = fallback


def assign_indexes(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Stamp stable ctx ids on indexable messages. Never reuse or renumber."""
    used = [message_ctx_id(item) for item in messages]
    next_id = max([n for n in used if n is not None] + [0]) + 1
    out: list[BaseMessage] = []
    for index, message in enumerate(list(messages)):
        _ensure_id(message, f"ctx-msg-{index}")
        if not is_indexable(message):
            out.append(message)
            continue
        ctx_id = message_ctx_id(message)
        if ctx_id is None:
            ctx_id = next_id
            next_id += 1
            kwargs = dict(getattr(message, "additional_kwargs", None) or {})
            kwargs[CTX_KEY] = ctx_id
            message.additional_kwargs = kwargs
        text = _as_text(message.content)
        prefix = f"[#{ctx_id}]"
        if text.startswith(prefix) or _OFFLOADED_RE.match(text):
            out.append(message)
            continue
        if text.strip():
            _set_text(message, f"{prefix} {text}")
        out.append(message)
    return out


def context_rows(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for message in messages:
        ctx_id = message_ctx_id(message)
        if ctx_id is None:
            continue
        text = _as_text(message.content)
        tool_name = _tool_name(message)
        call_names = _call_names(message)
        calls = list(getattr(message, "tool_calls", None) or [])
        has_calls = bool(calls)
        all_calls_off = has_calls and all(
            call_args_offloaded(_call_dict(call).get("args")) for call in calls
        )
        rows.append(
            {
                "id": ctx_id,
                "kind": _kind(message),
                "tool_name": tool_name,
                "call_names": call_names,
                "source_id": _source_id_from_text(text),
                "chars": len(text),
                "arg_chars": _arg_chars(message) if has_calls else None,
                "has_calls": has_calls,
                "offloaded": is_offloaded(message) or (all_calls_off and not text.strip()),
            }
        )
    rows.sort(key=lambda row: int(row["id"]))
    return rows


def format_context_table(
    rows: Sequence[dict[str, Any]],
    *,
    prompt_tokens: int | None = None,
    context_length: int | None = None,
) -> str:
    lines: list[str] = []
    header: list[str] = []
    if prompt_tokens is not None:
        header.append(f"Last prompt: {int(prompt_tokens)} tokens.")
    if context_length is not None:
        header.append(f"Window: {int(context_length)} tokens.")
    if header:
        lines.append(" ".join(header))
    if not rows:
        lines.append("No indexed context items.")
        return "\n".join(lines)
    for row in rows:
        mark = " offloaded" if row.get("offloaded") else ""
        tool_name = row.get("tool_name") or row.get("call_names") or ""
        tool = f" {tool_name}" if tool_name else ""
        source = f" {row['source_id']}" if row.get("source_id") else ""
        kind = row.get("kind") or "item"
        arg_part = f", args {row.get('arg_chars', 0)}" if row.get("has_calls") else ""
        lines.append(
            f"[#{row['id']}] {kind}{tool}{source}  ({row.get('chars', 0)} chars{arg_part}){mark}"
        )
    return "\n".join(lines)


def _offload_stub(message: BaseMessage, ctx_id: int) -> str:
    if isinstance(message, ToolMessage):
        name = _tool_name(message) or "tool"
        body = _as_text(message.content)
        if name == "ask_sections" or extract_section_findings(body):
            return f"[#{ctx_id} offloaded] {cleared_tool_stub(name, body)}"
        source = _source_id_from_text(body)
        if name in {"get_section", "get_sections"} or source:
            target = source or "section"
            return f"[#{ctx_id} offloaded] {name} {target} — re-open with get_sections"
        return f"[#{ctx_id} offloaded] {name} — call {name} again if needed"
    return f"[#{ctx_id} offloaded thought]"


def offload_messages(
    messages: Sequence[BaseMessage],
    *,
    indexes: Sequence[int] | None = None,
    exclude: Sequence[int] | None = None,
    tool_names: Sequence[str] | None = None,
    keep_last: int | None = None,
) -> tuple[list[BaseMessage], list[int]]:
    """Replace selected live bodies with stubs. Indexes stay. Returns (messages, dropped ids)."""
    if not indexes and not tool_names:
        return list(messages), []
    exclude_set = {int(item) for item in (exclude or [])}
    index_set = {int(item) for item in (indexes or [])}
    name_set = {str(item) for item in (tool_names or []) if str(item).strip()}
    keep_last_n = int(keep_last) if keep_last is not None else None

    bulk_ids: list[int] = []
    if name_set:
        for message in messages:
            ctx_id = message_ctx_id(message)
            if ctx_id is None or is_offloaded(message):
                continue
            if _tool_name(message) in name_set:
                bulk_ids.append(ctx_id)
        if keep_last_n is not None and keep_last_n > 0:
            bulk_ids = bulk_ids[:-keep_last_n] if len(bulk_ids) > keep_last_n else []

    stub_calls: set[tuple[int, int]] = set()
    if name_set:
        positions: list[tuple[int, int]] = []
        for message_index, message in enumerate(messages):
            if not isinstance(message, AIMessage):
                continue
            ctx_id = message_ctx_id(message)
            if ctx_id is not None and ctx_id in exclude_set:
                continue
            for call_index, call in enumerate(message.tool_calls or []):
                payload = _call_dict(call)
                if call_args_offloaded(payload.get("args")):
                    continue
                if str(payload.get("name") or "") in name_set:
                    positions.append((message_index, call_index))
        if keep_last_n is not None and keep_last_n > 0:
            positions = positions[:-keep_last_n] if len(positions) > keep_last_n else []
        stub_calls.update(positions)

    drop = (index_set | set(bulk_ids)) - exclude_set
    for message_index, message in enumerate(messages):
        if not isinstance(message, AIMessage):
            continue
        ctx_id = message_ctx_id(message)
        if ctx_id is None or ctx_id not in index_set or ctx_id in exclude_set:
            continue
        for call_index, call in enumerate(message.tool_calls or []):
            if not call_args_offloaded(_call_dict(call).get("args")):
                stub_calls.add((message_index, call_index))

    dropped: list[int] = []
    out: list[BaseMessage] = []
    for message_index, message in enumerate(messages):
        ctx_id = message_ctx_id(message)
        stubbed_call = False
        if isinstance(message, AIMessage) and message.tool_calls:
            new_calls: list[dict[str, Any]] = []
            for call_index, call in enumerate(message.tool_calls):
                if (message_index, call_index) in stub_calls:
                    new_calls.append(_stub_call(call))
                    stubbed_call = True
                else:
                    new_calls.append(_call_dict(call))
            if stubbed_call:
                message.tool_calls = new_calls
        text_drop = ctx_id is not None and ctx_id in drop and not is_offloaded(message)
        if text_drop:
            _set_text(message, _offload_stub(message, ctx_id))
            kwargs = dict(getattr(message, "additional_kwargs", None) or {})
            kwargs[CTX_KEY] = ctx_id
            message.additional_kwargs = kwargs
        if (text_drop or stubbed_call) and ctx_id is not None and ctx_id not in dropped:
            dropped.append(ctx_id)
        out.append(message)
    return out, dropped


def _append_jsonl(run_path: Path, payload: dict[str, Any]) -> None:
    from graph_building.run_state import LOG_STREAM_OFFLOAD, get_run_state

    get_run_state(run_path).logs.append(LOG_STREAM_OFFLOAD, payload)


def _state_messages(state: Any) -> list[BaseMessage]:
    if isinstance(state, dict):
        return list(state.get("messages") or [])
    messages = getattr(state, "messages", None)
    return list(messages or [])


class ContextOffloadMiddleware(AgentMiddleware):
    """Stamp [#n] indexes and apply offload_context / list_context.

    V4 sets inject_status, and leaves stub_stored off so a cached transcript is not rewritten. Other packages leave those flags off. Lead tools serialize on ``state.lock``, not a middleware write lock.
    """

    def __init__(
        self,
        run_path: Path,
        memory_file: Path | None = None,
        *,
        inject_memory: bool = False,
        context_length: int | None = None,
        on_model_turn: Callable[[], None] | None = None,
        stub_stored: bool = False,
        inject_status: bool = False,
        graph: Any = None,
        documents: Sequence[Any] | None = None,
        file_status: dict[str, dict[str, Any]] | None = None,
        context_cap_path: Path | None = None,
        context_cap_key: str = OPERATOR_CONTEXT_CAP_KEY,
    ):
        super().__init__()
        self.run_path = Path(run_path)
        self.memory_file = Path(memory_file) if memory_file is not None else self.run_path / MEMORY_FILENAME
        self.inject_memory = bool(inject_memory)
        self.context_length = _optional_int(context_length)
        self.context_cap_path = Path(context_cap_path) if context_cap_path is not None else None
        self.context_cap_key = str(context_cap_key or OPERATOR_CONTEXT_CAP_KEY)
        self.on_model_turn = on_model_turn
        self.stub_stored = bool(stub_stored)
        self.inject_status = bool(inject_status)
        self.graph = graph
        self.documents = list(documents or [])
        self.file_status = file_status
        self._cache_breakpoint_ids: list[str] = []
        self._cache_cut_id: str | None = None
        self.tools = [self._list_tool(), self._offload_tool()]

    def _lead_cost_rows(self) -> list[dict[str, Any]]:
        """The run's ``model_call`` rows: ``<run>/work/steps`` for a standalone builder run."""
        from ecgpipeline.step_records import cost_rows, standalone_work_dir

        return cost_rows(standalone_work_dir(self.run_path))

    def _window_numbers(self) -> tuple[int | None, int | None, bool]:
        """Used tokens, the window the agent is told, and whether an operator cap narrowed it.

        The model window stays on the cost row. The stored token cap is read again
        here, so a slider change shows up on the next model turn. A model window
        of 262_144 tokens or less ignores the stored cap.
        """
        prompt, stored = last_context_usage_of_rows(self._lead_cost_rows())
        model_window = stored or self.context_length
        cap = operator_context_cap(self.context_cap_path, key=self.context_cap_key)
        window, capped = agent_context_window(model_window, cap)
        return prompt, window, capped

    def _memory_block(self) -> str:
        if not self.inject_memory:
            return ""
        return render_memory_text(load_memory_entries(self.memory_file))

    def _place_memory(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], bool]:
        """Keep one memory message at the end. Unchanged text in that spot is left alone."""
        if not self.inject_memory:
            return messages, False
        text = self._memory_block()
        existing = [message for message in messages if getattr(message, "id", None) == MEMORY_MESSAGE_ID]
        others = [message for message in messages if getattr(message, "id", None) != MEMORY_MESSAGE_ID]
        if not text:
            return others, bool(existing)
        current = existing[-1] if len(existing) == 1 else None
        already = (
            current is not None
            and bool(messages)
            and messages[-1] is current
            and _as_text(current.content) == text
        )
        if already:
            return messages, False
        return [*others, HumanMessage(content=text, id=MEMORY_MESSAGE_ID)], True

    def _coverage_line(self) -> str:
        try:
            from graph_building.diagnosis_concepts import format_coverage, load_ledger

            text = format_coverage(
                load_ledger(self.run_path),
                list(self.documents or []),
                self.file_status,
            )
        except (OSError, ValueError):
            return "Coverage: unavailable."
        body = ". ".join(
            line.strip().rstrip(".") for line in str(text).splitlines() if line.strip()
        )
        if not body:
            return "Coverage: none."
        return f"Coverage: {body}."

    def _tasks_line(self) -> str:
        path = self.run_path / TASKS_FILENAME
        titles: list[str] = []
        try:
            with file_access(path):
                if not path.is_file():
                    payload = None
                else:
                    payload = json.loads(path.read_text(encoding="utf-8"))
            rows = payload.get("tasks") if isinstance(payload, dict) else None
            for task in rows or []:
                if not isinstance(task, dict):
                    continue
                if str(task.get("status") or "") not in {"open", "in_progress"}:
                    continue
                title = str(task.get("title") or "").strip()
                if title:
                    titles.append(title)
        except (OSError, json.JSONDecodeError):
            return "Tasks: unavailable."
        if not titles:
            return "Tasks: 0 open."
        shown = titles[:8]
        body = "; ".join(shown)
        extra = len(titles) - len(shown)
        if extra:
            body = f"{body}; and {extra} more"
        return f"Tasks: {len(titles)} open — {body}."

    def _graph_line(self) -> str:
        graph = getattr(self.graph, "G", None)
        if graph is None:
            return "Graph: unavailable."
        return f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges."

    def _draft_line(self) -> str:
        from graph_building.tree_write import draft_status_line

        return draft_status_line(self.run_path, self.graph)

    def _context_text(self) -> str:
        prompt, window, _capped = self._window_numbers()
        line = context_status_line(prompt, window)
        if not self.inject_status:
            return line
        extra = "\n".join(
            line
            for line in (
                self._coverage_line(),
                self._tasks_line(),
                self._graph_line(),
                self._draft_line(),
            )
            if line
        )
        if line and extra:
            return f"{line}\n{extra}"
        return line or extra

    def _place_context(self, messages: list[BaseMessage]) -> tuple[list[BaseMessage], bool]:
        """Context just before the memory message. Numbers come from this run."""
        text = self._context_text()
        others = [message for message in messages if getattr(message, "id", None) != CONTEXT_MESSAGE_ID]
        current = next(
            (message for message in messages if getattr(message, "id", None) == CONTEXT_MESSAGE_ID),
            None,
        )
        if not text:
            return others, current is not None
        if others and getattr(others[-1], "id", None) == MEMORY_MESSAGE_ID:
            placed = [*others[:-1], HumanMessage(content=text, id=CONTEXT_MESSAGE_ID), others[-1]]
        else:
            placed = [*others, HumanMessage(content=text, id=CONTEXT_MESSAGE_ID)]
        unchanged = (
            current is not None
            and _as_text(current.content) == text
            and [getattr(message, "id", None) for message in messages] == [getattr(message, "id", None) for message in placed]
        )
        return (messages, False) if unchanged else (placed, True)

    def _list_tool(self):
        @tool
        def list_context() -> str:
            """List indexed context items as [#id] rows.

            Use this before offload_context so you drop the right indexes. Bodies
            are not included. Each row has kind, tool name, source id, content
            size, and for an assistant call the argument size. The first line is
            the last billed prompt size and the context window for this run.
            """
            return "No indexed context items."

        return list_context

    def _offload_tool(self):
        @tool
        def offload_context(
            indexes: list[int] | None = None,
            exclude: list[int] | None = None,
            tool_names: list[str] | None = None,
            keep_last: int | None = None,
            note: str = "",
        ) -> str:
            """Drop spent context by index so it no longer fills the window.

            indexes: specific [#n] tool results, thoughts, and assistant calls to stub.
            tool_names: also drop every live result of those tools and the arguments of their calls.
            keep_last: optional; when using tool_names, keep the last N matching results and the last N matching calls.
            exclude: never drop these ids (for example keep list_files at #1).
            note: why you dropped them; stored in the offload log.

            Stubs keep the same [#n]. A dropped call keeps its id and name, and its arguments become the label or Name. Re-open literature with get_sections. Re-open a node with get_node_details.
            """
            return "offload_context needs the context middleware."

        return offload_context

    def before_model(self, state: Any, runtime: Any = None) -> dict[str, Any] | None:
        if self.on_model_turn is not None:
            self.on_model_turn()
        original = _state_messages(state)
        stamped = assign_indexes(original)
        cut_id = self._cache_cut_id
        self._cache_cut_id = None
        self._cache_breakpoint_ids = _breakpoints_before_cut(
            stamped,
            self._cache_breakpoint_ids,
            cut_id,
        )
        freeze_id = self._cache_breakpoint_ids[-1] if self._cache_breakpoint_ids else None
        stubbed = (
            stub_stored_messages(stamped, freeze_through_id=freeze_id)
            if self.stub_stored
            else False
        )
        changed = [
            a is not b or _as_text(a.content) != _as_text(b.content)
            or (getattr(a, "additional_kwargs", None) or {}) != (getattr(b, "additional_kwargs", None) or {})
            for a, b in zip(stamped, original)
        ]
        placed, memory_changed = self._place_memory(stamped)
        placed, context_changed = self._place_context(placed)
        self._arm_cache_breakpoints(placed)
        if stubbed or context_changed or memory_changed or len(stamped) != len(original) or any(changed):
            return {
                "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *placed],
            }
        return None

    def _arm_cache_breakpoints(self, messages: list[BaseMessage]) -> None:
        """Keep every unchanged breakpoint and add one at the stable tail.

        Explicit mode only reuses a prefix when this request still marks that
        endpoint. One new marker per call is one cache write of the new tail.
        Context and memory stay after it.
        """
        ids = list(self._cache_breakpoint_ids)
        opening = _cache_host_id(messages, opening=True)
        if opening and opening not in ids:
            ids.insert(0, opening)
        tail = _cache_host_id(messages, opening=False)
        if tail and tail not in ids:
            ids.append(tail)
        self._cache_breakpoint_ids = ids
        set_kb_cache_breakpoint(tuple(ids))

    def _note_cache_cut(self, messages: Sequence[BaseMessage], dropped: Sequence[int]) -> None:
        """The next model call keeps markers only before the first dropped message."""
        if not dropped:
            return
        dropped_ids = {int(item) for item in dropped}
        positions = _message_positions(messages)
        for message in messages:
            ctx_id = message_ctx_id(message)
            if ctx_id is None or ctx_id not in dropped_ids:
                continue
            message_id = str(getattr(message, "id", None) or "")
            if not message_id:
                return
            current = self._cache_cut_id
            if current is None or positions.get(message_id, 0) < positions.get(current, 0):
                self._cache_cut_id = message_id
            return

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        from graph_building.progress import track_tool_call
        from graph_building.run_state import commit_point

        def run(req: Any) -> Any:
            return commit_point(self.run_path, self._run_tool(req, handler))

        return track_tool_call(request, run, run_path=self.run_path)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        from graph_building.progress import atrack_tool_call
        from graph_building.run_state import commit_point

        async def run(req: Any) -> Any:
            return commit_point(self.run_path, self._run_tool(req, handler))

        return await atrack_tool_call(request, run, run_path=self.run_path)

    def _run_tool(self, request: Any, handler: Any) -> Any:
        tool_call = request.tool_call or {}
        name = tool_call.get("name") or ""
        call_id = tool_call.get("id") or ""
        if name == "list_context":
            rows = context_rows(assign_indexes(_state_messages(request.state)))
            prompt, window, _capped = self._window_numbers()
            return ToolMessage(
                content=format_context_table(
                    rows,
                    prompt_tokens=prompt,
                    context_length=window,
                ),
                tool_call_id=call_id,
                name="list_context",
            )
        if name == "offload_context":
            args = tool_call.get("args") or {}
            indexes = args.get("indexes")
            exclude = args.get("exclude")
            tool_names = args.get("tool_names")
            keep_last = args.get("keep_last")
            note = str(args.get("note") or "")
            if not indexes and not tool_names:
                return ToolMessage(
                    content="Error: pass indexes and/or tool_names to offload_context.",
                    tool_call_id=call_id,
                    name="offload_context",
                )
            messages = assign_indexes(_state_messages(request.state))
            updated, dropped = offload_messages(
                messages,
                indexes=indexes,
                exclude=exclude,
                tool_names=tool_names,
                keep_last=keep_last,
            )
            summary = (
                f"Offloaded {len(dropped)} items: {dropped}."
                if dropped
                else "Nothing to offload (already stubs, excluded, or keep_last kept them)."
            )
            _append_jsonl(
                self.run_path,
                {
                    "at": _now(),
                    "indexes": list(indexes or []),
                    "exclude": list(exclude or []),
                    "tool_names": list(tool_names or []),
                    "keep_last": keep_last,
                    "dropped": dropped,
                    "note": note.strip(),
                },
            )
            result = ToolMessage(content=summary, tool_call_id=call_id, name="offload_context")
            _ensure_id(result, f"ctx-offload-{call_id or 'x'}")
            updated.append(result)
            self._note_cache_cut(updated, dropped)
            return Command(
                update={"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *updated]}
            )
        return handler(request)
