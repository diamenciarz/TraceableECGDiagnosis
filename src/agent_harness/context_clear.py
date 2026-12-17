"""Shared context-clearing helpers (kernel, ADR-0001 layer 0).

``clear_closed_section_results`` is the one close-clearing helper. Stage 1
calls it; there is no second implementation. Builder defaults (finish_sections
closed set, finding-result tools, finding stubs) stay when the optional
injections are omitted, so V5/V6 keep the same behaviour through re-exports.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence, Set
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_harness.tool_contracts import tool_json_schema

DEFAULT_CLEAR_HIGH_TOKENS = 220_000
DEFAULT_CLEAR_LOW_TOKENS = 120_000
# STA-496: after a stage-2 clear the request must grow this much before the next one.
DEFAULT_CLEAR_MIN_GROWTH_TOKENS = 20_000
DEFAULT_KEEP_PAIRS = 3
MAX_CACHE_MARKERS = 4
CHARS_PER_TOKEN = 4
RESET_FRACTION = 0.8
SMALL_WINDOW_CLEAR_FRACTION = 0.5
# Provider's published cache read multiplier for the 5-minute TTL in use.
DEFAULT_CACHE_READ_RATIO = 0.1
# Provider's published cache write multiplier for the 5-minute TTL in use.
DEFAULT_CACHE_WRITE_RATIO = 1.25

MEMORY_MESSAGE_ID = "builder-memory"
# Legacy: transcripts from before STA-410 may still carry this id.
PLAYBOOK_MESSAGE_ID = "builder-playbook"
CONTEXT_MESSAGE_ID = "builder-context"
STATE_MESSAGE_ID = "builder-state"
OPEN_WORK_MESSAGE_ID = "builder-open-work"
WARNING_ID = "builder-context-warning"
LEDGER_MESSAGE_ID = "builder-ledger"
HANDOFF_MESSAGE_ID = "builder-handoff"

CLEARED_STUB_PREFIX = "Cleared "
CLEARED_STUB_ID_CAP = 12
CLEARED_STUB_SUMMARY_CAP = 120
FINDING_RESULT_TOOLS = frozenset({"ask_sections", "read_findings"})
_SECTION_CLOSE_TOOLS = frozenset({"finish_sections", "fail_sections"})
_SECTION_RESULT_TOOLS = FINDING_RESULT_TOOLS
_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_OFFLOAD_PREFIX_RE = re.compile(r"^\[#\d+\](?:\s+offloaded)?\s*")

PROTECTED_CLEAR_TOOLS = frozenset(
    {
        "write_memory",
        "delete_memory",
        "record_conflict",
        "finish_sections",
        "fail_sections",
        "write_handoff",
        "list_tasks",
        "add_task",
        "update_task",
        "record_global_rule",
        "list_global_rules",
    }
)
SUPERSEDED_WAIT_TOOLS = frozenset(
    {
        "wait_for_workers",
        "worker_status",
    }
)
LEDGER_READ_TOOLS = frozenset({"read_ledger"})
SUPERSEDED_LIST_TOOLS = frozenset(
    {
        "list_sections",
        "list_formulas",
        "list_nodes",
        "list_files",
        "list_versions",
        "list_disconnected_nodes",
        "get_graph_summary",
        "literature_coverage",
        "validate_graph",
        "concept_list",
        "find_sections",
        "find_sections_about",
        "find_sections_mentioning",
        "find_exact_text",
        "describe_ecg_features",
        *SUPERSEDED_WAIT_TOOLS,
    }
)
SKIPPED_TASK_IDS = frozenset(
    {
        MEMORY_MESSAGE_ID,
        PLAYBOOK_MESSAGE_ID,
        CONTEXT_MESSAGE_ID,
        STATE_MESSAGE_ID,
        WARNING_ID,
        LEDGER_MESSAGE_ID,
        HANDOFF_MESSAGE_ID,
        OPEN_WORK_MESSAGE_ID,
    }
)
DYNAMIC_TAIL_IDS = frozenset(
    {
        STATE_MESSAGE_ID,
        CONTEXT_MESSAGE_ID,
        MEMORY_MESSAGE_ID,
        OPEN_WORK_MESSAGE_ID,
        LEDGER_MESSAGE_ID,
        HANDOFF_MESSAGE_ID,
    }
)
DYNAMIC_CACHE_IDS = DYNAMIC_TAIL_IDS | {WARNING_ID}
RESET_CONTINUATION_LINE = (
    "This run continues after a context reset. The goal above is still the goal; "
    "the ledger, handoff and memory show where it stands."
)

CoversFn = Callable[..., bool]
StubRenderer = Callable[..., str]


def message_text(content: Any) -> str:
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


def tool_name(message: BaseMessage) -> str:
    if isinstance(message, ToolMessage):
        return str(getattr(message, "name", None) or getattr(message, "tool", "") or "")
    return ""


def extract_section_findings(content: str) -> list[tuple[str, list[str]]]:
    """Section ids and finding ids from an ask_sections-style JSON result."""
    text = str(content or "").strip()
    text = _OFFLOAD_PREFIX_RE.sub("", text)
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        items = payload["results"]
    elif isinstance(payload, dict):
        items = [payload]
    elif isinstance(payload, list):
        items = payload
    else:
        return []
    rows: list[tuple[str, list[str]]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        section_id = str(item.get("section_id") or "").strip()
        ids: list[str] = []
        seen: set[str] = set()

        def add_id(value: Any) -> None:
            fid = str(value or "").strip()
            if fid and fid not in seen:
                seen.add(fid)
                ids.append(fid)

        for finding in item.get("findings") or []:
            if isinstance(finding, dict):
                add_id(finding.get("id"))
            else:
                add_id(finding)
        for answer in item.get("answers") or []:
            if not isinstance(answer, dict):
                continue
            for fid in answer.get("finding_ids") or []:
                add_id(fid)
        if section_id or ids:
            rows.append((section_id, ids))
    return rows


def is_cleared_stub(text: str) -> bool:
    return str(text or "").strip().startswith(CLEARED_STUB_PREFIX)


def _one_line_summary(content: str, *, limit: int = CLEARED_STUB_SUMMARY_CAP) -> str:
    text = str(content or "").strip()
    text = _OFFLOAD_PREFIX_RE.sub("", text)
    if not text:
        return ""
    line = " ".join(text.splitlines()[0].split())
    cap = max(0, int(limit))
    if cap and len(line) > cap:
        return line[: cap - 1].rstrip() + "…"
    return line


def _finding_stub_parts(content: str, *, id_cap: int) -> list[str]:
    cap = max(0, int(id_cap))
    parts: list[str] = []
    for section_id, ids in extract_section_findings(content):
        preview = ids[:cap]
        extra = len(ids) - len(preview)
        shown = ", ".join(preview)
        if extra:
            shown = f"{shown}, +{extra} more" if shown else f"+{extra} more"
        if section_id and shown:
            parts.append(f"{section_id} (findings: {shown})")
        elif section_id:
            parts.append(f"{section_id} (findings: none)")
        elif shown:
            parts.append(f"findings: {shown}")
    return parts


def _compact_wait_delta(name: str, content: str, *, id_cap: int) -> str:
    try:
        payload = json.loads(str(content or ""))
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict) or "workers" not in payload:
        return ""
    labels: list[str] = []
    for row in payload.get("workers") or []:
        if not isinstance(row, dict):
            continue
        label = str(row.get("diagnosis") or row.get("id") or "").strip()
        state = str(row.get("state") or "").strip()
        if label and state:
            labels.append(f"{label}:{state}")
        elif label:
            labels.append(label)
    cap = max(0, int(id_cap))
    preview = labels[:cap]
    extra = len(labels) - len(preview)
    shown = ", ".join(preview)
    if extra:
        shown = f"{shown}, +{extra} more" if shown else f"+{extra} more"
    parts = [f"{name} delta"]
    if shown:
        parts.append(shown)
    if "still_running" in payload:
        parts.append(f"still_running={payload.get('still_running')}")
    if payload.get("done"):
        parts.append("done")
    return f"{CLEARED_STUB_PREFIX}{' '.join(parts)}."


def cleared_tool_stub(
    name: str,
    content: str,
    *,
    id_cap: int = CLEARED_STUB_ID_CAP,
    **_kwargs: Any,
) -> str:
    """One-line placeholder. Finding-id tools name read_findings; others stay neutral."""
    tool = str(name or "tool").strip() or "tool"
    wait_delta = _compact_wait_delta(tool, content, id_cap=id_cap)
    if wait_delta:
        return wait_delta
    if tool == "read_ledger":
        args = _kwargs.get("args")
        section = str(args.get("section_id") or "").strip() if isinstance(args, Mapping) else ""
        if section:
            return f"{CLEARED_STUB_PREFIX}{tool} result for {section}."
        summary = _one_line_summary(content)
        if summary:
            return f"{CLEARED_STUB_PREFIX}{tool} result: {summary}"
        return f"{CLEARED_STUB_PREFIX}{tool} result."
    refs = extract_section_findings(content)
    if tool in FINDING_RESULT_TOOLS or refs:
        parts = _finding_stub_parts(content, id_cap=id_cap)
        if parts:
            return (
                f"{CLEARED_STUB_PREFIX}{tool} result for {'; '.join(parts)}. "
                "Call read_findings to recover."
            )
        return (
            f"{CLEARED_STUB_PREFIX}{tool} result. "
            "Call read_findings to recover stored findings."
        )
    summary = _one_line_summary(content)
    if summary:
        return f"{CLEARED_STUB_PREFIX}{tool} result: {summary}"
    return f"{CLEARED_STUB_PREFIX}{tool} result."


def estimate_tokens(chars: int) -> int:
    """Same 4-chars-per-token heuristic the occupancy views use."""
    return max(0, int(chars) // CHARS_PER_TOKEN)


def _ceil_fraction(limit: int, fraction: float) -> int:
    """Smallest integer token count that is at least ``fraction`` of ``limit``."""
    if fraction == RESET_FRACTION:
        return (limit * 4 + 4) // 5
    if fraction == SMALL_WINDOW_CLEAR_FRACTION:
        return (limit + 1) // 2
    raise ValueError(f"unsupported context fraction {fraction}")


# A clear pass that cannot reach the low mark re-fires only after the prompt grew this much.
CLEAR_REFIRE_GROWTH_TOKENS = 20_000


def reset_trigger_tokens(limit: int | None) -> int | None:
    """Smallest prompt size that is at least ``RESET_FRACTION`` of ``limit``."""
    if limit is None or int(limit) <= 0:
        return None
    return _ceil_fraction(int(limit), RESET_FRACTION)


def clear_bounds(
    limit: int | None,
    high: int = DEFAULT_CLEAR_HIGH_TOKENS,
    low: int = DEFAULT_CLEAR_LOW_TOKENS,
) -> tuple[int, int]:
    """High and low token marks for one clearing batch."""
    high_tokens = max(0, int(high))
    low_tokens = max(0, int(low))
    reset_at = reset_trigger_tokens(limit)
    if reset_at is not None and high_tokens >= reset_at:
        high_tokens = max(0, reset_at - 1)
        if DEFAULT_CLEAR_HIGH_TOKENS > 0:
            low_tokens = min(
                low_tokens,
                (high_tokens * DEFAULT_CLEAR_LOW_TOKENS) // DEFAULT_CLEAR_HIGH_TOKENS,
            )
        if low_tokens >= high_tokens:
            half = _ceil_fraction(int(limit), SMALL_WINDOW_CLEAR_FRACTION)
            if half >= reset_at:
                low_tokens = max(0, high_tokens // 2)
            else:
                low_tokens = min(low_tokens, half)
    if low_tokens > high_tokens:
        low_tokens = high_tokens
    return high_tokens, low_tokens


def state_messages(state: Any) -> list[BaseMessage]:
    if isinstance(state, dict):
        return list(state.get("messages") or [])
    messages = getattr(state, "messages", None)
    return list(messages or [])


def _call_id(call: Any) -> str:
    if isinstance(call, dict):
        return str(call.get("id") or "")
    return str(getattr(call, "id", "") or "")


def _call_name(call: Any) -> str:
    if isinstance(call, dict):
        return str(call.get("name") or "")
    return str(getattr(call, "name", "") or "")


def as_call(call: Any) -> dict[str, Any]:
    if isinstance(call, dict):
        updated = dict(call)
    else:
        updated = {
            "name": getattr(call, "name", "") or "",
            "args": getattr(call, "args", None) or {},
            "id": getattr(call, "id", "") or "",
            "type": getattr(call, "type", None) or "tool_call",
        }
    updated.setdefault("type", "tool_call")
    if updated.get("args") is None:
        updated["args"] = {}
    return updated


def complete_tool_pairs(messages: Sequence[BaseMessage]) -> list[tuple[str, str]]:
    """Tool calls that have a result, in transcript order."""
    result_ids = {
        str(getattr(message, "tool_call_id", "") or "")
        for message in messages
        if isinstance(message, ToolMessage) and str(getattr(message, "tool_call_id", "") or "")
    }
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or []:
            call_id = _call_id(call)
            if not call_id or call_id in seen or call_id not in result_ids:
                continue
            seen.add(call_id)
            pairs.append((call_id, _call_name(call)))
    return pairs


def _skill_slug(name: str) -> str:
    """Same slug as ``graph_building.skill_index.skill_slug`` (one rule, two packages)."""
    cleaned = _SLUG_RE.sub("-", str(name or "").strip().lower()).strip("-")
    return cleaned or "skill"


def newest_skill_read_ids(messages: Sequence[BaseMessage]) -> set[str]:
    """Newest complete ``read_skill`` call id per skill. Older reads may stub."""
    from agent_harness.duplicate_results import is_pointer, is_pointer_stub

    latest: dict[str, str] = {}
    for call_id, name in complete_tool_pairs(messages):
        if name != "read_skill":
            continue
        payload = call_payload(messages, call_id)
        args = payload.get("args") if isinstance(payload, dict) else None
        if not isinstance(args, dict):
            continue
        raw = args.get("skill_name") or args.get("name") or ""
        slug = _skill_slug(str(raw))
        if not slug:
            continue
        result = result_text(messages, call_id)
        if (
            result.startswith("Skill not found:")
            or result == "Already in the system prompt."
            or is_pointer(result)
            or is_pointer_stub(result)
        ):
            continue
        latest[slug] = call_id
    return set(latest.values())


def newest_ledger_read_ids(messages: Sequence[BaseMessage]) -> set[str]:
    """The newest ``read_ledger`` call id. Older reads may stub; this one stays as it was."""
    newest = ""
    for call_id, name in complete_tool_pairs(messages):
        if name == "read_ledger":
            newest = call_id
    return {newest} if newest else set()


def latest_turn_pair_ids(messages: Sequence[BaseMessage]) -> set[str]:
    """Complete pairs on the most recent assistant message that has any."""
    result_ids = {
        str(getattr(message, "tool_call_id", "") or "")
        for message in messages
        if isinstance(message, ToolMessage) and str(getattr(message, "tool_call_id", "") or "")
    }
    last_ids: list[str] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        ids = [
            call_id
            for call in (message.tool_calls or [])
            if (call_id := _call_id(call)) and call_id in result_ids
        ]
        if ids:
            last_ids = ids
    return set(last_ids)


def _protected_tools(exclude_tools: Sequence[str] | None, *, stub: bool) -> frozenset[str]:
    excluded = {str(item).strip() for item in (exclude_tools or []) if str(item).strip()}
    if stub:
        excluded |= set(PROTECTED_CLEAR_TOOLS)
    return frozenset(excluded)


def apply_pair_clear(
    messages: Sequence[BaseMessage],
    removed: Sequence[str],
    names: dict[str, str],
    *,
    stub: bool,
    stub_renderer: StubRenderer | None = None,
) -> tuple[list[BaseMessage], list[str]]:
    from agent_harness.duplicate_results import is_pointer, pointer_stub_text

    removed_set = set(removed)
    if not removed_set:
        return list(messages), []
    render = stub_renderer or cleared_tool_stub
    kept_messages: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            call_id = str(getattr(message, "tool_call_id", "") or "")
            if call_id in removed_set:
                if not stub:
                    continue
                name = names.get(call_id) or tool_name(message) or "tool"
                body = message_text(message.content)
                if is_pointer(body):
                    text = pointer_stub_text(name)
                else:
                    payload = call_payload(messages, call_id)
                    args = payload.get("args") if isinstance(payload, dict) else None
                    text = render(
                        name,
                        body,
                        args=args if isinstance(args, Mapping) else None,
                    )
                kept_messages.append(message.model_copy(update={"content": text}))
                continue
            kept_messages.append(message)
            continue
        if not stub and isinstance(message, AIMessage) and (message.tool_calls or []):
            kept_calls = [
                as_call(call)
                for call in message.tool_calls
                if _call_id(call) not in removed_set
            ]
            if len(kept_calls) == len(list(message.tool_calls)):
                kept_messages.append(message)
                continue
            if not kept_calls and not message_text(message.content).strip():
                continue
            kept_messages.append(message.model_copy(update={"tool_calls": kept_calls}))
            continue
        kept_messages.append(message)
    return kept_messages, list(removed)


def stub_older_same_tool_results(
    messages: Sequence[BaseMessage],
    names: Set[str],
    *,
    stub_renderer: StubRenderer | None = None,
) -> tuple[list[BaseMessage], list[str]]:
    """Replace older results of ``names`` once a later same-tool result exists."""
    wanted = {str(item) for item in names if str(item).strip()}
    if not wanted:
        return list(messages), []
    removed: list[str] = []
    pair_names = {call_id: name for call_id, name in complete_tool_pairs(messages)}
    for index, message in enumerate(messages):
        if not isinstance(message, ToolMessage):
            continue
        call_id = str(getattr(message, "tool_call_id", "") or "")
        name = tool_name(message) or pair_names.get(call_id, "")
        if name not in wanted or not call_id:
            continue
        if result_is_stub(messages, call_id):
            continue
        if not _later_same_tool(messages, index, name):
            continue
        removed.append(call_id)
    if not removed:
        return list(messages), []
    return apply_pair_clear(
        messages,
        removed,
        pair_names,
        stub=True,
        stub_renderer=stub_renderer,
    )


def clear_old_tool_pairs(
    messages: Sequence[BaseMessage],
    *,
    keep_pairs: int = DEFAULT_KEEP_PAIRS,
    exclude_tools: Sequence[str] | None = None,
    stub: bool = False,
    extra_keep_ids: Sequence[str] | None = None,
) -> tuple[list[BaseMessage], list[str]]:
    """Clear old complete tool call+result pairs, keeping the last ``keep_pairs``."""
    excluded = _protected_tools(exclude_tools, stub=stub)
    pairs = complete_tool_pairs(messages)
    names = {call_id: name for call_id, name in pairs}
    latest = latest_turn_pair_ids(messages)
    extra_keep = {str(item) for item in (extra_keep_ids or []) if str(item)}
    extra_keep |= newest_skill_read_ids(messages)
    extra_keep |= newest_ledger_read_ids(messages)
    clearable = [
        call_id
        for call_id, name in pairs
        if name not in excluded and not result_is_stub(messages, call_id)
    ]
    keep = max(0, int(keep_pairs))
    removed = clearable if keep == 0 else clearable[:-keep]
    removed = [
        call_id
        for call_id in removed
        if call_id not in latest and call_id not in extra_keep
    ]
    if not removed:
        return list(messages), []
    return apply_pair_clear(messages, removed, names, stub=stub)


def result_text(messages: Sequence[BaseMessage], call_id: str) -> str:
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if str(getattr(message, "tool_call_id", "") or "") == call_id:
            return message_text(message.content)
    return ""


def call_payload(messages: Sequence[BaseMessage], call_id: str) -> dict[str, Any] | None:
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or []:
            payload = as_call(call)
            if str(payload.get("id") or "") == call_id:
                return payload
    return None


def result_is_stub(messages: Sequence[BaseMessage], call_id: str) -> bool:
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if str(getattr(message, "tool_call_id", "") or "") != call_id:
            continue
        return is_cleared_stub(message_text(message.content))
    return False


def _registered_tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        return str(tool.get("name") or "").strip()
    return str(getattr(tool, "name", "") or "").strip()


def _tool_schema_chars(tool: Any) -> int:
    name = _registered_tool_name(tool)
    description = str(getattr(tool, "description", None) or "")
    try:
        schema = tool_json_schema(tool)
    except Exception:
        schema = {}
    return len(
        json.dumps(
            {"name": name, "description": description, "parameters": schema},
            ensure_ascii=False,
            default=str,
        )
    )


def estimate_lead_request_size(
    messages: Sequence[BaseMessage],
    tools: Sequence[Any] | None = None,
    *,
    system_text: str = "",
) -> dict[str, int]:
    """Estimated tokens by category for one lead model request."""
    system_chars = len(system_text or "")
    tool_chars = sum(_tool_schema_chars(tool) for tool in tools or [])
    result_chars = 0
    arg_chars = 0
    state_chars = 0
    total_chars = system_chars + tool_chars
    for message in messages:
        text = message_text(message.content)
        total_chars += len(text)
        if isinstance(message, SystemMessage):
            if not system_text:
                system_chars += len(text)
        elif getattr(message, "id", None) == STATE_MESSAGE_ID:
            state_chars += len(text)
        if isinstance(message, ToolMessage):
            result_chars += len(text)
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                args = as_call(call).get("args") or {}
                blob = json.dumps(args, ensure_ascii=False, default=str)
                arg_chars += len(blob)
                total_chars += len(blob)
    return {
        "system": estimate_tokens(system_chars),
        "tools": estimate_tokens(tool_chars),
        "tool_results": estimate_tokens(result_chars),
        "tool_call_args": estimate_tokens(arg_chars),
        "state_message": estimate_tokens(state_chars),
        "total": estimate_tokens(total_chars),
    }


def message_token_estimate(message: BaseMessage) -> int:
    chars = len(message_text(message.content))
    if isinstance(message, AIMessage):
        for call in message.tool_calls or []:
            args = as_call(call).get("args") or {}
            chars += len(json.dumps(args, ensure_ascii=False, default=str))
    return estimate_tokens(chars)


def marker_token_offsets(
    messages: Sequence[BaseMessage],
    marker_ids: Sequence[str],
) -> list[int]:
    """Cumulative estimated tokens through each marked message, in marker order."""
    running = 0
    by_id: dict[str, int] = {}
    for message in messages:
        running += message_token_estimate(message)
        message_id = str(getattr(message, "id", None) or "")
        if message_id:
            by_id[message_id] = running
    return [int(by_id.get(str(item), 0)) for item in marker_ids]


def message_positions(messages: Sequence[BaseMessage]) -> dict[str, int]:
    return {
        str(getattr(message, "id", None) or ""): index
        for index, message in enumerate(messages)
        if getattr(message, "id", None)
    }


def breakpoints_before_cut(
    messages: Sequence[BaseMessage],
    breakpoint_ids: Sequence[str],
    cut_id: str | None,
) -> list[str]:
    """Keep markers whose messages are unchanged and sit before an edit."""
    positions = message_positions(messages)
    cut_at = positions.get(cut_id) if cut_id else None
    kept: list[str] = []
    for message_id in breakpoint_ids:
        index = positions.get(message_id)
        if index is None or message_id in DYNAMIC_CACHE_IDS:
            continue
        if cut_at is not None and index >= cut_at:
            continue
        kept.append(message_id)
    return kept


def opening_cache_host_id(messages: Sequence[BaseMessage]) -> str | None:
    """Frozen-prefix cache host: the task message, else the system message."""
    system_id: str | None = None
    task_id: str | None = None
    for message in messages:
        message_id = str(getattr(message, "id", None) or "")
        if not message_id or message_id in DYNAMIC_CACHE_IDS:
            continue
        if not message_text(message.content).strip():
            continue
        if isinstance(message, SystemMessage) and system_id is None:
            system_id = message_id
        if (
            isinstance(message, HumanMessage)
            and task_id is None
            and message_id not in SKIPPED_TASK_IDS
        ):
            task_id = message_id
    return task_id or system_id


def tail_cache_host_id(messages: Sequence[BaseMessage]) -> str | None:
    """Last transcript message that may carry a cache marker. Never the state."""
    tail_id: str | None = None
    for message in messages:
        message_id = str(getattr(message, "id", None) or "")
        if not message_id or message_id in DYNAMIC_CACHE_IDS:
            continue
        if not message_text(message.content).strip():
            continue
        tail_id = message_id
    return tail_id


def checkpoint_host_before_cut(
    messages: Sequence[BaseMessage],
    cut_id: str | None,
) -> str | None:
    """Last cacheable host strictly before the first message a batch changed."""
    if not cut_id:
        return None
    positions = message_positions(messages)
    cut_at = positions.get(cut_id)
    last_id: str | None = None
    for index, message in enumerate(messages):
        if cut_at is not None and index >= cut_at:
            break
        message_id = str(getattr(message, "id", None) or "")
        if not message_id or message_id in DYNAMIC_CACHE_IDS:
            continue
        if not message_text(message.content).strip():
            continue
        last_id = message_id
    return last_id


def assemble_cache_markers(
    messages: Sequence[BaseMessage],
    *,
    previous_ids: Sequence[str] | None = None,
    previous_tail_id: str | None = None,
    checkpoint_id: str | None = None,
    cut_id: str | None = None,
) -> tuple[list[str], str | None]:
    """At most four markers: opening, last checkpoint, previous tail, new tail."""
    kept = breakpoints_before_cut(messages, previous_ids or (), cut_id)
    opening = opening_cache_host_id(messages)
    new_tail = tail_cache_host_id(messages)
    positions = message_positions(messages)
    cut_at = positions.get(cut_id) if cut_id else None

    def _alive(message_id: str | None) -> str | None:
        if not message_id:
            return None
        index = positions.get(message_id)
        if index is None or message_id in DYNAMIC_CACHE_IDS:
            return None
        if cut_at is not None and index >= cut_at and message_id not in kept:
            return None
        return message_id

    checkpoint = _alive(checkpoint_id)
    previous_tail = _alive(previous_tail_id)
    ids: list[str] = []
    for candidate in (opening, checkpoint, previous_tail, new_tail):
        if candidate and candidate not in ids:
            ids.append(candidate)
        if len(ids) >= MAX_CACHE_MARKERS:
            break
    return ids, new_tail


def first_changed_message_id(
    before: Sequence[BaseMessage],
    after: Sequence[BaseMessage],
) -> str | None:
    for index, old in enumerate(before):
        old_id = str(getattr(old, "id", None) or "")
        if index >= len(after):
            return old_id or None
        new = after[index]
        if str(getattr(new, "id", None) or "") != old_id:
            return old_id or str(getattr(new, "id", None) or "") or None
        if message_text(old.content) != message_text(new.content):
            return old_id or None
        if isinstance(old, AIMessage) and isinstance(new, AIMessage):
            old_calls = [as_call(call) for call in old.tool_calls or []]
            new_calls = [as_call(call) for call in new.tool_calls or []]
            if old_calls != new_calls:
                return old_id or None
    return None


def _later_same_tool(messages: Sequence[BaseMessage], index: int, name: str) -> bool:
    for message in list(messages)[index + 1 :]:
        if isinstance(message, ToolMessage) and tool_name(message) == name:
            return True
    return False


def _protected_keep_ids(
    messages: Sequence[BaseMessage],
    *,
    keep_pairs: int,
    exclude_tools: Sequence[str] | None,
    stub: bool,
) -> set[str]:
    excluded = _protected_tools(exclude_tools, stub=stub)
    pairs = complete_tool_pairs(messages)
    latest = latest_turn_pair_ids(messages)
    keep = max(0, int(keep_pairs))
    clearable = [
        call_id
        for call_id, name in pairs
        if name not in excluded and not result_is_stub(messages, call_id)
    ]
    tail = set(clearable[-keep:] if keep else [])
    protected = {call_id for call_id, name in pairs if name in excluded}
    return (
        set(latest) | tail | protected | newest_skill_read_ids(messages) | newest_ledger_read_ids(messages)
    )


def _closed_sections_from_close_result(content: str) -> set[str]:
    text = str(content or "").strip()
    if not text:
        return set()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return set()
    if not isinstance(payload, dict):
        return set()
    rows = payload.get("results")
    if not isinstance(rows, list):
        return set()
    closed: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or not row.get("ok"):
            continue
        section_id = str(row.get("section_id") or "").strip()
        if section_id:
            closed.add(section_id)
    return closed


def covers_open_section(content: str, closed: set[str]) -> bool:
    section_ids = {
        section_id
        for section_id, _ids in extract_section_findings(content)
        if section_id
    }
    if not section_ids:
        return False
    return not section_ids <= closed


def closed_section_ids(messages: Sequence[BaseMessage]) -> set[str]:
    """Section ids whose finish_sections or fail_sections call succeeded for that id."""
    results: dict[str, str] = {}
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        call_id = str(getattr(message, "tool_call_id", "") or "")
        if not call_id:
            continue
        name = tool_name(message)
        if name not in _SECTION_CLOSE_TOOLS:
            continue
        results[call_id] = message_text(message.content).strip()
    closed: set[str] = set()
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls or []:
            call_id = _call_id(call)
            if call_id not in results:
                continue
            closed |= _closed_sections_from_close_result(results[call_id])
    return closed


def open_section_result_tokens(messages: Sequence[BaseMessage]) -> int:
    """Token size of ask_sections / read_findings results whose sections are still open."""
    closed = closed_section_ids(messages)
    total = 0
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        name = tool_name(message)
        if name not in _SECTION_RESULT_TOOLS:
            continue
        body = message_text(message.content)
        if is_cleared_stub(body):
            continue
        if not covers_open_section(body, closed):
            continue
        total += estimate_tokens(len(body))
    return total


def _default_covers(content: str, closed: Set[str], **_kwargs: Any) -> bool:
    section_ids = {
        section_id
        for section_id, _ids in extract_section_findings(content)
        if section_id
    }
    return bool(section_ids) and section_ids <= set(closed)


def clear_closed_section_results(
    messages: Sequence[BaseMessage],
    *,
    exclude_tools: Sequence[str] | None = None,
    stub: bool = True,
    closed_ids: Set[str] | None = None,
    stub_renderer: StubRenderer | None = None,
    covers: CoversFn | None = None,
    result_tools: Set[str] | None = None,
) -> tuple[list[BaseMessage], list[str]]:
    """Stub results once every closed id they cover has closed.

    Latest-turn pairs stay. Protected tools stay. ``closed_ids``,
    ``stub_renderer``, ``covers``, and ``result_tools`` are injected for
    reasoning (no ``finish_sections``); omitted, they are the builder defaults.
    """
    closed = set(closed_ids) if closed_ids is not None else closed_section_ids(messages)
    if not closed:
        return list(messages), []
    excluded = _protected_tools(exclude_tools, stub=stub)
    latest = latest_turn_pair_ids(messages)
    names = {call_id: name for call_id, name in complete_tool_pairs(messages)}
    result_by_id = {
        str(getattr(message, "tool_call_id", "") or ""): message
        for message in messages
        if isinstance(message, ToolMessage) and str(getattr(message, "tool_call_id", "") or "")
    }
    wanted_tools = frozenset(result_tools) if result_tools is not None else _SECTION_RESULT_TOOLS
    cover = covers or _default_covers
    removed: list[str] = []
    for call_id, name in complete_tool_pairs(messages):
        if name in excluded or call_id in latest or result_is_stub(messages, call_id):
            continue
        if name not in wanted_tools:
            continue
        result = result_by_id.get(call_id)
        if result is None:
            continue
        payload = call_payload(messages, call_id)
        args = payload.get("args") if isinstance(payload, dict) else None
        body = message_text(result.content)
        if cover(
            body,
            closed,
            tool_name=name,
            args=args if isinstance(args, Mapping) else None,
        ):
            removed.append(call_id)
    if not removed:
        return list(messages), []
    return apply_pair_clear(
        messages,
        removed,
        names,
        stub=stub,
        stub_renderer=stub_renderer,
    )


def _protected_keep_closed(
    messages: Sequence[BaseMessage],
    *,
    keep_pairs: int,
    exclude_tools: Sequence[str] | None,
    stub: bool,
    closed: set[str],
) -> list[tuple[int, str, str]]:
    keep_ids = _protected_keep_ids(
        messages,
        keep_pairs=keep_pairs,
        exclude_tools=exclude_tools,
        stub=stub,
    )
    pairs = complete_tool_pairs(messages)
    names = {call_id: name for call_id, name in pairs}
    result_by_id = {
        str(getattr(message, "tool_call_id", "") or ""): message
        for message in messages
        if isinstance(message, ToolMessage) and str(getattr(message, "tool_call_id", "") or "")
    }
    seen: set[str] = set()
    ordered: list[tuple[int, str, str]] = []

    def _take(priority: int, call_id: str, kind: str) -> None:
        if not call_id or call_id in seen or call_id in keep_ids:
            return
        if result_is_stub(messages, call_id) and kind == "result":
            return
        seen.add(call_id)
        ordered.append((priority, call_id, kind))

    for call_id, name in pairs:
        if name not in _SECTION_RESULT_TOOLS:
            continue
        result = result_by_id.get(call_id)
        if result is None:
            continue
        section_ids = {
            section_id
            for section_id, _ids in extract_section_findings(message_text(result.content))
            if section_id
        }
        if section_ids and section_ids <= closed:
            _take(0, call_id, "result")

    for index, message in enumerate(messages):
        if not isinstance(message, ToolMessage):
            continue
        call_id = str(getattr(message, "tool_call_id", "") or "")
        name = tool_name(message) or names.get(call_id, "")
        if name not in SUPERSEDED_LIST_TOOLS:
            continue
        if not _later_same_tool(messages, index, name):
            continue
        _take(1, call_id, "result")

    for call_id, name in pairs:
        if name == "ask_sections":
            result = result_by_id.get(call_id)
            if result is not None and covers_open_section(message_text(result.content), closed):
                continue
            _take(2, call_id, "result")

    for call_id, name in pairs:
        result = result_by_id.get(call_id) if name in _SECTION_RESULT_TOOLS else None
        if result is not None and covers_open_section(message_text(result.content), closed):
            continue
        _take(3, call_id, "result")

    return ordered


def priority_clear_candidates(
    messages: Sequence[BaseMessage],
    *,
    keep_pairs: int = DEFAULT_KEEP_PAIRS,
    exclude_tools: Sequence[str] | None = None,
    stub: bool = True,
    closed_ids: Set[str] | None = None,
) -> list[tuple[int, str, str]]:
    """Clearable (priority, call_id, kind) rows, oldest first within each tier."""
    closed = set(closed_ids) if closed_ids is not None else closed_section_ids(messages)
    return _protected_keep_closed(
        messages,
        keep_pairs=keep_pairs,
        exclude_tools=exclude_tools,
        stub=stub,
        closed=closed,
    )


def clear_to_low_mark(
    messages: Sequence[BaseMessage],
    *,
    prompt_tokens: int,
    low_tokens: int,
    keep_pairs: int = DEFAULT_KEEP_PAIRS,
    exclude_tools: Sequence[str] | None = None,
    stub: bool = True,
    closed_ids: Set[str] | None = None,
) -> tuple[list[BaseMessage], list[str], str | None]:
    """Stub or drop clearable pairs until the estimated prompt is at the low mark."""
    remaining = max(0, int(prompt_tokens))
    target = max(0, int(low_tokens))
    current = list(messages)
    removed: list[str] = []
    cut_id: str | None = None
    while remaining > target:
        candidates = priority_clear_candidates(
            current,
            keep_pairs=keep_pairs,
            exclude_tools=exclude_tools,
            stub=stub,
            closed_ids=closed_ids,
        )
        nxt = next((row for row in candidates if row[1] not in set(removed)), None)
        if nxt is None:
            break
        _priority, call_id, kind = nxt
        before = current
        assert kind == "result"
        saved = len(result_text(before, call_id))
        names = {cid: name for cid, name in complete_tool_pairs(current)}
        current, got = apply_pair_clear(current, [call_id], names, stub=stub)
        if not got:
            break
        if cut_id is None:
            cut_id = first_changed_message_id(before, current)
        removed.append(call_id)
        remaining = max(0, remaining - max(estimate_tokens(saved), 1))
    return current, removed, cut_id


def kept_pair_messages(
    messages: Sequence[BaseMessage],
    *,
    keep_pairs: int = DEFAULT_KEEP_PAIRS,
) -> tuple[list[BaseMessage], list[str]]:
    """The last ``keep_pairs`` complete pairs, in transcript order."""
    keep = max(0, int(keep_pairs))
    pairs = complete_tool_pairs(messages)
    chosen = pairs[-keep:] if keep else []
    keep_ids = [call_id for call_id, _name in chosen]
    keep_set = set(keep_ids)
    if not keep_set:
        return [], keep_ids
    tail: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            call_id = str(getattr(message, "tool_call_id", "") or "")
            if call_id in keep_set:
                tail.append(message)
            continue
        if not isinstance(message, AIMessage):
            continue
        calls = list(message.tool_calls or [])
        if not calls:
            continue
        kept_calls = [as_call(call) for call in calls if _call_id(call) in keep_set]
        if not kept_calls:
            continue
        if len(kept_calls) == len(calls):
            tail.append(message)
            continue
        tail.append(message.model_copy(update={"tool_calls": kept_calls}))
    return tail, keep_ids


TRIM_NOTICE_PREFIX = "[Trimmed "
TRIM_NOTICE = (
    "[Trimmed {tool} result: the original was {size_bytes} bytes "
    "(~{size_tokens} tokens) and was cut to {kept}. "
    "Re-fetch it with the same call: {refetch}]"
)
TRIM_KEPT_HEAD = "its first {chars} characters, shown below"
TRIM_KEPT_NOTHING = "nothing"
REFETCH_ARGS_CAP = 1500
ASK_SECTIONS_REFETCH = (
    "ask_sections with the same section_ids {ids} "
    "(read_findings with one section_id also returns them; cached results are "
    "free). Ask for fewer sections per call so the result fits"
)
GET_NODE_DETAILS_REFETCH = "get_node_details with node_ids {ids}"


class ContextWindowExceeded(RuntimeError):
    """The request cannot fit the window even with every tool result stubbed."""


def is_trimmed_result(text: str) -> bool:
    return text.startswith(TRIM_NOTICE_PREFIX)


def kept_result_budget_tokens(
    window: int | None,
    low_tokens: int = DEFAULT_CLEAR_LOW_TOKENS,
    keep_pairs: int = DEFAULT_KEEP_PAIRS,
) -> int:
    """Per-result token budget for kept tool results.

    The low mark is shared by the kept pairs: ``low // keep_pairs`` each, so
    ``keep_pairs`` results together stay at or under the low mark.
    """
    _high, low = clear_bounds(window, DEFAULT_CLEAR_HIGH_TOKENS, low_tokens)
    return max(1, low // max(1, int(keep_pairs)))


def _id_list(values: Sequence[Any]) -> str:
    text = json.dumps([str(item) for item in values], ensure_ascii=False)
    if len(text) > REFETCH_ARGS_CAP:
        text = text[:REFETCH_ARGS_CAP] + "...]"
    return text


def refetch_call(name: str, args: Mapping[str, Any] | None) -> str:
    """The exact call that returns a trimmed result again."""
    payload = dict(args or {})
    if name == "ask_sections":
        requests = payload.get("requests")
        ids = [
            str(item.get("section_id"))
            for item in (requests if isinstance(requests, list) else [])
            if isinstance(item, Mapping) and item.get("section_id")
        ]
        if ids:
            return ASK_SECTIONS_REFETCH.format(ids=_id_list(ids))
    if name == "get_node_details":
        raw = payload.get("node_ids")
        ids = raw if isinstance(raw, list) else ([raw] if raw else [])
        if ids:
            return GET_NODE_DETAILS_REFETCH.format(ids=_id_list(ids))
    blob = json.dumps(payload, ensure_ascii=False, default=str)
    if len(blob) > REFETCH_ARGS_CAP:
        blob = blob[:REFETCH_ARGS_CAP] + "..."
    return f"{name or 'the same tool'} with arguments {blob}"


def trimmed_result_text(
    name: str,
    content: str,
    args: Mapping[str, Any] | None,
    *,
    head_tokens: int,
) -> str:
    """Notice plus a truncated head of ``content`` (no head when ``head_tokens`` is 0)."""
    head_chars = max(0, int(head_tokens)) * CHARS_PER_TOKEN
    head = content[:head_chars] if head_chars else ""
    notice = TRIM_NOTICE.format(
        tool=name or "tool",
        size_bytes=len(content.encode("utf-8")),
        size_tokens=estimate_tokens(len(content)),
        kept=TRIM_KEPT_HEAD.format(chars=len(head)) if head else TRIM_KEPT_NOTHING,
        refetch=refetch_call(name, args),
    )
    return f"{notice}\n{head}" if head else notice


def _tool_result_rows(messages: Sequence[BaseMessage]) -> list[tuple[int, str, str, int]]:
    """(index, call_id, tool name, estimated tokens) of untrimmed, uncleared results."""
    names = dict(complete_tool_pairs(messages))
    rows: list[tuple[int, str, str, int]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, ToolMessage):
            continue
        call_id = str(getattr(message, "tool_call_id", "") or "")
        text = message_text(message.content)
        if is_cleared_stub(text) or is_trimmed_result(text):
            continue
        name = tool_name(message) or names.get(call_id, "")
        rows.append((index, call_id, name, estimate_tokens(len(text))))
    return rows


def trim_tool_results(
    messages: Sequence[BaseMessage],
    *,
    max_result_tokens: int,
    call_ids: Set[str] | None = None,
) -> tuple[list[BaseMessage], list[str]]:
    """Replace each result over ``max_result_tokens`` by notice plus head.

    ``max_result_tokens`` of 0 stubs every candidate (notice only).
    """
    current = list(messages)
    trimmed: list[str] = []
    for index, call_id, name, tokens in _tool_result_rows(messages):
        if call_ids is not None and call_id not in call_ids:
            continue
        if tokens <= max_result_tokens:
            continue
        message = current[index]
        payload = call_payload(messages, call_id)
        args = payload.get("args") if isinstance(payload, dict) else None
        text = trimmed_result_text(
            name,
            message_text(message.content),
            args if isinstance(args, Mapping) else None,
            head_tokens=max(0, max_result_tokens - 200),
        )
        current[index] = message.model_copy(update={"content": text})
        trimmed.append(call_id)
    return current, trimmed


def request_total_tokens(messages: Sequence[BaseMessage], overhead_tokens: int = 0) -> int:
    return estimate_lead_request_size(messages)["total"] + max(0, int(overhead_tokens))


def fit_to_window(
    messages: Sequence[BaseMessage],
    *,
    window: int,
    overhead_tokens: int,
    max_result_tokens: int,
) -> tuple[list[BaseMessage], list[str]]:
    """Trim tool results until the estimate is under the reset mark.

    Largest results go first, to a head of ``max_result_tokens``; if that is not
    enough they become notice-only stubs. Raises ``ContextWindowExceeded`` when
    the estimate is still at or above ``window`` with every result stubbed.
    """
    target = reset_trigger_tokens(window) or int(window)
    current = list(messages)
    trimmed: list[str] = []
    for cap in (max_result_tokens, 0):
        while request_total_tokens(current, overhead_tokens) >= target:
            rows = [row for row in _tool_result_rows(current) if row[3] > cap]
            if not rows:
                break
            _index, call_id, _name, _tokens = max(rows, key=lambda row: row[3])
            current, got = trim_tool_results(
                current, max_result_tokens=cap, call_ids={call_id}
            )
            if not got:
                break
            trimmed.extend(got)
    total = request_total_tokens(current, overhead_tokens)
    if total >= int(window):
        raise ContextWindowExceeded(
            f"Lead request is about {total} tokens, at or above the "
            f"{int(window)}-token window, and no tool result is left to trim. "
            f"The system prompt, tools and task alone do not fit; "
            f"the model was not called."
        )
    return current, trimmed


def all_call_ids(messages: Sequence[BaseMessage]) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for message in messages:
        if isinstance(message, AIMessage):
            values = [_call_id(call) for call in (message.tool_calls or [])]
        elif isinstance(message, ToolMessage):
            values = [str(getattr(message, "tool_call_id", "") or "")]
        else:
            continue
        for call_id in values:
            if call_id and call_id not in seen:
                seen.add(call_id)
                ids.append(call_id)
    return ids


def task_message(messages: Sequence[BaseMessage]) -> HumanMessage | None:
    for message in messages:
        if not isinstance(message, HumanMessage):
            continue
        if getattr(message, "id", None) in SKIPPED_TASK_IDS:
            continue
        return message
    return None


def task_with_continuation(task: HumanMessage | None) -> HumanMessage:
    """Kept task plus the continuation line. Written once per reset."""
    if task is None:
        return HumanMessage(content=RESET_CONTINUATION_LINE, id="builder-task")
    text = message_text(task.content)
    if RESET_CONTINUATION_LINE in text:
        return task.model_copy()
    return task.model_copy(update={"content": text.rstrip() + "\n\n" + RESET_CONTINUATION_LINE})


def median_turns(values: Sequence[int]) -> float | None:
    """Median of positive turn counts. None when nothing has closed yet."""
    items = [int(item) for item in values if int(item) > 0]
    if not items:
        return None
    ordered = sorted(items)
    count = len(ordered)
    mid = count // 2
    if count % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def estimate_turns_left(open_count: int, turns_per_closed: Sequence[int]) -> float | None:
    """Open items × median turns per closed item. None before the first close."""
    median = median_turns(turns_per_closed)
    if median is None:
        return None
    return max(0, int(open_count)) * median


def tokens_after_edit_point(
    messages: Sequence[BaseMessage],
    cut_id: str | None,
) -> int:
    """Estimated tokens from the earliest stubbed message to the end of the prompt."""
    if not cut_id:
        return sum(message_token_estimate(message) for message in messages)
    positions = message_positions(messages)
    cut_at = positions.get(cut_id)
    if cut_at is None:
        return sum(message_token_estimate(message) for message in messages)
    return sum(message_token_estimate(message) for message in list(messages)[cut_at:])


def tokens_of_results(messages: Sequence[BaseMessage], call_ids: Sequence[str]) -> int:
    """Estimated size of the results the helper would stub."""
    wanted = {str(item) for item in call_ids if item}
    total = 0
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        call_id = str(getattr(message, "tool_call_id", "") or "")
        if call_id not in wanted:
            continue
        total += estimate_tokens(len(message_text(message.content)))
    return total


def stage1_should_fire(
    *,
    tokens_cleared: int,
    est_turns_left: float,
    tokens_after_edit_point: int,
    cache_read_ratio: float,
    cache_write_ratio: float,
) -> bool:
    """True when cached-read savings beat the cache rewrite of the tail."""
    if tokens_cleared <= 0 or est_turns_left <= 0:
        return False
    left = float(tokens_cleared) * float(est_turns_left) * float(cache_read_ratio)
    right = float(tokens_after_edit_point) * float(cache_write_ratio)
    return left > right
