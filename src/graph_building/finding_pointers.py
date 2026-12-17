"""read_findings answers a finding that is still in the live conversation with a pointer row.

A finding is "in context" while its full row (id and statement) sits in the text of an
``ask_sections`` or ``read_findings`` result that has not been cleared, stubbed or trimmed.
The first delivery is always full text. A later ``read_findings`` that names the same id gets
``{"id", "pointer"}`` for it instead of the same statement again, but only while what the model
reads of it is unchanged (its decision, target, covering nodes). A finding that changed, or whose
full text left the conversation (a clear batch), comes back in full. The earlier message is never
rewritten.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from agent_harness.context_clear import (
    is_cleared_stub,
    is_trimmed_result,
    message_text,
    state_messages,
    tool_name,
)
from agent_harness.duplicate_results import find_full_copy, is_pointer

FINDING_SOURCES = frozenset({"ask_sections", "read_findings"})
TOOL = "read_findings"


_DEFAULTS = {
    "relation": "",
    "target": "",
    "decision": "undecided",
    "decision_target": "",
    "decision_reason": "",
}
# The finding's own content: nothing from the graph. ``statement`` changing means a new row.
_DELTA_KEYS = ("relation", "target", "decision", "decision_target", "decision_reason")
_SIGNATURE_KEYS = ("statement", *_DELTA_KEYS)
# The overlap list against the live graph. Only an undecided row has one (see _finding_view).
_OVERLAP_KEYS = ("overlap_flag", "existing_nodes", "merge_first")


def _content(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) or _DEFAULTS.get(key, "") for key in _SIGNATURE_KEYS}


def signature(row: dict[str, Any]) -> str:
    """What the model reads of a finding itself. Equal signatures mean the earlier copy is true."""
    return json.dumps(_content(row), sort_keys=True, ensure_ascii=False)


def _node_ids(row: dict[str, Any]) -> list[str]:
    nodes = row.get("existing_nodes")
    if not isinstance(nodes, list):
        return []
    return sorted(str(item.get("node_id") or "") for item in nodes if isinstance(item, dict))


def _baseline(row: dict[str, Any]) -> dict[str, Any]:
    """The state of a full row as the model holds it: content plus its overlap fields."""
    out: dict[str, Any] = {**_content(row), "id": str(row.get("id") or "")}
    for key in _OVERLAP_KEYS:
        if row.get(key):
            out[key] = row[key]
    return out


def _overlay(base: dict[str, Any], delta: dict[str, Any]) -> None:
    """Apply a live pointer+delta row on top of the full row (fields present replace)."""
    for key, value in delta.items():
        if key in ("id", "pointer"):
            continue
        base[key] = value


def _walk(value: Any, out: dict[str, dict[str, Any]], held: dict[str, Any] | None = None) -> None:
    if isinstance(value, dict):
        if "id" in value and "statement" in value:
            out[str(value["id"])] = _baseline(value)
        elif "id" in value and "pointer" in value and held is not None:
            base = held.get(str(value["id"]))
            if base is not None:
                _overlay(base[2], value)
        for item in value.values():
            _walk(item, out, held)
    elif isinstance(value, list):
        for item in value:
            _walk(item, out, held)


def finding_rows_in(text: str) -> dict[str, dict[str, Any]]:
    """finding id -> baseline of the full finding rows (id + statement) in one result body."""
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return {}
    found: dict[str, dict[str, Any]] = {}
    _walk(parsed, found)
    return found


def findings_in_context(messages: Sequence[BaseMessage]) -> dict[str, tuple[str, int, dict[str, Any]]]:
    """finding id -> (call id, turn, baseline) of the newest full copy still in ``messages``.

    The baseline is that full row overlaid with every later pointer+delta row that is still
    live: a delta changes what the model reads, so the next call compares against it, not
    against the first copy. A cleared or stubbed delta row is not walked, so its overlay is gone.
    A turn is the 1-based count of assistant messages up to and including the one that
    made the call.
    """
    turn = 0
    held: dict[str, tuple[str, int, dict[str, Any]]] = {}
    for message in messages:
        if isinstance(message, AIMessage):
            turn += 1
            continue
        if not isinstance(message, ToolMessage) or tool_name(message) not in FINDING_SOURCES:
            continue
        text = message_text(message.content)
        if not text or is_pointer(text) or is_cleared_stub(text) or is_trimmed_result(text):
            continue
        call_id = str(getattr(message, "tool_call_id", "") or "")
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError):
            continue
        full: dict[str, dict[str, Any]] = {}
        _walk(parsed, full, held)
        for fid, base in full.items():
            held[fid] = (call_id, turn, base)
    return held


def pointer_row(fid: str, call_id: str, turn: int, delta: dict[str, Any] | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {"id": fid, "pointer": f"already in context at turn {turn} (call {call_id})"}
    row.update(delta or {})
    return row


def _delta(base: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """What changed against the live baseline. Empty means a bare pointer is enough."""
    now = _content(row)
    delta = {key: now[key] for key in _DELTA_KEYS if now[key] != base.get(key)}
    undecided = now["decision"] == "undecided"
    if undecided and _node_ids(row) != _node_ids(base):
        for key in _OVERLAP_KEYS:
            if row.get(key):
                delta[key] = row[key]
        delta.setdefault("existing_nodes", [])  # the list is gone: say so
        if "merge_first" not in delta and base.get("merge_first"):
            delta["merge_first"] = ""
    return delta


def point_in_context_findings(request: Any, result: Any) -> Any:
    """Tool-call hook: swap the rows of ``result`` that are already in the conversation."""
    call = getattr(request, "tool_call", None) or {}
    if str(call.get("name") or "") != TOOL or not isinstance(result, ToolMessage):
        return result
    body = message_text(result.content)
    try:
        payload = json.loads(body)
    except (TypeError, ValueError):
        return result
    rows = payload.get("findings") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return result
    messages = state_messages(getattr(request, "state", None))
    if find_full_copy(messages, TOOL, body) is not None:
        return result  # a byte-identical repeat: the harness answers it with one whole-result pointer
    held = findings_in_context(messages)
    changed = False
    out: list[Any] = []
    for row in rows:
        fid = str(row.get("id") or "") if isinstance(row, dict) else ""
        if fid in held and "statement" in row and held[fid][2]["statement"] == row["statement"]:
            out.append(pointer_row(fid, held[fid][0], held[fid][1], _delta(held[fid][2], row)))
            changed = True
        else:
            out.append(row)
    if not changed:
        return result
    payload["findings"] = out
    return result.model_copy(update={"content": json.dumps(payload, ensure_ascii=False)})
