"""One line instead of a second identical tool result, while the first is still readable.

A repeated result is replaced by a pointer only when its body is byte-identical to a
full copy that is in the transcript right now. The earlier message is never rewritten.
``reconcile_pointers`` runs after every edit pass of ``before_model`` and makes sure no
pointer names a body that a clear, stub, trim or reset has removed.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, ToolMessage

from agent_harness.context_clear import (
    first_changed_message_id,
    is_cleared_stub,
    is_trimmed_result,
    message_text,
    state_messages,
    tool_name,
)
from run_records.log import append_event

# A failing call is never answered with a pointer: the model reads the error itself.
_NEVER_POINTED = ("Error", "Skill not found:")
_TRUE_BODY_KEY = "duplicate_result_true_body"
POINTER_PREFIX = "Unchanged: identical to the result of call "
_POINTER_RE = re.compile(
    r"^Unchanged: identical to the result of call (?P<call>\S+) "
    r"\((?P<tool>[^,()]*), (?P<chars>\d+) chars\), which is still above in this conversation\.$"
)


def pointer_text(tool: str, call_id: str, chars: int) -> str:
    return (
        f"{POINTER_PREFIX}{call_id} ({tool}, {int(chars)} chars), "
        "which is still above in this conversation."
    )


def pointer_stub_text(tool: str) -> str:
    """What a clear leaves of a pointer. It names no call."""
    return f"Cleared {str(tool or 'tool').strip() or 'tool'} result: unchanged repeat of an earlier result."


def is_pointer_stub(text: str) -> bool:
    """A pointer after a clear stubbed it. It is not a read of anything."""
    return str(text or "").strip() == pointer_stub_text(_stub_tool(text))


def _stub_tool(text: str) -> str:
    found = re.match(r"^Cleared (.*?) result: unchanged repeat of an earlier result\.$", str(text or "").strip())
    return found.group(1) if found else ""


def is_pointer(text: str) -> bool:
    return _POINTER_RE.match(str(text or "").strip()) is not None


def pointer_target(text: str) -> str | None:
    found = _POINTER_RE.match(str(text or "").strip())
    return found.group("call") if found else None


def _pointer_chars(text: str) -> int:
    found = _POINTER_RE.match(str(text or "").strip())
    return int(found.group("chars")) if found else -1


def _call_id(message: BaseMessage) -> str:
    return str(getattr(message, "tool_call_id", "") or "")


def _is_full_body(text: str) -> bool:
    return bool(text) and not is_pointer(text) and not is_cleared_stub(text) and not is_trimmed_result(text)


def find_full_copy(messages: Sequence[BaseMessage], tool: str, body: str) -> str | None:
    """``tool_call_id`` of the newest result of ``tool`` whose text equals ``body``."""
    if not _is_full_body(body):
        return None
    for message in reversed(list(messages)):
        if not isinstance(message, ToolMessage) or tool_name(message) != tool:
            continue
        if message_text(message.content) == body:
            return _call_id(message) or None
    return None


def point_duplicate(
    request: Any,
    result: Any,
    *,
    tools: Collection[str],
    run_path: Path,
) -> Any:
    """Tool-call hook. Runs after the handler, so the tool has already done its work."""
    call = getattr(request, "tool_call", None) or {}
    tool = str(call.get("name") or "")
    if tool not in tools or not isinstance(result, ToolMessage):
        return result
    body = message_text(result.content)
    if body.lstrip().startswith(_NEVER_POINTED):
        return result
    target = find_full_copy(state_messages(getattr(request, "state", None)), tool, body)
    if target is None:
        return result
    pointer = pointer_text(tool, target, len(body))
    if len(pointer) >= len(body):
        return result
    append_event(
        run_path,
        {
            "event": "duplicate_result_pointer",
            "tool": tool,
            "call_id": _call_id(result),
            "target_call_id": target,
            "chars": len(body),
        },
    )
    # The model sees the pointer. The true body rides in ``artifact``, which no provider
    # request carries, so the run log can still record exactly what the tool returned.
    return result.model_copy(
        update={"content": pointer, "artifact": {_TRUE_BODY_KEY: result.content}}
    )


def logged_tool_body(message: Any) -> tuple[Any, str | None]:
    """``(body, pointer)`` for the run log: the true tool body, and the pointer the model saw."""
    content = getattr(message, "content", "")
    artifact = getattr(message, "artifact", None)
    if isinstance(artifact, dict) and _TRUE_BODY_KEY in artifact and is_pointer(message_text(content)):
        return artifact[_TRUE_BODY_KEY], message_text(content)
    return content, None


def _text_of(messages: Sequence[BaseMessage], call_id: str) -> str | None:
    for message in messages:
        if isinstance(message, ToolMessage) and _call_id(message) == call_id:
            return message_text(message.content)
    return None


def reconcile_pointers(
    before: Sequence[BaseMessage], after: Sequence[BaseMessage]
) -> tuple[list[BaseMessage], bool]:
    """Make every pointer in ``after`` name a full body that is in ``after``.

    ``before`` is the transcript before this turn's edit passes. For each group of
    pointers whose target is no longer a full body: the oldest surviving pointer takes
    the full body, later ones point at it. A body that ``before`` no longer holds in full
    cannot be restored, or one that was trimmed to fit the window, is not brought back:
    the pointers of that group become stubs that name no call.
    """
    out = list(after)
    groups: dict[str, list[int]] = {}
    for index, message in enumerate(out):
        if not isinstance(message, ToolMessage):
            continue
        target = pointer_target(message_text(message.content))
        if target:
            groups.setdefault(target, []).append(index)
    if not groups:
        return out, False
    for target, indexes in groups.items():
        first = out[indexes[0]]
        chars = _pointer_chars(message_text(first.content))
        now = _text_of(out, target)
        was = _text_of(before, target)
        if now is not None and now == was and len(now) == chars and _is_full_body(now):
            continue
        # A trimmed target was cut to fit the window: do not bring the body back.
        trimmed = now is not None and is_trimmed_result(now)
        if not trimmed and was is not None and len(was) == chars and _is_full_body(was):
            out[indexes[0]] = first.model_copy(update={"content": was})
            for index in indexes[1:]:
                later = out[index]
                tool = tool_name(later)
                out[index] = later.model_copy(
                    update={"content": pointer_text(tool, _call_id(first), chars)}
                )
            continue
        for index in indexes:
            message = out[index]
            out[index] = message.model_copy(
                update={"content": pointer_stub_text(tool_name(message))}
            )
    changed = first_changed_message_id(after, out) is not None
    return out, changed
