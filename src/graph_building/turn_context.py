"""Reconstruct the indexed context through the end of a given turn.

Walks the lead's turn rows (work/steps/lead/record.jsonl) with the same assign_indexes / offload_messages
functions the live agent uses. The selected turn's rows are in the window.
Later turns are not. System prompt, tool schemas, and the human task are
not in the log; occupancy uses billed prompt_tokens instead.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from graph_building.context_offload import (
    assign_indexes,
    call_args_offloaded,
    context_rows,
    is_offloaded,
    message_ctx_id,
    offload_messages,
)
from agent_harness.context_clear import is_cleared_stub
from graph_building.cost import align_cost_turns, cost_row_for_turn, load_cost_series
from graph_building.progress import read_execution_rows, thought_text
from graph_building.tasks import ASSIGNEES, STATUSES

CHARS_PER_TOKEN = 4
_TASK_MUTATIONS = frozenset({"add_task", "update_task", "complete_task"})


def occupancy(*, prompt_tokens: int, context_length: int | None) -> dict[str, Any]:
    tokens = max(0, int(prompt_tokens or 0))
    window = None
    try:
        if context_length is not None and int(context_length) > 0:
            window = int(context_length)
    except (TypeError, ValueError):
        window = None
    fill = None if window is None else min(1.0, tokens / window)
    return {
        "prompt_tokens": tokens,
        "context_length": window,
        "fill": None if fill is None else round(fill, 6),
    }


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, list):
        parts = [_as_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    if isinstance(value, dict):
        for key in ("text", "content", "output", "message"):
            if key in value:
                text = _as_text(value.get(key))
                if text:
                    return text
        try:
            return json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _after_selected(checkpoint: int, turn: int, target_checkpoint: int, target_turn: int) -> bool:
    """True once the walk has left the selected turn."""
    if checkpoint > target_checkpoint:
        return True
    return checkpoint == target_checkpoint and turn > target_turn


def _visible_key(row: dict[str, Any], counters: dict[tuple[int, int], int]) -> tuple[int, int, int] | None:
    """Index of one history row inside its turn, matching history_window order."""
    kind = str(row.get("kind") or "")
    if kind in {"checkpoint", "system", "task", "error", "complete"}:
        return None
    try:
        checkpoint = int(row.get("checkpoint_index"))
        turn = int(row.get("turn"))
    except (TypeError, ValueError):
        return None
    if kind == "thought" and thought_text(row.get("body")) is None:
        return None
    key = (checkpoint, turn)
    index = counters.get(key, 0)
    counters[key] = index + 1
    return (checkpoint, turn, index)


class _Replay:
    def __init__(self) -> None:
        self.messages: list[BaseMessage] = []
        self._content = ""
        self._new_calls: list[dict[str, Any]] = []
        self._open_calls: list[dict[str, Any]] = []
        self._call_seq = 0
        self._pending_turn: tuple[int, int] | None = None
        self._ai_parts: list[tuple[str, tuple[int, int, int]]] = []
        self._message_parts: list[list[tuple[str, tuple[int, int, int]]]] = []
        self.flags: dict[tuple[int, int, int], bool] = {}

    def _next_call_id(self) -> str:
        self._call_seq += 1
        return f"ctx-call-{self._call_seq}"

    def _stamp(self) -> None:
        self.messages = assign_indexes(self.messages)

    def _apply_flags(self, message: BaseMessage, parts: list[tuple[str, tuple[int, int, int]]]) -> None:
        content_offloaded = is_offloaded(message)
        calls = list(getattr(message, "tool_calls", None) or [])
        call_index = 0
        for kind, key in parts:
            if kind == "tool_call":
                args: Any = {}
                if call_index < len(calls):
                    raw = calls[call_index]
                    args = raw.get("args") if isinstance(raw, dict) else getattr(raw, "args", {})
                    call_index += 1
                # Arguments that are still on the call stay in context after the thought is stubbed.
                self.flags[key] = not call_args_offloaded(args)
            else:
                self.flags[key] = not content_offloaded

    def _refresh_flags(self) -> None:
        for message, parts in zip(self.messages, self._message_parts):
            self._apply_flags(message, parts)

    def _remember(self, message: BaseMessage, parts: list[tuple[str, tuple[int, int, int]]]) -> None:
        self._message_parts.append(parts)
        self._apply_flags(message, parts)

    def flush_ai(self) -> None:
        if not self._content.strip() and not self._new_calls:
            self._pending_turn = None
            self._ai_parts = []
            return
        tool_calls = []
        for call in self._new_calls:
            tool_calls.append(
                {
                    "name": call["name"],
                    "args": call["args"],
                    "id": call["id"],
                    "type": "tool_call",
                }
            )
            self._open_calls.append(call)
        message = AIMessage(content=self._content, tool_calls=tool_calls)
        self.messages.append(message)
        self._remember(message, list(self._ai_parts))
        self._stamp()
        self._content = ""
        self._new_calls = []
        self._ai_parts = []
        self._pending_turn = None

    def add_thought(
        self,
        checkpoint: int,
        turn: int,
        text: str,
        key: tuple[int, int, int] | None = None,
    ) -> None:
        if self._pending_turn not in (None, (checkpoint, turn)):
            self.flush_ai()
        self._pending_turn = (checkpoint, turn)
        self._content = text
        if key is not None:
            self._ai_parts.append(("thought", key))

    def add_tool_call(
        self,
        checkpoint: int,
        turn: int,
        name: str,
        args: dict[str, Any],
        key: tuple[int, int, int] | None = None,
        call_id: str = "",
    ) -> None:
        if self._pending_turn not in (None, (checkpoint, turn)):
            self.flush_ai()
        self._pending_turn = (checkpoint, turn)
        stored_id = str(call_id or "").strip() or self._next_call_id()
        self._new_calls.append({"name": name, "args": args, "id": stored_id})
        if key is not None:
            self._ai_parts.append(("tool_call", key))

    def add_tool_result(
        self,
        name: str,
        body: Any,
        key: tuple[int, int, int] | None = None,
        call_id: str = "",
        pointer: str = "",
    ) -> None:
        self.flush_ai()
        matched: dict[str, Any] | None = None
        wanted = str(call_id or "").strip()
        if wanted:
            for index, call in enumerate(self._open_calls):
                if str(call.get("id") or "") == wanted:
                    matched = self._open_calls.pop(index)
                    break
        if matched is None:
            for index, call in enumerate(self._open_calls):
                if call["name"] == name:
                    matched = self._open_calls.pop(index)
                    break
        call_id = str(wanted or (matched or {}).get("id") or self._next_call_id())
        args = dict((matched or {}).get("args") or {})
        if name == "offload_context" and (args.get("indexes") or args.get("tool_names")):
            self.messages, _dropped = offload_messages(
                self.messages,
                indexes=args.get("indexes"),
                exclude=args.get("exclude"),
                tool_names=args.get("tool_names"),
                keep_last=args.get("keep_last"),
            )
            self._refresh_flags()
        # The model saw the pointer, not the true body the log keeps.
        sent = str(pointer or "").strip()
        message = ToolMessage(
            content=sent or _as_text(body),
            name=name or "tool",
            tool_call_id=call_id,
            artifact=_as_text(body) if sent else None,
        )
        self.messages.append(message)
        parts = [("tool_result", key)] if key is not None else []
        self._remember(message, parts)
        self._stamp()

    def add_system(self, text: str) -> None:
        message = SystemMessage(content=text, id="reasoning-system")
        self.messages.append(message)
        self._remember(message, [])
        self._stamp()

    def add_task(self, text: str) -> None:
        message = HumanMessage(content=text, id="reasoning-task")
        self.messages.append(message)
        self._remember(message, [])
        self._stamp()


def _replay(rows: list[dict[str, Any]], checkpoint: int, turn: int) -> _Replay:
    """Replay through the end of `turn` of `checkpoint`. The next turn is outside."""
    replay = _Replay()
    counters: dict[tuple[int, int], int] = {}
    target_checkpoint = int(checkpoint)
    target_turn = int(turn)
    for row in rows:
        kind = str(row.get("kind") or "")
        key = _visible_key(row, counters)
        if kind in {"checkpoint", "error", "complete"}:
            continue
        if kind == "system":
            replay.add_system(_as_text(row.get("body")))
            continue
        if kind == "task":
            replay.add_task(_as_text(row.get("body")))
            continue
        try:
            row_checkpoint = int(row.get("checkpoint_index"))
            row_turn = int(row.get("turn"))
        except (TypeError, ValueError):
            continue
        if _after_selected(row_checkpoint, row_turn, target_checkpoint, target_turn):
            replay.flush_ai()
            break
        if kind == "thought":
            replay.add_thought(row_checkpoint, row_turn, _as_text(row.get("body")), key)
        elif kind == "tool_call":
            name = str(row.get("name") or "").strip()
            if name:
                replay.add_tool_call(
                    row_checkpoint,
                    row_turn,
                    name,
                    _as_dict(row.get("body")),
                    key,
                    call_id=str(row.get("call_id") or ""),
                )
        elif kind == "tool_result":
            replay.add_tool_result(
                str(row.get("name") or "tool"),
                row.get("body"),
                key,
                call_id=str(row.get("call_id") or ""),
                pointer=str(row.get("pointer") or ""),
            )
    else:
        replay.flush_ai()
    return replay


def _call_id_of(call: Any) -> str:
    raw = call.get("id") if isinstance(call, dict) else getattr(call, "id", "")
    return str(raw or "")


def _target_call_ids(rows: list[dict[str, Any]], checkpoint: int, turn: int) -> set[str]:
    ids: set[str] = set()
    for row in rows:
        if _row_cursor(row) != (int(checkpoint), int(turn)):
            continue
        if str(row.get("kind") or "") in {"tool_call", "tool_result"} and row.get("call_id"):
            ids.add(str(row["call_id"]))
    return ids


def _project_request(
    replay: _Replay,
    request: list[dict[str, Any]],
    texts: dict[str, str],
    own_ids: set[str],
) -> tuple[list[BaseMessage], dict[int, BaseMessage], set[str]]:
    """The window the model was sent, then the selected turn's own rows.

    The log supplies thoughts, calls, and full results. The request record
    says which of them were sent, in what order, and what replaced the rest
    (cleared stubs, offload placeholders, the handoff, the state message).
    Returns messages, replay-message-id -> sent message, and stubbed call ids.
    """
    tools: dict[str, ToolMessage] = {}
    ais: dict[str, AIMessage] = {}
    for message in replay.messages:
        if isinstance(message, ToolMessage):
            tools[str(message.tool_call_id or "")] = message
        elif isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                ais.setdefault(_call_id_of(call), message)
    out: list[BaseMessage] = []
    sent: dict[int, BaseMessage] = {}
    stubbed: set[str] = set()
    for entry in request:
        role = entry.get("r")
        text = texts.get(str(entry.get("h") or ""), "")
        if role == "tool":
            call_id = str(entry.get("id") or "")
            source = tools.get(call_id)
            if entry.get("stub"):
                stubbed.add(call_id)
                message = (
                    source.model_copy(update={"content": text})
                    if source is not None
                    else ToolMessage(content=text, name=str(entry.get("name") or "tool"), tool_call_id=call_id)
                )
            elif source is not None:
                message = source.model_copy()
            else:
                message = ToolMessage(content="", name=str(entry.get("name") or "tool"), tool_call_id=call_id)
            if source is not None:
                sent[id(source)] = message
            out.append(message)
        elif role == "ai":
            ids = [str(item) for item in entry.get("ids") or []]
            source = ais.get(ids[0]) if ids else None
            if source is None:
                out.append(AIMessage(content=text))
                continue
            keep = set(ids)
            calls = [call for call in source.tool_calls or [] if _call_id_of(call) in keep]
            message = source.model_copy(update={"tool_calls": calls})
            sent[id(source)] = message
            out.append(message)
        elif role == "system":
            out.append(SystemMessage(content=text, id=entry.get("mid") or None))
        else:
            out.append(HumanMessage(content=text, id=entry.get("mid") or None))
    for message in replay.messages:
        if id(message) in sent:
            continue
        if isinstance(message, ToolMessage) and str(message.tool_call_id or "") in own_ids:
            sent[id(message)] = message.model_copy()
            out.append(sent[id(message)])
        elif isinstance(message, AIMessage) and any(_call_id_of(c) in own_ids for c in message.tool_calls or []):
            sent[id(message)] = message.model_copy()
            out.append(sent[id(message)])
    return out, sent, stubbed


def _projected_flags(
    replay: _Replay,
    sent: dict[int, BaseMessage],
    stubbed: set[str],
) -> dict[tuple[int, int, int], bool]:
    flags: dict[tuple[int, int, int], bool] = {}
    for message, parts in zip(replay.messages, replay._message_parts):
        shown = sent.get(id(message))
        calls = list(getattr(message, "tool_calls", None) or [])
        shown_ids = {_call_id_of(c) for c in (getattr(shown, "tool_calls", None) or [])}
        call_index = 0
        for kind, key in parts:
            if shown is None:
                if kind == "tool_call":
                    call_index += 1
                flags[key] = False
            elif kind == "tool_call":
                raw = calls[call_index] if call_index < len(calls) else {}
                call_index += 1
                args = raw.get("args") if isinstance(raw, dict) else getattr(raw, "args", {})
                flags[key] = _call_id_of(raw) in shown_ids and not call_args_offloaded(args)
            elif isinstance(shown, ToolMessage):
                flags[key] = str(shown.tool_call_id or "") not in stubbed and not is_offloaded(shown)
            else:
                flags[key] = not is_offloaded(shown)
    return flags


def replay_until_turn(rows: list[dict[str, Any]], checkpoint: int, turn: int) -> list[BaseMessage]:
    """Messages in the window at the end of `turn` of `checkpoint`. Later turns are excluded."""
    return _replay(rows, checkpoint, turn).messages


def logged_system_and_task(rows: list[dict[str, Any]]) -> tuple[str, str]:
    """System prompt and human task from the same turn-0 replay as reconstruct_turn_context."""
    system = ""
    human = ""
    for message in replay_until_turn(rows, checkpoint=0, turn=0):
        text = _as_text(getattr(message, "content", ""))
        if isinstance(message, SystemMessage) and not system:
            system = text
        elif isinstance(message, HumanMessage) and not human:
            human = text
        if system and human:
            break
    return system, human


def membership_from_flags(
    rows: list[dict[str, Any]],
    flags: dict[tuple[int, int, int], bool],
) -> list[dict[str, Any]]:
    """One flag per history row. Missing flags are outside the window."""
    counters: dict[tuple[int, int], int] = {}
    membership: list[dict[str, Any]] = []
    for row in rows:
        key = _visible_key(row, counters)
        if key is None:
            continue
        row_checkpoint, row_turn, index = key
        membership.append(
            {
                "checkpoint": row_checkpoint,
                "turn": row_turn,
                "index": index,
                "in_context": bool(flags.get(key, False)),
            }
        )
    return membership


def _row_cursor(row: dict[str, Any]) -> tuple[int, int] | None:
    try:
        return int(row.get("checkpoint_index")), int(row.get("turn"))
    except (TypeError, ValueError):
        return None


def _is_task_error(body: Any) -> bool:
    return isinstance(body, str) and body.strip().startswith("Error")


def _task_record(body: Any) -> dict[str, Any] | None:
    """Task object returned by add/update/complete, or None when the call failed."""
    value = body
    if isinstance(value, str):
        text = value.strip()
        if not text or text.startswith("Error"):
            return None
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, dict):
        return None
    task_id = str(value.get("id") or "").strip()
    if not task_id:
        return None
    record: dict[str, Any] = {
        "id": task_id,
        "title": str(value.get("title") or "").strip(),
        "status": str(value.get("status") or "open").strip() or "open",
        "notes": str(value.get("notes") or "").strip(),
    }
    assignee = str(value.get("assignee") or "").strip()
    if assignee:
        record["assignee"] = assignee
    return record


def _upsert_task(tasks: list[dict[str, Any]], record: dict[str, Any]) -> None:
    for index, existing in enumerate(tasks):
        if existing.get("id") == record["id"]:
            tasks[index] = record
            return
    tasks.append(record)


def _call_args(body: Any) -> dict[str, Any]:
    return body if isinstance(body, dict) else {}


def _apply_task_call(tasks: list[dict[str, Any]], name: str, body: Any) -> None:
    """Apply one task call from its arguments. Invalid calls leave the list unchanged."""
    args = _call_args(body)
    if name == "add_task":
        title = str(args.get("title") or "").strip()
        assignee = str(args.get("assignee") or "").strip()
        if not title or (assignee and assignee not in ASSIGNEES):
            return
        record: dict[str, Any] = {
            "id": f"t{len(tasks) + 1}",
            "title": title,
            "status": "open",
            "notes": str(args.get("notes") or "").strip(),
        }
        if assignee:
            record["assignee"] = assignee
        tasks.append(record)
        return
    task_id = str(args.get("task_id") or "").strip()
    found = next((task for task in tasks if task.get("id") == task_id), None)
    if found is None:
        return
    status = "done" if name == "complete_task" else str(args.get("status") or "").strip()
    assignee = str(args.get("assignee") or "").strip()
    if (status and status not in STATUSES) or (assignee and assignee not in ASSIGNEES):
        return
    if status:
        found["status"] = status
    if assignee:
        found["assignee"] = assignee
    if args.get("notes"):
        found["notes"] = str(args["notes"]).strip()


def task_snapshot(
    rows: list[dict[str, Any]],
    *,
    checkpoint: int,
    turn: int,
) -> list[dict[str, Any]]:
    """Task list after `turn`, rebuilt from task tool calls. Does not read tasks.json.

    `add_task`, `update_task`, and `complete_task` results are the task after
    that call. A call that has not returned yet is applied from its arguments.
    `list_tasks` does not change the list. Rows after the selected turn are ignored.
    """
    target = (int(checkpoint), int(turn))
    tasks: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for row in rows:
        cursor = _row_cursor(row)
        if cursor is None:
            continue
        if cursor[0] > target[0] or (cursor[0] == target[0] and cursor[1] > target[1]):
            break
        name = str(row.get("name") or "")
        if name not in _TASK_MUTATIONS:
            continue
        kind = str(row.get("kind") or "")
        if kind == "tool_call":
            pending.append(row)
            continue
        if kind != "tool_result":
            continue
        call_id = str(row.get("call_id") or "").strip()
        call = None
        if call_id:
            call = next(
                (item for item in pending if str(item.get("call_id") or "") == call_id),
                None,
            )
        if call is None:
            call = next((item for item in pending if str(item.get("name") or "") == name), None)
        if call is not None:
            pending.remove(call)
        record = _task_record(row.get("body"))
        if record is not None:
            _upsert_task(tasks, record)
            continue
        if call is not None and not _is_task_error(row.get("body")):
            _apply_task_call(tasks, name, call.get("body"))
    for call in pending:
        _apply_task_call(tasks, str(call.get("name") or ""), call.get("body"))
    return tasks


def context_membership(rows: list[dict[str, Any]], checkpoint: int, turn: int) -> list[dict[str, Any]]:
    """One flag per history row: its content was still in the window at the end of `turn`.

    The count is of rows, not of their text. The selected turn is included.
    Rows after that turn are out.
    """
    return membership_from_flags(rows, _replay(rows, checkpoint, turn).flags)


def reconstruct_turn_context(
    rows: list[dict[str, Any]],
    *,
    checkpoint: int,
    turn: int,
    cost_points: list[dict[str, Any]] | None = None,
    outline: dict[str, Any] | None = None,
    request: tuple[list[dict[str, Any]], dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Context of one turn: the request the model was sent.

    A turn with no recorded request is "not recorded": no items, no notices,
    no membership. The log is never replayed to guess what was sent.
    """
    if request is None:
        points = align_cost_turns(list(cost_points or []), outline)
        cost = cost_row_for_turn(points, checkpoint, turn) or {}
        stats = occupancy(
            prompt_tokens=int(cost.get("prompt_tokens") or 0),
            context_length=cost.get("context_length"),
        )
        return {
            "checkpoint": int(checkpoint),
            "turn": int(turn),
            **stats,
            "cached_tokens": int(cost.get("cached_tokens") or 0),
            "cache_write_tokens": int(cost.get("cache_write_tokens") or 0),
            "other_tokens": stats["prompt_tokens"],
            "items": [],
            "notices": [],
            "membership": [],
            "request_recorded": False,
            "tasks": task_snapshot(rows, checkpoint=checkpoint, turn=turn),
        }
    replay = _replay(rows, checkpoint, turn)
    entries, texts = request
    own = _target_call_ids(rows, checkpoint, turn)
    messages, sent, stubbed = _project_request(replay, entries, texts, own)
    messages = assign_indexes(messages)
    flags = _projected_flags(replay, sent, stubbed)
    notices = [
        {
            "kind": "system" if isinstance(message, SystemMessage) else "human",
            "id": str(getattr(message, "id", "") or ""),
            "chars": len(_as_text(message.content)),
            "text": _as_text(message.content),
        }
        for message in messages
        if isinstance(message, (SystemMessage, HumanMessage))
    ]
    by_id: dict[int, BaseMessage] = {}
    for message in messages:
        ctx_id = message_ctx_id(message)
        if ctx_id is not None:
            by_id[int(ctx_id)] = message
    items = []
    for row in context_rows(messages):
        ctx_id = int(row["id"])
        message = by_id.get(ctx_id)
        text = _as_text(getattr(message, "content", "")) if message is not None else ""
        offloaded = bool(row.get("offloaded")) or (message is not None and is_offloaded(message))
        if isinstance(message, ToolMessage) and str(message.tool_call_id or "") in stubbed:
            offloaded = True
        items.append(
            {
                "id": ctx_id,
                "kind": row.get("kind") or "item",
                "tool_name": row.get("tool_name") or "",
                "source_id": row.get("source_id") or "",
                "chars": int(row.get("chars") or len(text)),
                "offloaded": offloaded,
                "text": text,
            }
        )
    points = align_cost_turns(list(cost_points or []), outline)
    cost = cost_row_for_turn(points, checkpoint, turn) or {}
    prompt_tokens = int(cost.get("prompt_tokens") or 0)
    context_length = cost.get("context_length")
    stats = occupancy(prompt_tokens=prompt_tokens, context_length=context_length)
    estimated = sum(int(item.get("chars") or 0) for item in items) / CHARS_PER_TOKEN
    other_tokens = max(0, int(round(stats["prompt_tokens"] - estimated)))
    return {
        "checkpoint": int(checkpoint),
        "turn": int(turn),
        **stats,
        "cached_tokens": int(cost.get("cached_tokens") or 0),
        "cache_write_tokens": int(cost.get("cache_write_tokens") or 0),
        "other_tokens": other_tokens,
        "items": items,
        "notices": notices,
        "membership": membership_from_flags(rows, flags),
        "request_recorded": True,
        "tasks": task_snapshot(rows, checkpoint=checkpoint, turn=turn),
    }


def turn_context_for_run(
    run_dir: Any,
    *,
    checkpoint: int,
    turn: int,
) -> dict[str, Any]:
    from pathlib import Path

    from graph_building.progress import history_outline

    folder = Path(run_dir)
    rows = read_execution_rows(folder)
    outline = history_outline(rows)
    points = load_cost_series(folder)
    from graph_building.context_requests import load_request

    return reconstruct_turn_context(
        rows,
        checkpoint=checkpoint,
        turn=turn,
        cost_points=points,
        outline=outline,
        request=load_request(folder, int(checkpoint), int(turn)),
    )
