"""Progress logging and streaming helpers for agent runs."""

from __future__ import annotations

import re
import threading
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline import step_records
from ecgpipeline.atomic_io import append_text
from ecgpipeline.file_queue import file_access
from graph_building.control import stop_requested
from graph_building.sources import file_name_from_source

TURN_BUCKET = 100
HISTORY_KINDS = frozenset({"thought", "tool_call", "tool_result", "checkpoint", "error", "complete"})
_THOUGHT_INDEX_RE = re.compile(r"^\[#\d+(?:\s+offloaded thought)?\]\s*", re.IGNORECASE)
_CURRENT_TURN: ContextVar[tuple[int, int] | None] = ContextVar("builder_current_turn", default=None)
_CURRENT_TOOL_CALL: ContextVar[str | None] = ContextVar("builder_tool_call_id", default=None)
_LOGGERS_GUARD = threading.Lock()
_LOGGERS: dict[str, "RunProgressLogger"] = {}
_STAMPS_GUARD = threading.Lock()
_STAMPS: dict[tuple[str, str], dict[str, Any]] = {}


def current_lead_turn() -> tuple[int, int] | None:
    """Checkpoint index and turn of the lead agent on this thread, if a turn is open."""
    return _CURRENT_TURN.get()


def current_tool_call_id() -> str | None:
    """Tool-call id of the tool running on this thread or task, if any."""
    value = _CURRENT_TOOL_CALL.get()
    text = str(value or "").strip()
    return text or None


def _logger_key(run_path: Path | None) -> str:
    if run_path is None:
        return ""
    try:
        return str(Path(run_path).resolve())
    except OSError:
        return str(Path(run_path))


def register_progress_logger(logger: "RunProgressLogger") -> None:
    key = _logger_key(logger.run_path)
    if not key:
        return
    with _LOGGERS_GUARD:
        _LOGGERS[key] = logger


def _progress_logger_for(run_path: Path | None) -> "RunProgressLogger | None":
    key = _logger_key(run_path)
    if not key:
        return None
    with _LOGGERS_GUARD:
        return _LOGGERS.get(key)


def _call_id_from_request(request: Any) -> str:
    tool_call = getattr(request, "tool_call", None) or {}
    if isinstance(tool_call, dict):
        return str(tool_call.get("id") or "").strip()
    return str(getattr(tool_call, "id", "") or "").strip()


def _stamp_key(run_path: Path | None, call_id: str) -> tuple[str, str] | None:
    call = str(call_id or "").strip()
    if not call:
        return None
    return (_logger_key(run_path), call)


def stamp_tool_start(run_path: Path | None, call_id: str) -> None:
    key = _stamp_key(run_path, call_id)
    if key is not None:
        with _STAMPS_GUARD:
            _STAMPS[key] = {
                "started_at": datetime.now(timezone.utc).isoformat(),
                "perf_start": time.perf_counter(),
            }
    logger = _progress_logger_for(run_path)
    if logger is None:
        return
    logger.stamp_execution(call_id, started=True)


def stamp_tool_end(run_path: Path | None, call_id: str) -> None:
    key = _stamp_key(run_path, call_id)
    if key is not None:
        ended_at = datetime.now(timezone.utc).isoformat()
        with _STAMPS_GUARD:
            stamp = _STAMPS.get(key)
            if stamp is not None:
                stamp["ended_at"] = ended_at
                start = stamp.get("perf_start")
                if isinstance(start, (int, float)):
                    stamp["duration_s"] = time.perf_counter() - float(start)
    logger = _progress_logger_for(run_path)
    if logger is None:
        return
    logger.stamp_execution(call_id, started=False)


def execution_stamp(run_path: Path | None, call_id: str) -> dict[str, Any] | None:
    """Middleware start/end stamps for this call, if wrap_tool_call is running it."""
    key = _stamp_key(run_path, call_id)
    if key is None:
        return None
    with _STAMPS_GUARD:
        stamp = _STAMPS.get(key)
        if stamp is None:
            return None
        return {name: value for name, value in stamp.items() if name != "perf_start"}


def clear_execution_stamp(run_path: Path | None, call_id: str) -> None:
    key = _stamp_key(run_path, call_id)
    if key is None:
        return
    with _STAMPS_GUARD:
        _STAMPS.pop(key, None)


def track_tool_call(request: Any, handler: Any, *, run_path: Path | None = None) -> Any:
    """Stamp execution times and bind the call id for the duration of handler()."""
    call_id = _call_id_from_request(request)
    token = _CURRENT_TOOL_CALL.set(call_id or None)
    stamp_tool_start(run_path, call_id)
    try:
        return handler(request)
    finally:
        stamp_tool_end(run_path, call_id)
        clear_execution_stamp(run_path, call_id)
        _CURRENT_TOOL_CALL.reset(token)


async def atrack_tool_call(request: Any, handler: Any, *, run_path: Path | None = None) -> Any:
    call_id = _call_id_from_request(request)
    token = _CURRENT_TOOL_CALL.set(call_id or None)
    stamp_tool_start(run_path, call_id)
    try:
        return await handler(request)
    finally:
        stamp_tool_end(run_path, call_id)
        clear_execution_stamp(run_path, call_id)
        _CURRENT_TOOL_CALL.reset(token)


def _text_from_block(item: Any) -> str:
    """String from a LangChain content block (text or reasoning)."""
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return ""
    kind = str(item.get("type") or "")
    if kind not in {"", "text", "output_text", "reasoning", "thinking"}:
        return ""
    for key in ("text", "content", "reasoning", "thinking"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def message_text(message: Any) -> str:
    """Visible assistant text, including reasoning fields when present."""
    parts: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            parts.append(text)

    content = getattr(message, "content", None)
    if isinstance(content, str):
        add(content)
    elif isinstance(content, list):
        for item in content:
            add(_text_from_block(item))
    blocks = getattr(message, "content_blocks", None)
    if isinstance(blocks, list):
        for item in blocks:
            add(_text_from_block(item))
    kwargs = getattr(message, "additional_kwargs", None) or {}
    for key in ("reasoning_content", "reasoning", "thinking"):
        value = kwargs.get(key)
        if isinstance(value, str):
            add(value)
        elif isinstance(value, dict):
            add(_text_from_block(value))
    return "\n".join(parts)


def thought_text(content: Any) -> str | None:
    """Assistant prose, or None when the body is only a context index / offload stub."""
    text = str(content or "").strip()
    if not text:
        return None
    text = _THOUGHT_INDEX_RE.sub("", text).strip()
    return text or None


class RunProgressLogger:
    """Append one JSONL item per thought, tool call, tool result, or checkpoint."""

    def __init__(
        self,
        run_path: Path,
        print_to_stdout: bool = True,
        total_documents: int = 0,
        agent_id: str = "",
        parent_id: str | None = None,
        role: str | None = None,
    ):
        self.run_path = Path(run_path)
        # The lead's step opens before its first turn row, so ``started`` leads its record.
        step_records.mark_started(self._steps_dir(), step_records.EXECUTION_STEP_ID)
        self.log_path = self._execution_log_path()
        self.print_to_stdout = print_to_stdout
        self.total_documents = total_documents
        self.agent_id = str(agent_id or "")
        self.parent_id = parent_id
        self.role = role
        self._start = time.perf_counter()
        self._checkpoint_index = 0
        self._turn = -1
        self._turn_open = False
        self._llm_opened = False
        self._pending: dict[str, dict[str, Any]] = {}
        self._pending_lock = threading.Lock()
        self.last_file_name: str = ""
        self._ensure_dir()
        register_progress_logger(self)
        self._sync_from_logs()

    def _steps_dir(self) -> Path:
        """The folder whose ``steps/`` holds this run's records (``<run>/work`` for a standalone builder run)."""
        return step_records.standalone_work_dir(self.run_path)

    def _execution_log_path(self) -> Path:
        """The lead's step record: its turn rows share ``work/steps/lead/record.jsonl`` with its model calls."""
        from graph_building.run_state import LOG_STREAM_EXECUTION

        return self._run_logs().path_for(LOG_STREAM_EXECUTION)

    def _run_logs(self):
        from graph_building.run_state import get_run_state

        return get_run_state(self.run_path).logs

    def _sync_from_logs(self) -> None:
        cursor = self._run_logs().execution
        self._checkpoint_index = cursor.checkpoint_index
        self._turn = cursor.turn
        _CURRENT_TURN.set((self._checkpoint_index, self._turn))

    def _sync_cursor_from_entry(self, entry: dict[str, Any]) -> None:
        cursor = self._run_logs().execution
        cursor.apply_row(entry)
        self._checkpoint_index = cursor.checkpoint_index
        self._turn = cursor.turn
        if str(entry.get("kind") or "") == "checkpoint":
            self._turn_open = False
        _CURRENT_TURN.set((self._checkpoint_index, self._turn))

    def _ensure_dir(self) -> None:
        self.run_path.mkdir(parents=True, exist_ok=True)

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _elapsed_ms(self) -> int:
        return int((time.perf_counter() - self._start) * 1000)

    @property
    def checkpoint_index(self) -> int:
        return self._checkpoint_index

    @property
    def turn(self) -> int:
        return self._turn

    def _open_turn(self) -> int:
        self._turn += 1
        self._turn_open = True
        cursor = self._run_logs().execution
        cursor.turn = self._turn
        cursor.checkpoint_index = self._checkpoint_index
        cursor.turn_open = True
        _CURRENT_TURN.set((self._checkpoint_index, self._turn))
        return self._turn

    def begin_turn(self) -> int:
        """Start a model turn. Tool results reuse this turn until the next begin_turn."""
        with file_access(self.log_path):
            return self._open_turn()

    def begin_llm_turn(self) -> int:
        """Open a turn from the LLM start callback so the model_call record can stamp it."""
        with file_access(self.log_path):
            self._llm_opened = True
            return self._open_turn()

    def consume_llm_turn(self) -> int:
        """Reuse the turn opened on LLM start, or open one if that callback did not fire."""
        with file_access(self.log_path):
            if self._llm_opened:
                self._llm_opened = False
                return self._turn
            return self._open_turn()

    def _echo(self, title: str) -> None:
        if not self.print_to_stdout:
            return
        preview = title if len(title) <= 240 else title[:240] + "…"
        print(preview)

    def _write_entry(
        self,
        kind: str,
        *,
        title: str,
        name: str = "",
        body: Any = None,
        duration_s: float | None = None,
        turn: int | None = None,
        call_id: str = "",
        parent_call_id: str = "",
        pointer: str | None = None,
    ) -> dict[str, Any]:
        """Caller holds the log queue. ``pointer``: what the model saw in place of ``body``."""
        entry: dict[str, Any] = {
            "timestamp": self._now(),
            "elapsed_ms": self._elapsed_ms(),
            "kind": kind,
            "checkpoint_index": self._checkpoint_index,
            "title": title,
            "name": name,
        }
        if turn is not None:
            entry["turn"] = turn
        elif kind not in {"checkpoint", "system", "task"}:
            if not self._turn_open:
                self._open_turn()
            entry["turn"] = self._turn
        if body is not None:
            entry["body"] = body
        if duration_s is not None:
            entry["duration_s"] = duration_s
        if pointer:
            entry["pointer"] = pointer
        call = str(call_id or "").strip()
        if call:
            entry["call_id"] = call
        parent = str(parent_call_id or "").strip()
        if parent:
            entry["parent_call_id"] = parent
        from graph_building.run_state import LOG_STREAM_EXECUTION

        self._run_logs().append(LOG_STREAM_EXECUTION, entry)
        self._sync_cursor_from_entry(entry)
        return entry

    def _append(
        self,
        kind: str,
        *,
        title: str,
        name: str = "",
        body: Any = None,
        duration_s: float | None = None,
        turn: int | None = None,
    ) -> dict[str, Any]:
        with file_access(self.log_path):
            entry = self._write_entry(
                kind,
                title=title,
                name=name,
                body=body,
                duration_s=duration_s,
                turn=turn,
            )
        self._echo(title)
        return entry

    def on_system(self, content: str) -> dict[str, Any]:
        """Record the system prompt this run sent. Does not open a model turn."""
        return self._append("system", title="System prompt", body=str(content or ""))

    def on_task(self, content: str) -> dict[str, Any]:
        """Record the human task this run sent. Does not open a model turn."""
        return self._append("task", title="Human task", body=str(content or ""))

    def on_thought(self, content: str, duration_s: float | None = None) -> dict[str, Any] | None:
        with file_access(self.log_path):
            text = thought_text(content)
            if not text:
                return None
            if not self._turn_open:
                self._open_turn()
            entry = self._write_entry(
                "thought",
                title="Thought",
                body=text,
                duration_s=duration_s,
            )
        self._echo("Thought")
        return entry

    def on_tool_start(
        self,
        tool_name: str,
        tool_input: Any,
        call_id: str = "",
    ) -> dict[str, Any] | None:
        with file_access(self.log_path):
            if not tool_name or not str(tool_name).strip():
                return None
            if isinstance(tool_input, dict):
                source_id = tool_input.get("source_id") or tool_input.get("id")
                if source_id:
                    file_name = file_name_from_source(str(source_id))
                    if file_name:
                        self.last_file_name = file_name
            if not self._turn_open:
                self._open_turn()
            safe_input = self._redact_for_log(tool_input)
            call = str(call_id or "").strip() or f"anon-{uuid.uuid4().hex}"
            entry = self._write_entry(
                "tool_call",
                title=f"Called {tool_name}",
                name=str(tool_name),
                body=safe_input,
                call_id=call,
            )
            with self._pending_lock:
                self._pending[call] = {
                    "call_id": call,
                    "tool": str(tool_name),
                    "arguments": safe_input,
                    "started_at": entry["timestamp"],
                    "turn": entry.get("turn"),
                }
        self._echo(entry["title"])
        return entry

    def stamp_execution(self, call_id: str, *, started: bool) -> None:
        """Record when the tool middleware actually ran this call."""
        call = str(call_id or "").strip()
        if not call:
            return
        with file_access(self.log_path):
            with self._pending_lock:
                pending = self._pending.get(call)
                if pending is None:
                    return
                if started:
                    pending["started_at"] = self._now()
                    pending["perf_start"] = time.perf_counter()
                    return
                pending["ended_at"] = self._now()
                start = pending.get("perf_start")
                if isinstance(start, (int, float)):
                    pending["duration_s"] = time.perf_counter() - float(start)

    def _pop_pending(self, call_id: str) -> dict[str, Any] | None:
        """Caller holds the execution-log queue."""
        call = str(call_id or "").strip()
        if not call:
            return None
        with self._pending_lock:
            return self._pending.pop(call, None)

    def _redact_for_log(self, value: Any) -> Any:
        try:
            from run_records.redact import redact

            return redact(value)
        except Exception:
            return value

    def _run_record_agent(self) -> tuple[str, str | None, str | None]:
        agent_id = str(self.agent_id or "").strip()
        parent_id = self.parent_id
        role = self.role
        if agent_id:
            return agent_id, parent_id, role
        try:
            from run_records import current_agent

            agent = current_agent()
        except Exception:
            agent = None
        if agent is not None and agent.agent_id:
            return agent.agent_id, parent_id or agent.parent_id, role or agent.role
        return "builder", parent_id, role

    def _write_run_record(
        self,
        pending: dict[str, Any] | None,
        tool_name: str,
        tool_output: Any,
        ended_at: str,
        call_id: str = "",
    ) -> None:
        try:
            from run_records import log_tool_call

            agent_id, parent_id, role = self._run_record_agent()
            pending = pending or {}
            log_tool_call(
                self.run_path,
                agent_id=agent_id,
                parent_id=parent_id,
                role=role,
                tool=str(tool_name or pending.get("tool") or "tool"),
                arguments=None if not pending else pending.get("arguments"),
                result=tool_output,
                started_at=None if not pending else pending.get("started_at"),
                ended_at=ended_at,
                call_id=call_id or pending.get("call_id"),
                turn=pending.get("turn") if pending else None,
            )
        except Exception:
            return

    def on_tool_end(
        self,
        tool_name: str,
        tool_output: Any,
        call_id: str = "",
        pointer: str | None = None,
    ) -> dict[str, Any]:
        with file_access(self.log_path):
            call = str(call_id or "").strip()
            pending = self._pop_pending(call)
            duration_s = None if pending is None else pending.get("duration_s")
            if duration_s is None and pending is not None:
                start = pending.get("perf_start")
                if isinstance(start, (int, float)):
                    duration_s = time.perf_counter() - float(start)
            entry = self._write_entry(
                "tool_result",
                title=f"{tool_name} returned",
                name=str(tool_name or "tool"),
                body=self._redact_for_log(tool_output),
                duration_s=duration_s,
                call_id=call,
                pointer=pointer,
            )
            ended_at = str((pending or {}).get("ended_at") or entry.get("timestamp") or "")
        self._echo(entry["title"])
        self._write_run_record(pending, str(tool_name or ""), tool_output, ended_at, call)
        return entry

    def on_checkpoint(self, label: str, checkpoint_path: Path) -> dict[str, Any]:
        with file_access(self.log_path):
            entry = self._write_entry(
                "checkpoint",
                title=str(label),
                name=str(label),
                body=str(checkpoint_path),
                turn=None,
            )
            self._turn = -1
            self._turn_open = False
            self._llm_opened = False
            _CURRENT_TURN.set((self._checkpoint_index, self._turn))
        self._echo(str(label))
        return entry

    def on_progress(self, percent: float, note: str = "") -> None:
        return None

    def stopped(self) -> bool:
        return stop_requested(self.run_path)

    def on_complete(self, summary: str) -> dict[str, Any]:
        return self._append("complete", title=str(summary or "complete"), body=summary)

    def on_audit_summary(self, open_count: int, open_by_check: dict[str, Any]) -> dict[str, Any]:
        detail = ", ".join(f"{key}: {value}" for key, value in sorted(open_by_check.items()))
        title = f"Audit: {int(open_count)} open flags ({detail})"
        return self._append("complete", title=title, name="audit", body=dict(open_by_check))

    def on_error(self, error_type: str, error_message: str) -> dict[str, Any]:
        return self._append(
            "error",
            title=f"{error_type}: {error_message}",
            name=str(error_type),
            body=error_message,
        )

    def flush_message(self) -> None:
        return None

    def on_message_chunk(self, role: str, content: str) -> None:
        return None

    def log(self, event_type: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
        """Map leftover callers onto the new kinds."""
        if event_type == "stopped":
            return self.on_complete(message)
        if event_type in {"error", "complete"}:
            return self._append(event_type, title=message, body=details)
        return self._append("complete", title=message, body=details)


def history_outline(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Checkpoint names and turn counts. Unnamed last index is Current.

    Each checkpoint also lists tool names and the turns that called them, so
    Run Progress can filter without reading every history bucket.
    """
    named: dict[int, str] = {}
    turns: dict[int, set[int]] = {}
    tools: dict[int, dict[str, set[int]]] = {}
    max_seen = -1
    for row in rows:
        kind = str(row.get("kind") or "")
        try:
            index = int(row.get("checkpoint_index"))
        except (TypeError, ValueError):
            continue
        max_seen = max(max_seen, index)
        if kind == "checkpoint":
            named[index] = str(row.get("name") or row.get("title") or f"checkpoint {index}")
            continue
        try:
            turn = int(row.get("turn"))
        except (TypeError, ValueError):
            continue
        turns.setdefault(index, set()).add(turn)
        if kind in {"tool_call", "tool_result"}:
            name = str(row.get("name") or "").strip()
            if name:
                tools.setdefault(index, {}).setdefault(name, set()).add(turn)
    if max_seen < 0:
        return {"checkpoints": []}
    end = max_seen
    if named:
        end = max(end, max(named) + 1)
    checkpoints: list[dict[str, Any]] = []
    for index in range(end + 1):
        turn_ids = turns.get(index) or set()
        if index not in named and index not in turns and index != end:
            continue
        checkpoint: dict[str, Any] = {
            "index": index,
            "name": named.get(index) or "Current",
            "turn_count": (max(turn_ids) + 1) if turn_ids else 0,
        }
        named_tools = tools.get(index) or {}
        if named_tools:
            checkpoint["tools"] = {
                name: sorted(turn_ids)
                for name, turn_ids in sorted(named_tools.items())
            }
        checkpoints.append(checkpoint)
    return {"checkpoints": checkpoints}


def history_window(
    rows: list[dict[str, Any]],
    checkpoint_index: int,
    from_turn: int,
    to_turn: int,
) -> dict[str, Any]:
    """Items for turns in [from_turn, to_turn) of one checkpoint."""
    start = max(0, int(from_turn))
    end = max(start, int(to_turn))
    if end - start > TURN_BUCKET:
        end = start + TURN_BUCKET
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        kind = str(row.get("kind") or "")
        if kind in {"checkpoint", "system", "task"}:
            continue
        try:
            index = int(row.get("checkpoint_index"))
            turn = int(row.get("turn"))
        except (TypeError, ValueError):
            continue
        if index != int(checkpoint_index) or turn < start or turn >= end:
            continue
        if str(row.get("kind") or "") == "thought" and thought_text(row.get("body")) is None:
            continue
        grouped.setdefault(turn, []).append(row)
    return {
        "turns": [
            {"turn": turn, "items": grouped[turn]}
            for turn in sorted(grouped)
        ]
    }


def read_execution_rows(run_dir: Path) -> list[dict[str, Any]]:
    """A standalone builder run's lead turn rows, from ``<run_dir>/work/steps/lead/record.jsonl``."""
    return step_records.execution_rows(step_records.standalone_work_dir(run_dir))
