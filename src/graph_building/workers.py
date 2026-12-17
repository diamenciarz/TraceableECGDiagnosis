"""Worker/subagent activity log for the Build Knowledge Base Subagents panel.

One JSONL file per run. Status snapshots are folded from that file plus
``model_call`` rows already loaded for the run. The file is small: lifecycle
events and tool calls, not the lead execution log.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import append_text
from ecgpipeline.file_queue import file_access
from graph_building.paths import WORKERS_FILENAME
from run_records.context import bound_agent, current_agent
from run_records.workers_log import (
    LEAD_ROLES,
    SUBAGENT_ROLES,
    fold_cache_hits,
    fold_worker_events,
    is_subagent_role,
    is_subagent_row,
)

WORKER_STATUSES = ("queued", "running", "finished", "failed", "stopped")
_RESULT_LIMIT = 240
_ARGUMENT_LIMIT = 2000


def workers_path(run_path: Path) -> Path:
    return Path(run_path) / WORKERS_FILENAME


def empty_subagents() -> dict[str, Any]:
    return {"queue_count": 0, "workers": [], "cache_hits": []}


def dispatch_turn(run_path: Path) -> tuple[int, int]:
    """Lead checkpoint/turn at the moment workers are dispatched.

    Prefers the lead progress-logger ContextVar. LangGraph may run tools on
    another thread where that var is unset, so the fallback uses in-memory
    execution-log counters restored at ``RunState.load``.
    """
    from graph_building.progress import current_lead_turn

    current = current_lead_turn()
    if current is not None and current[1] >= 0:
        return current
    return last_execution_turn(run_path)


def last_execution_turn(run_path: Path) -> tuple[int, int]:
    """Checkpoint index and turn from the run's in-memory execution log cursor."""
    try:
        from graph_building.run_state import get_run_state

        return get_run_state(run_path).logs.execution.current_turn()
    except Exception:
        return 0, 0


def load_worker_events(run_path: Path) -> list[dict[str, Any]]:
    path = workers_path(run_path)
    with file_access(path):
        if not path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict):
                        rows.append(row)
        except OSError:
            return []
        return rows


def record_worker_event(run_path: Path, event: dict[str, Any]) -> dict[str, Any]:
    """Append one subagent event through the run log registry."""
    payload = dict(event)
    payload.setdefault("kind", "subagent")
    payload.setdefault("at", datetime.now(timezone.utc).isoformat())
    from graph_building.run_state import LOG_STREAM_WORKERS, get_run_state

    get_run_state(run_path).logs.append(LOG_STREAM_WORKERS, payload)
    return payload


def _cap(value: Any, limit: int = _ARGUMENT_LIMIT) -> Any:
    if isinstance(value, str) and len(value) > limit:
        extra = len(value) - limit
        return value[:limit] + f"…[+{extra} chars]"
    if isinstance(value, dict):
        return {str(key): _cap(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [_cap(item, limit) for item in value]
    return value


def _summary(result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        text = result.strip()
    else:
        try:
            text = json.dumps(result, ensure_ascii=False, default=str)
        except TypeError:
            text = str(result)
    if len(text) > _RESULT_LIMIT and not text.startswith("Error:"):
        text = text[:_RESULT_LIMIT] + "…"
    return text


def _put_call_ids(event: dict[str, Any], *, call_id: str | None = None, parent_call_id: str | None = None) -> None:
    call = str(call_id or "").strip()
    if call:
        event["call_id"] = call
    parent_call = str(parent_call_id or "").strip()
    if parent_call:
        event["parent_call_id"] = parent_call


def record_worker_tool(
    run_path: Path,
    *,
    worker_id: str,
    tool: str,
    arguments: Any = None,
    result: Any = None,
    parent_id: str | None = None,
    role: str | None = None,
    checkpoint_index: int | None = None,
    turn: int | None = None,
    section_id: str | None = None,
    verdict: str | None = None,
    call_id: str | None = None,
    parent_call_id: str | None = None,
    started_at: str | None = None,
    ended_at: str | None = None,
    rule_id: str | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": "tool",
        "worker_id": str(worker_id or "").strip(),
        "parent_id": str(parent_id).strip() if parent_id else None,
        "role": str(role).strip() if role else None,
        "tool": str(tool or "").strip() or "tool",
        "arguments": _cap(arguments),
        "result_summary": _summary(result),
    }
    if checkpoint_index is not None:
        event["checkpoint_index"] = int(checkpoint_index)
    if turn is not None:
        event["turn"] = int(turn)
    if section_id:
        event["section_id"] = str(section_id)
    if rule_id:
        event["rule_id"] = str(rule_id)
    if verdict:
        event["verdict"] = str(verdict)
    if started_at:
        event["started_at"] = str(started_at)
    if ended_at:
        event["ended_at"] = str(ended_at)
    _put_call_ids(event, call_id=call_id, parent_call_id=parent_call_id)
    return record_worker_event(run_path, event)


def record_worker_tool_start(
    run_path: Path,
    *,
    worker_id: str,
    tool: str,
    arguments: Any = None,
    parent_id: str | None = None,
    role: str | None = None,
    checkpoint_index: int | None = None,
    turn: int | None = None,
    section_id: str | None = None,
    call_id: str | None = None,
    parent_call_id: str | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": "tool_call",
        "worker_id": str(worker_id or "").strip(),
        "parent_id": str(parent_id).strip() if parent_id else None,
        "role": str(role).strip() if role else None,
        "tool": str(tool or "").strip() or "tool",
        "arguments": _cap(arguments),
    }
    if checkpoint_index is not None:
        event["checkpoint_index"] = int(checkpoint_index)
    if turn is not None:
        event["turn"] = int(turn)
    if section_id:
        event["section_id"] = str(section_id)
    _put_call_ids(event, call_id=call_id, parent_call_id=parent_call_id)
    return record_worker_event(run_path, event)


def next_spawn_id(run_path: Path, role: str) -> str:
    prefix = f"{str(role or 'subagent').strip() or 'subagent'}-"
    n = 1
    for event in load_worker_events(run_path):
        worker_id = str(event.get("worker_id") or "")
        if not worker_id.startswith(prefix):
            continue
        tail = worker_id[len(prefix) :]
        try:
            n = max(n, int(tail) + 1)
        except (TypeError, ValueError):
            continue
    return f"{prefix}{n}"


@contextmanager
def running_subagent(
    run_path: Path,
    *,
    role: str,
    parent_id: str | None = None,
    label: str = "",
) -> Iterator[str]:
    """Bind a spawn_* child, record started/finished/failed, and stamp costs."""
    root = Path(run_path)
    agent = current_agent()
    parent = str(parent_id or "").strip()
    if not parent and agent is not None:
        parent = str(agent.agent_id or "").strip()
    parent = parent or "lead"
    checkpoint, turn = dispatch_turn(root)
    worker_id = next_spawn_id(root, role)
    from graph_building.progress import current_tool_call_id

    base = {
        "worker_id": worker_id,
        "parent_id": parent,
        "role": str(role or "subagent").strip() or "subagent",
        "checkpoint_index": checkpoint,
        "turn": turn,
    }
    parent_call = current_tool_call_id()
    if parent_call:
        base["parent_call_id"] = parent_call
    if label:
        base["label"] = str(label)[:240]
    record_worker_event(root, {"event": "started", **base})
    try:
        with bound_agent(
            root,
            agent_id=worker_id,
            parent_id=parent,
            role=str(role or "subagent"),
            checkpoint_index=checkpoint,
            turn=turn,
        ):
            yield worker_id
    except Exception as exc:
        from graph_building.control import RunStopped

        status = "stopped" if isinstance(exc, RunStopped) else "failed"
        record_worker_event(
            root,
            {"event": status, **base, "error": str(exc)[:500]},
        )
        raise
    record_worker_event(root, {"event": "finished", **base})


def _money(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 8)


def attach_worker_costs(
    workers: list[dict[str, Any]],
    cost_rows: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Add per-worker tokens and USD from ``model_call`` rows (step records) tagged with agent_id."""
    from ecgpipeline.llm_cost import provider_usd

    by_id: dict[str, dict[str, Any]] = {}
    for row in cost_rows or []:
        if not is_subagent_row(row):
            continue
        worker_id = str(row.get("agent_id") or "").strip()
        if not worker_id:
            continue
        bucket = by_id.setdefault(
            worker_id,
            {"prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0, "has_usd": False},
        )
        bucket["prompt_tokens"] += max(0, int(row.get("prompt_tokens") or 0))
        bucket["completion_tokens"] += max(0, int(row.get("completion_tokens") or 0))
        charge = provider_usd(row)
        if charge is not None:
            bucket["usd"] += float(charge)
            bucket["has_usd"] = True
    for worker in workers:
        bucket = by_id.get(worker["id"])
        if bucket is None:
            continue
        worker["prompt_tokens"] = bucket["prompt_tokens"]
        worker["completion_tokens"] = bucket["completion_tokens"]
        worker["usd"] = _money(bucket["usd"]) if bucket["has_usd"] else None
    return workers


def subagents_payload(
    run_path: Path,
    cost_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Structured workers for the status payload. Reads workers.jsonl only."""
    events = load_worker_events(run_path)
    workers = attach_worker_costs(fold_worker_events(events), cost_rows)
    from ecgpipeline.worker_threads import load_worker_thread

    for worker in workers:
        worker["has_thread"] = bool(load_worker_thread(run_path, str(worker.get("id") or "")))
    queue_count = sum(1 for worker in workers if worker["status"] == "queued")
    return {
        "queue_count": queue_count,
        "workers": workers,
        "cache_hits": fold_cache_hits(events),
    }


def group_workers_by_turn(workers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Workers grouped by lead checkpoint/turn, turn order preserved."""
    groups: list[dict[str, Any]] = []
    index_for: dict[tuple[int, int], int] = {}
    for worker in workers:
        try:
            checkpoint = int(worker.get("checkpoint_index") or 0)
        except (TypeError, ValueError):
            checkpoint = 0
        try:
            turn = int(worker.get("turn") or 0)
        except (TypeError, ValueError):
            turn = 0
        key = (checkpoint, turn)
        if key not in index_for:
            index_for[key] = len(groups)
            groups.append(
                {
                    "checkpoint_index": checkpoint,
                    "turn": turn,
                    "workers": [],
                }
            )
        groups[index_for[key]]["workers"].append(worker)
    return groups


class WorkerActivityLogger:
    """Duck-typed progress logger: live tool starts into workers.jsonl, not the lead record."""

    def __init__(
        self,
        run_path: Path,
        *,
        worker_id: str,
        parent_id: str | None = None,
        role: str | None = None,
        checkpoint_index: int = 0,
        turn: int = 0,
        section_id: str = "",
    ):
        self.run_path = Path(run_path)
        self.worker_id = str(worker_id)
        self.parent_id = parent_id
        self.role = role
        self.checkpoint_index = int(checkpoint_index)
        self.turn = int(turn)
        self.section_id = str(section_id or "")
        self.last_file_name = ""

    def begin_turn(self) -> int:
        return self.turn

    def begin_llm_turn(self) -> int:
        return self.turn

    def consume_llm_turn(self) -> int:
        return self.turn

    def on_thought(self, content: str, duration_s: float | None = None) -> None:
        return None

    def on_tool_start(
        self,
        tool_name: str,
        tool_input: Any,
        call_id: str = "",
    ) -> dict[str, Any] | None:
        if not str(tool_name or "").strip():
            return None
        return record_worker_tool_start(
            self.run_path,
            worker_id=self.worker_id,
            tool=str(tool_name),
            arguments=tool_input,
            parent_id=self.parent_id,
            role=self.role,
            checkpoint_index=self.checkpoint_index,
            turn=self.turn,
            section_id=self.section_id,
            call_id=call_id,
            parent_call_id=self.worker_id,
        )

    def on_tool_end(
        self, tool_name: str, tool_output: Any, call_id: str = "", pointer: str | None = None
    ) -> None:
        return None

    def on_complete(self, summary: str) -> None:
        return None

    def on_error(self, error_type: str, error_message: str) -> None:
        return None
