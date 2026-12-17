"""How a reasoning worker ends: status, timeout, cancel, reclaim (STA-370).

``started`` sets the index to ``running``. Every exit — result, question,
exception, budget-stop, cancellation, or wall-clock timeout — must record a
terminal event so ``wait_for_workers`` cannot keep a dead worker in the
running count. Callers go through ``mark_worker_ended`` (idempotent).
"""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from concurrent.futures import Future

from reasoning.worker_log import (
    load_worker_events,
    load_worker_index,
    record_worker_event,
)

LEAD_STATE_CANCELLED = "cancelled"
LEAD_STATE_DONE = "done"
LEAD_STATE_ERROR = "error"
LEAD_STATE_RUNNING = "running"
LEAD_STATE_SKIPPED = "skipped"
LEAD_STATE_SUSPENDED = "suspended"
LEAD_STATE_TIMED_OUT = "timed_out"

STATUS_ERROR = "error"
STATUS_FINISHED = "finished"
STATUS_SUSPENDED = "suspended"

# Named V7 config key (STA-370). Documented on the package config.
WORKER_WALL_CLOCK_TIMEOUT_S = "worker_wall_clock_timeout_s"

# Events that begin a run segment of a worker. The wall clock counts from the newest.
RUN_START_EVENT_KINDS = frozenset({"started", "resumed"})
TERMINAL_EVENT_KINDS = frozenset(
    {"result", "question", "error", "timed_out", "cancelled", "skipped"}
)
SETTLED_LEAD_STATES = frozenset(
    {
        LEAD_STATE_DONE,
        LEAD_STATE_ERROR,
        LEAD_STATE_SUSPENDED,
        LEAD_STATE_TIMED_OUT,
        LEAD_STATE_CANCELLED,
        LEAD_STATE_SKIPPED,
    }
)
INTERESTING_LEAD_STATES = SETTLED_LEAD_STATES
_LEAD_STATE = {
    "running": LEAD_STATE_RUNNING,
    STATUS_SUSPENDED: LEAD_STATE_SUSPENDED,
    "suspended": LEAD_STATE_SUSPENDED,
    STATUS_FINISHED: LEAD_STATE_DONE,
    "finished": LEAD_STATE_DONE,
    LEAD_STATE_DONE: LEAD_STATE_DONE,
    STATUS_ERROR: LEAD_STATE_ERROR,
    "error": LEAD_STATE_ERROR,
    LEAD_STATE_TIMED_OUT: LEAD_STATE_TIMED_OUT,
    "timed_out": LEAD_STATE_TIMED_OUT,
    LEAD_STATE_CANCELLED: LEAD_STATE_CANCELLED,
    "cancelled": LEAD_STATE_CANCELLED,
    LEAD_STATE_SKIPPED: LEAD_STATE_SKIPPED,
    "skipped": LEAD_STATE_SKIPPED,
}

REPORT_NEXT_STEP = "Write Findings and Conclusion, then submit_report."
NEVER_STARTED_REASON = "registered but never started"

_LOCK = threading.Lock()
_FUTURES: dict[tuple[str, str], Future[Any]] = {}
_CANCEL: dict[tuple[str, str], threading.Event] = {}


class WorkerTimedOut(Exception):
    """This worker exceeded ``worker_wall_clock_timeout_s``."""


class WorkerCancelled(Exception):
    """This worker was cancelled (operator stop, pool skip, or explicit cancel)."""


def lead_state(raw: str) -> str:
    text = str(raw or "").strip()
    return _LEAD_STATE.get(text, text or LEAD_STATE_RUNNING)


def worker_is_terminal(run_dir: Path, worker_id: str) -> bool:
    return lead_state(_index_state(run_dir, worker_id)) in SETTLED_LEAD_STATES


def worker_wall_clock_timeout_s(config: Mapping[str, Any] | None) -> float | None:
    """Seconds a worker may stay ``running`` before it is marked ``timed_out``."""
    return _positive_float(
        config.get(WORKER_WALL_CLOCK_TIMEOUT_S) if isinstance(config, Mapping) else None
    )


def mark_worker_ended(
    run_dir: Path,
    worker_id: str,
    kind: str,
    payload: Mapping[str, Any] | None = None,
) -> bool:
    """Record a terminal event unless this worker is already settled.

    Returns True when an event was written.
    """
    event_kind = str(kind or "").strip()
    if event_kind not in TERMINAL_EVENT_KINDS:
        event_kind = "error"
    wid = str(worker_id or "").strip()
    if not wid:
        return False
    from ecgpipeline.file_queue import file_access
    from reasoning.worker_log import worker_index_path

    body = {key: value for key, value in dict(payload or {}).items() if value is not None}
    with file_access(worker_index_path(run_dir)):
        if worker_is_terminal(run_dir, wid):
            return False
        record_worker_event(run_dir, wid, event_kind, body)
        return True


def end_kind_for_exc(exc: BaseException) -> tuple[str, str]:
    """Event kind and error text for an exception that ended a worker."""
    name = type(exc).__name__
    message = str(exc).strip() or name
    if isinstance(exc, WorkerTimedOut) or name == "WorkerTimedOut":
        return "timed_out", message
    if isinstance(exc, WorkerCancelled) or name in {
        "WorkerCancelled",
        "WorkerPoolStopped",
        "CancelledError",
    }:
        return "cancelled", message
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled", message
    return "error", message


def event_kind_for_status(status: str) -> str:
    state = lead_state(status)
    if state == LEAD_STATE_DONE:
        return "result"
    if state == LEAD_STATE_SUSPENDED:
        return "question"
    if state == LEAD_STATE_TIMED_OUT:
        return "timed_out"
    if state == LEAD_STATE_CANCELLED:
        return "cancelled"
    return "error"


def register_worker_future(run_dir: Path, worker_id: str, future: Future[Any]) -> None:
    key = _worker_key(run_dir, worker_id)
    with _LOCK:
        _FUTURES[key] = future


def worker_has_live_task(run_dir: Path, worker_id: str) -> bool:
    """True when a future for this worker is registered and not done."""
    key = _worker_key(run_dir, worker_id)
    with _LOCK:
        future = _FUTURES.get(key)
    return future is not None and not future.done()


def cancel_flag(run_dir: Path, worker_id: str) -> threading.Event:
    key = _worker_key(run_dir, worker_id)
    with _LOCK:
        flag = _CANCEL.get(key)
        if flag is None:
            flag = threading.Event()
            _CANCEL[key] = flag
        return flag


def cancel_worker(
    run_dir: Path,
    worker_id: str,
    *,
    kind: str = "cancelled",
    error: str = "cancelled",
) -> None:
    """Cancel a worker's future if any, set its flag, and mark it ended."""
    flag = cancel_flag(run_dir, worker_id)
    flag.set()
    key = _worker_key(run_dir, worker_id)
    with _LOCK:
        future = _FUTURES.get(key)
    if future is not None:
        future.cancel()
    mark_worker_ended(run_dir, worker_id, kind, {"error": error})


def expire_stale_workers(state: Any, config: Mapping[str, Any] | None) -> None:
    """Mark running workers past ``worker_wall_clock_timeout_s`` as ``timed_out``."""
    timeout_s = worker_wall_clock_timeout_s(config)
    if timeout_s is None:
        return
    run_dir = Path(state.run_dir)
    now = time.time()
    index = load_worker_index(run_dir)
    for row in index.get("workers") or []:
        if not isinstance(row, dict):
            continue
        if lead_state(str(row.get("state") or "")) != LEAD_STATE_RUNNING:
            continue
        worker_id = str(row.get("id") or "").strip()
        if not worker_id:
            continue
        started = _started_at_epoch(run_dir, worker_id)
        if started is None or now - started < timeout_s:
            continue
        cancel_worker(
            run_dir,
            worker_id,
            kind="timed_out",
            error=f"wall-clock timeout ({timeout_s:g}s)",
        )


def reclaim_finished_workers(state: Any, *, fanout_done: bool) -> None:
    """Mark running workers whose future is done, or that outlived the fan-out."""
    run_dir = Path(state.run_dir)
    index = load_worker_index(run_dir)
    for row in index.get("workers") or []:
        if not isinstance(row, dict):
            continue
        if lead_state(str(row.get("state") or "")) != LEAD_STATE_RUNNING:
            continue
        worker_id = str(row.get("id") or "").strip()
        if not worker_id:
            continue
        key = _worker_key(run_dir, worker_id)
        with _LOCK:
            future = _FUTURES.get(key)
        if future is not None and not future.done():
            continue
        if future is not None and future.done():
            error = "worker ended without a status"
            try:
                result = future.result()
            except BaseException as exc:
                _kind, error = end_kind_for_exc(exc)
                mark_worker_ended(run_dir, worker_id, _kind, {"error": error})
                continue
            if result is not None and hasattr(result, "status"):
                mark_worker_ended(
                    run_dir,
                    worker_id,
                    event_kind_for_status(str(result.status)),
                    {"error": str(getattr(result, "error", "") or "") or None},
                )
                continue
            mark_worker_ended(run_dir, worker_id, "error", {"error": error})
            continue
        if future is None:
            if not _has_started_event(run_dir, worker_id):
                mark_worker_ended(
                    run_dir,
                    worker_id,
                    "skipped",
                    {"error": NEVER_STARTED_REASON},
                )
                continue
            # Started via LeadWorker.start() (qualifier re-check, resume).
            # Those calls own their own status while they are in flight.
            continue
        if fanout_done:
            mark_worker_ended(
                run_dir,
                worker_id,
                "error",
                {"error": "worker ended without a status"},
            )


def forget_worker_lifecycle(run_dir: Path) -> None:
    """Drop in-memory futures and cancel flags for a discarded run."""
    prefix = _run_key(run_dir)
    with _LOCK:
        for key in [item for item in _FUTURES if item[0] == prefix]:
            _FUTURES.pop(key, None)
        for key in [item for item in _CANCEL if item[0] == prefix]:
            _CANCEL.pop(key, None)


def _index_state(run_dir: Path, worker_id: str) -> str:
    wanted = str(worker_id or "").strip()
    index = load_worker_index(run_dir)
    for row in index.get("workers") or []:
        if isinstance(row, dict) and str(row.get("id") or "") == wanted:
            return str(row.get("state") or "")
    return ""


def _has_started_event(run_dir: Path, worker_id: str) -> bool:
    for event in load_worker_events(run_dir, worker_id):
        if str(event.get("kind") or "") == "started":
            return True
    return False


def _started_at_epoch(run_dir: Path, worker_id: str) -> float | None:
    """When the worker's current run began: its newest ``started`` or ``resumed``.

    A worker that is started again (re-evaluation, re-check) or resumed after a
    question gets a fresh wall-clock limit. Reading the first ``started`` event
    instead timed such a worker out a few seconds after it began.
    """
    for event in reversed(load_worker_events(run_dir, worker_id)):
        if str(event.get("kind") or "") in RUN_START_EVENT_KINDS:
            return _parse_iso(str(event.get("at") or ""))
    return None


def _parse_iso(raw: str) -> float | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _positive_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _run_key(run_dir: Path) -> str:
    return str(Path(run_dir).resolve())


def _worker_key(run_dir: Path, worker_id: str) -> tuple[str, str]:
    return _run_key(run_dir), str(worker_id or "").strip()


__all__ = [
    "INTERESTING_LEAD_STATES",
    "LEAD_STATE_CANCELLED",
    "LEAD_STATE_DONE",
    "LEAD_STATE_ERROR",
    "LEAD_STATE_RUNNING",
    "LEAD_STATE_SKIPPED",
    "LEAD_STATE_SUSPENDED",
    "LEAD_STATE_TIMED_OUT",
    "NEVER_STARTED_REASON",
    "REPORT_NEXT_STEP",
    "SETTLED_LEAD_STATES",
    "WORKER_WALL_CLOCK_TIMEOUT_S",
    "WorkerCancelled",
    "WorkerTimedOut",
    "cancel_flag",
    "cancel_worker",
    "end_kind_for_exc",
    "event_kind_for_status",
    "expire_stale_workers",
    "forget_worker_lifecycle",
    "lead_state",
    "mark_worker_ended",
    "reclaim_finished_workers",
    "register_worker_future",
    "worker_has_live_task",
    "worker_is_terminal",
    "worker_wall_clock_timeout_s",
]
