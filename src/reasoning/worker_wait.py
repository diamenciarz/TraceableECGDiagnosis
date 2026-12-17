"""V7 lead wait: block until every started worker is terminal, return what changed.

V5/V6 keep the synchronous full ``worker_status`` dump. This module is the
V7 replacement for busy polling: one background fan-out, then a server-side
wait that yields a compact delta.

The wait blocks inside one tool call until every worker the lead started is
settled (result, question, error, cancel, or the configured wall-clock
timeout), then returns them all in one delta, so a whole fan-out costs one
lead turn. The wait has no timer and no silence check: a worker writes its
``turn`` events after its agent loop returns, and a model call that overruns
is ended by its own per-call deadline (``WORKER_CALL_DEADLINE_S``).
"""

from __future__ import annotations

import contextvars
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from ecgpipeline.llm_settings import WORKER_CALL_DEADLINE_S
from reasoning.lead_corrections import list_conflicts
from reasoning.worker_log import (
    START_ERROR_WORKER_ID,
    record_start_error,
    load_worker_events,
    load_worker_index,
    start_error_message,
)
from reasoning.worker_spec import (
    is_context_tabs_worker_id,
    is_qualifier_worker_id,
    is_signal_check_worker_id,
)
from reasoning.worker_lifecycle import (
    INTERESTING_LEAD_STATES,
    LEAD_STATE_CANCELLED,
    LEAD_STATE_DONE,
    LEAD_STATE_ERROR,
    LEAD_STATE_RUNNING,
    LEAD_STATE_SKIPPED,
    LEAD_STATE_TIMED_OUT,
    expire_stale_workers,
    forget_worker_lifecycle,
    lead_state as _lead_state,
    reclaim_finished_workers,
    worker_has_live_task,
)

WAIT_POLL_S = 0.05
_TERMINAL = INTERESTING_LEAD_STATES
_INTERESTING = INTERESTING_LEAD_STATES

_LOCK = threading.Lock()


@dataclass
class _FanoutSlot:
    thread: threading.Thread
    finished: threading.Event
    # The wait stopped counting this fan-out. Its thread may still be running,
    # so it must not be replaced until it ends (``start_open_workers_background``).
    abandoned: bool = False

    def in_flight(self) -> bool:
        """Still worth waiting for: running and not given up on."""
        return not self.finished.is_set() and not self.abandoned


_FANOUT: dict[str, _FanoutSlot] = {}
_SEEN: dict[str, dict[str, tuple[str, ...]]] = {}

StartWorkers = Callable[[Any], None]


_FAILED_STATES = frozenset({LEAD_STATE_ERROR, LEAD_STATE_TIMED_OUT, LEAD_STATE_CANCELLED})
_TERMINAL_STATES = _FAILED_STATES | {LEAD_STATE_DONE, LEAD_STATE_SKIPPED}


def _attach_start_error(state: Any, payload: dict[str, Any]) -> dict[str, Any]:
    err = start_error_message(state.run_dir)
    if err:
        payload["start_error"] = err
    return payload


def _counts(rows: list[dict[str, Any]], still_running: int) -> dict[str, int]:
    """``finished`` (terminal workers), ``failed`` (of those) and ``still_running``."""
    states = [str(row.get("state") or "") for row in rows]
    return {
        "finished": sum(1 for item in states if item in _TERMINAL_STATES),
        "failed": sum(1 for item in states if item in _FAILED_STATES),
        "still_running": still_running,
    }


def _finished_message(finished: int) -> str:
    noun = "worker is" if finished == 1 else "workers are"
    return f"All {finished} {noun} finished. Nothing is running. Continue with your decisions."


def _final_payload(state: Any, rows: list[dict[str, Any]], delta: Mapping[str, Any]) -> dict[str, Any] | None:
    """The fixed "all done" JSON, or None while anything is running or undelivered."""
    if delta.get("workers") or delta.get("start_error") or not rows:
        return None
    if int(delta.get("still_running") or 0) != 0:
        return None
    if any(str(row.get("state") or "") not in _TERMINAL_STATES for row in rows):
        return None
    counts = _counts(rows, 0)
    return {
        "all_workers_finished": True,
        "finished": counts["finished"],
        "failed": counts["failed"],
        "undelivered": 0,
        "message": (
            f"All {counts['finished']} workers are finished and every result was "
            "already delivered. Nothing is running. Continue with your decisions."
        ),
    }


def wait_for_workers(
    ctx: Any,
    *,
    start_workers: StartWorkers | None = None,
) -> str:
    """Block until every started worker is settled and return one delta.

    Like the KB builder's wait, this does not return on the first worker that
    finishes. A worker is settled when it has a result, an error, was cancelled,
    hit the worker wall-clock limit, or paused with a question for the lead
    (``TERMINAL_EVENT_KINDS``). The wait returns when nothing is in flight, or
    on a ``start_error``, with every settled worker in one delta: one wait is
    one lead turn for the whole fan-out. A resumed worker is running again and
    joins the next wait. The wait has no timer of its own and no silence check.
    """
    _settle(ctx, start_workers)
    graph = _graph_of(ctx)
    payload = _attach_start_error(ctx.state, compact_worker_delta(ctx.state, graph=graph))
    final = _final_payload(ctx.state, _current_rows(ctx.state), payload)
    return json.dumps(final if final is not None else payload, ensure_ascii=False)


def _settle(ctx: Any, start_workers: StartWorkers | None) -> None:
    """Start open-row workers, then block until nothing is in flight (or a start error)."""
    run_key = _run_key(ctx.state.run_dir)
    config = getattr(ctx, "config", None)
    if start_workers is not None:
        start_workers(ctx)
    while True:
        _reconcile_workers(ctx.state, config, run_key)
        _abandon_fanout_behind_timed_out(ctx.state, run_key)
        if start_error_message(ctx.state.run_dir) or not _anything_in_flight(ctx.state, run_key):
            return
        time.sleep(WAIT_POLL_S)


def worker_status_table(ctx: Any, *, start_workers: StartWorkers | None = None) -> str:
    """Every worker with its state and last event time (a table, not a delta).

    Starts open-row workers and waits like ``wait_for_workers``. Each row also
    carries the verdict, question or error of a settled worker, so nothing the
    delta would have delivered is lost, and those results count as delivered.
    When every worker is terminal and each result was delivered earlier, the
    result is the same final JSON ``wait_for_workers`` returns.
    """
    state = ctx.state
    _settle(ctx, start_workers)
    delta = _attach_start_error(state, compact_worker_delta(state, graph=_graph_of(ctx)))
    rows = _current_rows(state)
    final = _final_payload(state, rows, delta)
    if final is not None:
        return json.dumps(final, ensure_ascii=False)
    table = []
    for row in rows:
        events = load_worker_events(state.run_dir, str(row.get("id") or ""))
        table.append({**row, "last_event_at": str(events[-1].get("at") or "") if events else ""})
    payload: dict[str, Any] = {
        "workers": table,
        **_counts(rows, int(delta.get("still_running") or 0)),
        "done": bool(delta.get("done")),
    }
    if delta.get("start_error"):
        payload["start_error"] = delta["start_error"]
    if delta.get("conflicts"):
        payload["conflicts"] = delta["conflicts"]
    return json.dumps(payload, ensure_ascii=False)


def compact_worker_delta(
    state: Any,
    graph: Any = None,
    *,
    commit: bool = True,
) -> dict[str, Any]:
    """Workers whose interesting state changed since the last wait, plus counts."""
    current = _current_rows(state, graph=graph)
    run_key = _run_key(state.run_dir)
    with _LOCK:
        seen = dict(_SEEN.get(run_key) or {})
    changed: list[dict[str, Any]] = []
    fingerprints: dict[str, tuple[str, ...]] = {}
    for row in current:
        worker_id = str(row.get("id") or "")
        mark = _fingerprint(row)
        fingerprints[worker_id] = mark
        previous = seen.get(worker_id)
        if previous == mark:
            continue
        if str(row.get("state") or "") not in _INTERESTING and previous is not None:
            continue
        if str(row.get("state") or "") not in _INTERESTING and previous is None:
            continue
        changed.append(row)
    if commit:
        with _LOCK:
            _SEEN[run_key] = fingerprints
    running = _running_count(state)
    counts = _counts(current, running)
    payload: dict[str, Any] = {
        "workers": changed,
        **counts,
        "done": bool(running == 0 and not _fanout_alive(run_key)),
    }
    if running == 0 and counts["finished"] and counts["finished"] == len(current):
        payload["message"] = _finished_message(counts["finished"])
    start_error = start_error_message(state.run_dir)
    if start_error:
        payload["start_error"] = start_error
    changed_ids = {
        str(row.get("diagnosis") or row.get("id") or "")
        for row in changed
    }
    conflicts = [
        item
        for item in list_conflicts(state, graph=graph)
        if _conflict_mentions(item, changed_ids)
    ]
    if conflicts:
        payload["conflicts"] = conflicts
    return payload


def start_open_workers_background(ctx: Any, run: StartWorkers) -> None:
    """Start ``run(ctx)`` on a daemon thread. Restart for pending re-eval work."""
    key = _run_key(ctx.state.run_dir)
    with _LOCK:
        existing = _FANOUT.get(key)
        if existing is not None and existing.thread.is_alive():
            if not existing.finished.is_set():
                # Running, or abandoned by the wait but still working on the
                # same trees: never start a second thread beside it.
                return
            # Finished and exiting: let it end rather than lose this start.
            existing.thread.join(timeout=1.0)
            if existing.thread.is_alive():
                return
        if existing is not None and not _needs_another_fanout(ctx):
            return
        finished = threading.Event()
        # Run under the submitter's context so a paid call here sees the job
        # budget, cost sink and cost hook (it writes its ledger row).
        thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(_run_fanout, key, run, ctx, finished),
            name=f"v7-worker-fanout-{key[-12:]}",
            daemon=True,
        )
        _FANOUT[key] = _FanoutSlot(thread=thread, finished=finished)
        thread.start()


def join_open_workers(run_dir: Path) -> None:
    """Wait for the V7 fan-out thread, if this run started one."""
    key = _run_key(run_dir)
    with _LOCK:
        slot = _FANOUT.get(key)
    if slot is None or slot.abandoned:
        return
    slot.finished.wait(WORKER_CALL_DEADLINE_S)


def _abandon_fanout(run_key: str) -> None:
    """Stop waiting for the fan-out thread. The daemon thread is left to end.

    Only ``in_flight`` reads this. The thread keeps running its workers, so no
    new fan-out may start until it is gone.
    """
    with _LOCK:
        slot = _FANOUT.get(run_key)
    if slot is not None:
        slot.abandoned = True


def _abandon_fanout_behind_timed_out(state: Any, run_key: str) -> None:
    """A fan-out blocked on a timed-out worker's thread can start nothing more.

    Without this the lead would count the dead fan-out as running and wait
    again for work that will never come.
    """
    if not _fanout_alive(run_key) or _running_rows(state):
        return
    run_dir = state.run_dir
    for row in load_worker_index(run_dir).get("workers") or []:
        if not isinstance(row, dict) or not _is_tree_row(row):
            continue
        worker_id = str(row.get("id") or "").strip()
        if (
            _lead_state(str(row.get("state") or "")) == LEAD_STATE_TIMED_OUT
            and worker_has_live_task(run_dir, worker_id)
        ):
            _abandon_fanout(run_key)
            return


def _fanout_in_flight(run_key: str) -> bool:
    with _LOCK:
        slot = _FANOUT.get(run_key)
    if slot is None:
        return False
    return slot.in_flight()


def forget_worker_wait(run_dir: Path) -> None:
    """Drop in-memory wait state for a discarded run."""
    key = _run_key(run_dir)
    with _LOCK:
        _FANOUT.pop(key, None)
        _SEEN.pop(key, None)
    forget_worker_lifecycle(run_dir)


def _reconcile_workers(state: Any, config: Any, run_key: str) -> None:
    expire_stale_workers(state, config)
    reclaim_finished_workers(state, fanout_done=_fanout_finished(run_key))


def _run_fanout(key: str, run: StartWorkers, ctx: Any, finished: threading.Event) -> None:
    try:
        run(ctx)
    except Exception as exc:
        # The wait loop surfaces the start error as the result.
        record_start_error(ctx.state.run_dir, f"{type(exc).__name__}: {exc}")
        return
    finally:
        finished.set()


def _run_key(run_dir: Path) -> str:
    return str(Path(run_dir).resolve())


def _graph_of(ctx: Any) -> Any:
    graph = getattr(ctx, "graph", None)
    if graph is not None:
        return graph
    from reasoning.seed import load_graph_from_case
    from reasoning.run_state import CASE_STORE

    loaded, _err = load_graph_from_case(ctx.state.read().payload(CASE_STORE))
    return loaded


def _fanout_finished(run_key: str) -> bool:
    return not _fanout_in_flight(run_key)


def _fanout_alive(run_key: str) -> bool:
    return _fanout_in_flight(run_key)


def _needs_another_fanout(ctx: Any) -> bool:
    from reasoning.freeze import reeval_pending

    pending = [
        item
        for item in reeval_pending(ctx.state)
        if item.get("kind") in {"tree", "signal_check"}
    ]
    return bool(pending)


def _anything_in_flight(state: Any, run_key: str) -> bool:
    if _fanout_alive(run_key):
        return True
    return _live_task_count(state) > 0


def _is_tree_row(row: Mapping[str, Any]) -> bool:
    worker_id = str(row.get("id") or "").strip()
    if (
        not worker_id
        or worker_id == START_ERROR_WORKER_ID
        or is_signal_check_worker_id(worker_id)
        or is_qualifier_worker_id(worker_id)
        or is_context_tabs_worker_id(worker_id)
    ):
        return False
    return True


def _tree_workers_settled(state: Any) -> bool:
    index = load_worker_index(state.run_dir)
    rows = [
        row
        for row in (index.get("workers") or [])
        if isinstance(row, dict) and _is_tree_row(row)
    ]
    if not rows:
        return False
    return all(_lead_state(str(row.get("state") or "")) != LEAD_STATE_RUNNING for row in rows)


def _running_rows(state: Any) -> bool:
    """True when the worker index lists a tree worker as running."""
    return any(
        isinstance(row, dict)
        and _is_tree_row(row)
        and _lead_state(str(row.get("state") or "")) == LEAD_STATE_RUNNING
        for row in load_worker_index(state.run_dir).get("workers") or []
    )


def _live_task_count(state: Any) -> int:
    index = load_worker_index(state.run_dir)
    count = 0
    run_dir = state.run_dir
    for row in index.get("workers") or []:
        if not isinstance(row, dict) or not _is_tree_row(row):
            continue
        worker_id = str(row.get("id") or "").strip()
        if (
            worker_id
            and _lead_state(str(row.get("state") or "")) == LEAD_STATE_RUNNING
            and worker_has_live_task(run_dir, worker_id)
        ):
            count += 1
    return count


def _running_count(state: Any) -> int:
    """Workers that are really in flight: a live future, or a live fan-out."""
    live = _live_task_count(state)
    if live:
        return live
    if _fanout_alive(_run_key(state.run_dir)):
        return 1
    return 0


def _current_rows(state: Any, graph: Any = None) -> list[dict[str, Any]]:
    del graph
    index = load_worker_index(state.run_dir)
    rows: list[dict[str, Any]] = []
    for row in index.get("workers") or []:
        if not isinstance(row, dict) or not _is_tree_row(row):
            continue
        rows.append(_delta_row(state, row))
    return rows


def _delta_row(state: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    worker_id = str(row.get("id") or "").strip()
    diagnosis = str(row.get("diagnosis") or worker_id).strip() or worker_id
    lead_state = _lead_state(str(row.get("state") or ""))
    payload: dict[str, Any] = {
        "id": worker_id,
        "diagnosis": diagnosis,
        "state": lead_state,
    }
    if row.get("wave") is not None:
        payload["wave"] = row.get("wave")
    if lead_state not in _INTERESTING:
        return payload
    verdict = ""
    reasoning = ""
    question = ""
    error = ""
    refs: list[str] = []
    for event in load_worker_events(state.run_dir, worker_id):
        kind = str(event.get("kind") or "")
        if kind == "result":
            verdict = str(event.get("verdict") or "").strip()
            reasoning = str(event.get("reasoning") or event.get("argument") or "").strip()
            refs = [str(item) for item in (event.get("refs") or []) if str(item).strip()]
        elif kind == "question":
            question = str(event.get("question") or "").strip()
        elif kind in {"error", "timed_out", "cancelled"}:
            error = str(event.get("error") or event.get("reason") or "").strip()
    if verdict:
        payload["verdict"] = verdict
    if reasoning:
        payload["reasoning"] = reasoning
    if refs:
        payload["refs"] = refs
    if question:
        payload["question"] = question
    if error:
        payload["error"] = error
    return payload


def _fingerprint(row: Mapping[str, Any]) -> tuple[str, ...]:
    return (
        str(row.get("state") or ""),
        str(row.get("verdict") or ""),
        str(row.get("question") or ""),
        str(row.get("error") or ""),
        str(row.get("reasoning") or ""),
    )


def _conflict_mentions(item: Any, diagnoses: set[str]) -> bool:
    if not diagnoses:
        return False
    if isinstance(item, dict):
        text = json.dumps(item, ensure_ascii=False)
    else:
        text = str(item)
    return any(name and name in text for name in diagnoses)


__all__ = [
    "WAIT_POLL_S",
    "compact_worker_delta",
    "forget_worker_wait",
    "join_open_workers",
    "start_open_workers_background",
    "wait_for_workers",
    "worker_status_table",
]
