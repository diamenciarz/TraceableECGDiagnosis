"""Fixtures that write a case B run the way the pipeline does: into ``work/steps``.

A standalone graph-builder run writes its own ``<run_dir>/work/steps`` (the ``builder_*`` helpers).
There is no ``events.jsonl``, ``execution_log.jsonl`` or per-run ``cost.jsonl``;
a test that needs a worker's events, the lead's turn rows or a money row writes them here.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ecgpipeline import step_records


def write_worker_events(run_dir: Path, worker_id: str, events: Iterable[Mapping[str, Any]]) -> None:
    """Each event is ``{"kind": ..., **payload}`` (``at`` becomes the row's ``ts``)."""
    step_id = step_records.step_id_for(worker_id)
    for event in events:
        body = {key: value for key, value in dict(event).items() if key not in {"kind", "at"}}
        step_records.write_worker_event(
            run_dir, step_id, worker_id, str(event["kind"]), body, ts=event.get("at")
        )


def write_lead_rows(run_dir: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """The lead's turn rows (``system``, ``task``, ``tool_call``, ...) go to the lead's step record."""
    for row in rows:
        payload = {"checkpoint_index": 0, **dict(row)}
        step_records.append_record_row(run_dir, step_records.EXECUTION_STEP_ID, payload)


def write_cost_rows(run_dir: Path, rows: Iterable[Mapping[str, Any]], *, step_id: str | None = None) -> None:
    """Money rows of a run folder: one ``model_call`` per row, with its ``call_id``."""
    for row in rows:
        row = dict(row)
        row.setdefault("call_id", f"fixture-{uuid.uuid4().hex}")
        chosen = step_id or step_records.step_id_for(
            row.get("agent_id"), role=row.get("role"), worker_kind=row.get("worker_kind"), run_dir=run_dir
        )
        step_records.mark_started(run_dir, chosen)
        step_records.record_model_call(run_dir, chosen, row)


# --- a standalone graph-builder run: its steps are ``<run_dir>/work/steps`` -------------------------


def builder_work(run_dir: Path) -> Path:
    return step_records.standalone_work_dir(run_dir)


def write_builder_lead_rows(run_dir: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """The builder lead's turn rows, as the builder's progress logger writes them."""
    write_lead_rows(builder_work(run_dir), rows)


def write_builder_cost_rows(run_dir: Path, rows: Iterable[Mapping[str, Any]], *, step_id: str | None = None) -> None:
    """Money rows of a standalone builder run: one ``model_call`` per row (no ``cost.jsonl``)."""
    write_cost_rows(builder_work(run_dir), rows, step_id=step_id)


def builder_cost_rows(run_dir: Path) -> list[dict[str, Any]]:
    """The ledger-shaped rows of every ``model_call`` of a standalone builder run."""
    return step_records.cost_rows(builder_work(run_dir))


def builder_lead_rows(run_dir: Path) -> list[dict[str, Any]]:
    """The builder lead's turn rows."""
    return step_records.execution_rows(builder_work(run_dir))
