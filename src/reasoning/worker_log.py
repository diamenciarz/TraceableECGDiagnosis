"""Per-diagnosis worker activity under ``<run_dir>/workers/`` (STA-144 / W3)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from ecgpipeline.atomic_io import cache_write, read_text_locked, replace_text
from ecgpipeline.file_queue import file_access
from ecgpipeline.llm_cost import as_float, provider_usd, with_provider_usd
from ecgpipeline.worker_threads import worker_path

WORKERS_DIRNAME = "workers"
INDEX_FILENAME = "index.json"
START_ERROR_WORKER_ID = "_start"

EVENT_KINDS = frozenset(
    {
        "started",
        "turn",
        "question",
        "answer",
        "wait_edge",
        "resumed",
        "result",
        "error",
        "timed_out",
        "cancelled",
        "start_error",
        "qualifier_changed",
        "skipped",
    }
)

_STATE_FROM_KIND = {
    "started": "running",
    "question": "suspended",
    "resumed": "running",
    "result": "finished",
    "error": "error",
    "timed_out": "timed_out",
    "cancelled": "cancelled",
    "skipped": "skipped",
}


def record_start_error(run_dir: Path, message: str) -> None:
    """Record a one-shot worker start failure on the run (ids/status only)."""
    text = str(message or "").strip()
    if not text:
        return
    record_worker_event(run_dir, START_ERROR_WORKER_ID, "start_error", {"message": text})


def start_error_message(run_dir: Path) -> str:
    index = load_worker_index(run_dir)
    return str(index.get("start_error") or "").strip()


def workers_root(run_dir: Path) -> Path:
    return Path(run_dir) / WORKERS_DIRNAME


def worker_dir(run_dir: Path, worker_id: str) -> Path:
    return worker_path(run_dir, worker_id)


def worker_index_path(run_dir: Path) -> Path:
    return workers_root(run_dir) / INDEX_FILENAME


def worker_step_id(run_dir: Path, worker_id: str) -> str:
    from ecgpipeline.step_records import step_id_for

    return step_id_for(worker_id, run_dir=None)


def worker_messages_path(run_dir: Path, worker_id: str) -> Path:
    """Transcript of a worker. Lives only under ``work/steps/<step_id>/`` (item 8)."""
    from ecgpipeline.step_records import messages_path

    return messages_path(run_dir, worker_step_id(run_dir, worker_id))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _blank_index() -> dict[str, Any]:
    return {
        "workers": [],
        "wait_edges": [],
        "totals": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "usd": None,
            "cost_known": False,
        },
    }


def _worker_entry(index: dict[str, Any], worker_id: str) -> dict[str, Any]:
    workers = index.setdefault("workers", [])
    if not isinstance(workers, list):
        workers = []
        index["workers"] = workers
    for item in workers:
        if isinstance(item, dict) and str(item.get("id") or "") == worker_id:
            return item
    row: dict[str, Any] = {
        "id": worker_id,
        "diagnosis": "",
        "wave": None,
        "state": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "usd": None,
        "cost_known": False,
        "context_length": None,
        "last_context_tokens": None,
    }
    workers.append(row)
    return row


def _recompute_totals(index: dict[str, Any]) -> None:
    workers = index.get("workers") if isinstance(index.get("workers"), list) else []
    prompt = 0
    completion = 0
    cached = 0
    usd = 0.0
    cost_known = False
    for worker in workers:
        if not isinstance(worker, dict):
            continue
        prompt += max(0, int(worker.get("prompt_tokens") or 0))
        completion += max(0, int(worker.get("completion_tokens") or 0))
        cached += max(0, int(worker.get("cached_tokens") or 0))
        if worker.get("cost_known"):
            charge = provider_usd(worker) if worker.get("usd_source") == "provider" else as_float(worker.get("usd"))
            if charge is not None:
                usd += float(charge)
                cost_known = True
            elif worker.get("usd") is not None:
                usd += float(worker["usd"])
                cost_known = True
    totals: dict[str, Any] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "usd": round(usd, 8) if cost_known else None,
        "cost_known": cost_known,
    }
    index["totals"] = totals


def _save_index(run_dir: Path, index: dict[str, Any]) -> None:
    _recompute_totals(index)
    path = worker_index_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(index, indent=2, ensure_ascii=False) + "\n"
    # The index is a summary rebuilt from the step records; never fail a worker over it.
    cache_write("workers/index.json", lambda: replace_text(path, text))


def _load_index_file(run_dir: Path) -> dict[str, Any] | None:
    path = worker_index_path(run_dir)
    if not path.is_file():
        return None
    try:
        payload = json.loads(read_text_locked(path))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _append_wait_edge(index: dict[str, Any], payload: dict[str, Any]) -> None:
    edge_from = str(payload.get("from") or payload.get("worker_id") or "").strip()
    edge_on = str(payload.get("on") or payload.get("depends_on") or "").strip()
    if not edge_from or not edge_on:
        return
    edges = index.setdefault("wait_edges", [])
    if not isinstance(edges, list):
        edges = []
        index["wait_edges"] = edges
    candidate = {"from": edge_from, "on": edge_on}
    if candidate not in edges:
        edges.append(candidate)


def _apply_event_to_index(index: dict[str, Any], worker_id: str, kind: str, payload: dict[str, Any]) -> None:
    if kind == "start_error":
        message = str(payload.get("message") or payload.get("error") or "").strip()
        if message:
            index["start_error"] = message
        return
    if kind == "wait_edge":
        _append_wait_edge(index, payload)
        return
    if kind == "qualifier_changed":
        # Event is on disk; do not create an index row. An empty-state row
        # is treated as running and then has no task behind it.
        return
    worker = _worker_entry(index, worker_id)
    if kind == "started":
        diagnosis = str(payload.get("diagnosis") or payload.get("dx") or "").strip()
        if diagnosis:
            worker["diagnosis"] = diagnosis
        if "wave" in payload:
            worker["wave"] = payload.get("wave")
    if kind in _STATE_FROM_KIND:
        worker["state"] = _STATE_FROM_KIND[kind]
    if kind in {"error", "timed_out", "cancelled", "skipped"}:
        text = str(payload.get("error") or payload.get("reason") or "").strip()
        if text:
            worker["error"] = text
    if kind == "turn":
        if "context_length" in payload:
            worker["context_length"] = payload.get("context_length")
        if "context_tokens" in payload:
            worker["last_context_tokens"] = payload.get("context_tokens")


def _money(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 8)


def _apply_usage_to_worker(worker: dict[str, Any], usage: dict[str, Any], charge: float | None) -> None:
    prompt = max(0, int(usage.get("prompt_tokens") or 0))
    completion = max(0, int(usage.get("completion_tokens") or 0))
    cached = max(0, int(usage.get("cached_tokens") or 0))
    worker["prompt_tokens"] = int(worker.get("prompt_tokens") or 0) + prompt
    worker["completion_tokens"] = int(worker.get("completion_tokens") or 0) + completion
    worker["cached_tokens"] = int(worker.get("cached_tokens") or 0) + cached
    if usage.get("context_length") is not None:
        worker["context_length"] = usage.get("context_length")
    if usage.get("context_tokens") is not None:
        worker["last_context_tokens"] = usage.get("context_tokens")
    if charge is not None:
        prior = as_float(worker.get("usd")) or 0.0
        worker["usd"] = _money(prior + float(charge))
        worker["cost_known"] = True
        worker["usd_source"] = "provider"


def _cost_row_from_usage(worker_id: str, usage: dict[str, Any]) -> dict[str, Any]:
    from run_records.money import write_cost_actor_fields

    row: dict[str, Any] = {}
    for key in (
        "model",
        "category",
        "prompt_tokens",
        "completion_tokens",
        "reasoning_tokens",
        "cached_tokens",
        "cache_write_tokens",
        "tool_names",
        "file_name",
        "checkpoint_index",
        "turn",
        "parent_id",
        "context_length",
    ):
        if key in usage and usage[key] is not None:
            row[key] = usage[key]
    row["agent_id"] = str(worker_id)
    role = usage.get("role")
    worker_kind = usage.get("worker_kind")
    if worker_kind is None and role is None:
        role = "worker"
    write_cost_actor_fields(row, role=role, worker_kind=worker_kind)
    charge = as_float(usage.get("usd"))
    if charge is None:
        charge = as_float(usage.get("cost"))
    with_provider_usd(row, charge)
    return row


def append_worker_messages(run_dir: Path, worker_id: str, messages: Any) -> None:
    if messages is None:
        return
    from ecgpipeline.step_records import append_messages

    append_messages(run_dir, worker_step_id(run_dir, worker_id), messages)


_STEP_END_KINDS = frozenset({"error", "timed_out", "cancelled", "skipped"})
_STEP_ROW_KINDS = frozenset({"started", "question", "answer", "result"}) | _STEP_END_KINDS


def _record_step_event(run_dir: Path, worker_id: str, kind: str, body: dict[str, Any]) -> None:
    """Write a worker lifecycle event into ``work/steps/<step_id>/record.jsonl``.

    Events that are step rows (started, question, answer, result, the end kinds) are
    the step row itself, tagged with ``event`` and ``payload``; the rest (turn,
    wait_edge, resumed, ...) are ``worker_event`` rows. ``load_worker_events`` reads both.
    """
    if not worker_id:
        return
    from ecgpipeline import step_records as steps

    step_id = worker_step_id(run_dir, worker_id)
    stamp = _now_iso()
    if worker_id == START_ERROR_WORKER_ID:
        # The run-level start failure is a ``worker_event`` row of the ``_start`` step, not a worker.
        steps.write_worker_event(run_dir, step_id, worker_id, kind, body, ts=stamp)
        return
    tag = {"worker_id": worker_id, "event": kind, "payload": dict(body), "ts": stamp}
    if kind not in _STEP_ROW_KINDS:
        steps.write_worker_event(run_dir, step_id, worker_id, kind, body, ts=stamp)
    elif kind == "started":
        fields = {key: value for key, value in body.items() if key in {"diagnosis", "dx", "wave", "qualifier"}}
        if not steps.mark_started(run_dir, step_id, **fields, **tag):
            # The step was opened by its first model call; the event still belongs in the record.
            steps.write_worker_event(run_dir, step_id, worker_id, kind, body, ts=stamp)
    elif kind == "question":
        steps.write_record(run_dir, step_id, "tool_call", tool="ask_worker", **tag)
    elif kind == "answer":
        steps.write_record(run_dir, step_id, "tool_result", tool="ask_worker", **tag)
    elif kind == "result":
        steps.mark_started(run_dir, step_id, worker_id=worker_id)
        steps.mark_finished(run_dir, step_id, status="ok", **tag)
    else:
        text = str(body.get("error") or body.get("reason") or kind)
        steps.mark_started(run_dir, step_id, worker_id=worker_id)
        steps.write_record(run_dir, step_id, "error", error=text, end=kind, **tag)
        steps.mark_finished(run_dir, step_id, status=kind, error=text, worker_id=worker_id)


def record_worker_event(
    run_dir: Path,
    worker_id: str,
    kind: str,
    payload: dict[str, Any],
) -> None:
    """Append one worker lifecycle event and refresh ``workers/index.json``."""
    run_dir = Path(run_dir)
    worker_id = str(worker_id or "").strip()
    kind = str(kind or "").strip()
    body = dict(payload or {})
    _record_step_event(run_dir, worker_id, kind, body)
    with file_access(worker_index_path(run_dir)):
        index = _load_index_file(run_dir) or _blank_index()
        _apply_event_to_index(index, worker_id, kind, body)
        _save_index(run_dir, index)


def accumulate_worker_usage_index(
    run_dir: Path,
    worker_id: str,
    usage: dict[str, Any],
) -> None:
    """Update ``workers/index.json`` for one worker LLM call (no ``cost.jsonl`` row)."""
    run_dir = Path(run_dir)
    worker_id = str(worker_id or "").strip()
    payload = dict(usage or {})
    row = _cost_row_from_usage(worker_id, payload)
    charge = provider_usd(row)
    with file_access(worker_index_path(run_dir)):
        index = _load_index_file(run_dir) or _blank_index()
        worker = _worker_entry(index, worker_id)
        _apply_usage_to_worker(worker, payload, charge)
        _save_index(run_dir, index)


def load_worker_events(run_dir: Path, worker_id: str) -> list[dict[str, Any]]:
    """A worker's lifecycle events, projected from its ``work/steps/<step_id>/record.jsonl``."""
    from ecgpipeline.step_records import worker_events

    return worker_events(run_dir, worker_step_id(run_dir, worker_id))


def load_worker_messages(run_dir: Path, worker_id: str) -> list[dict[str, Any]]:
    from ecgpipeline.step_records import load_messages

    return load_messages(run_dir, worker_step_id(run_dir, worker_id))


def rebuild_worker_index(run_dir: Path) -> dict[str, Any]:
    """Rebuild the run index from the step records (lifecycle events and ``model_call`` rows)."""
    from ecgpipeline import step_records as steps

    run_dir = Path(run_dir)
    index = _blank_index()
    known = set()
    for worker_id, events in sorted(steps.worker_events_by_worker(run_dir).items()):
        known.add(worker_id)
        for event in events:
            kind = str(event.get("kind") or "")
            payload = {key: value for key, value in event.items() if key not in {"at", "kind"}}
            _apply_event_to_index(index, worker_id, kind, payload)
    for row in steps.cost_rows(run_dir):
        agent_id = str(row.get("agent_id") or "").strip()
        if agent_id not in known:
            continue
        worker = _worker_entry(index, agent_id)
        _apply_usage_to_worker(worker, row, provider_usd(row))
    _recompute_totals(index)
    return index


def load_worker_index(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    if not workers_root(run_dir).is_dir():
        return _blank_index()
    existing = _load_index_file(run_dir)
    if existing is not None:
        return existing
    rebuilt = rebuild_worker_index(run_dir)
    if rebuilt.get("workers") or rebuilt.get("wait_edges"):
        _save_index(run_dir, rebuilt)
    return rebuilt


def format_worker_cost_report(index: Mapping[str, Any] | None) -> str:
    """Plain-text per-worker token/cost lines for compare scripts."""
    payload = index if isinstance(index, Mapping) else {}
    workers = payload.get("workers") if isinstance(payload.get("workers"), list) else []
    if not workers:
        return ""
    totals = payload.get("totals") if isinstance(payload.get("totals"), dict) else {}
    lines = ["", "worker costs:"]
    for worker in workers:
        if not isinstance(worker, dict):
            continue
        label = str(worker.get("id") or "")
        diagnosis = str(worker.get("diagnosis") or "").strip()
        if diagnosis:
            label = f"{label} ({diagnosis})"
        usd = worker.get("usd")
        usd_text = "n/a" if usd is None else str(usd)
        lines.append(
            "  "
            f"{label}: prompt={worker.get('prompt_tokens', 0)} "
            f"completion={worker.get('completion_tokens', 0)} "
            f"cached={worker.get('cached_tokens', 0)} usd={usd_text}"
        )
    total_usd = totals.get("usd")
    total_usd_text = "n/a" if total_usd is None else str(total_usd)
    lines.append(
        "  total: "
        f"prompt={totals.get('prompt_tokens', 0)} "
        f"completion={totals.get('completion_tokens', 0)} "
        f"cached={totals.get('cached_tokens', 0)} usd={total_usd_text}"
    )
    return "\n".join(lines)


def workers_present(run_dir: Path) -> bool:
    root = workers_root(run_dir)
    return root.is_dir() and any(root.iterdir())


def worker_item_id(worker_id: str) -> str:
    """Bare item from a V7 ``{kind}:{item}`` id; V6 ids pass through."""
    from reasoning.worker_spec import parse_derived_worker_id

    parsed = parse_derived_worker_id(worker_id)
    if parsed is None:
        return str(worker_id or "").strip()
    return parsed[1]
