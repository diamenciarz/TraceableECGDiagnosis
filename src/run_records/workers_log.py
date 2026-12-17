"""Pure fold of ``workers.jsonl`` rows.

The build window and the inspector both read this file. The fold lives in the
kernel so the two readers cannot drift. Writers stay in ``graph_building``.
"""

from __future__ import annotations

from typing import Any

SUBAGENT_ROLES = frozenset(
    {
        "worker",
        "audit_worker",
        "research",
        "graph",
        "audit",
        "survey",
        "subagent",
        "finding_check",
    }
)
LEAD_ROLES = frozenset({"builder", "lead"})


def is_subagent_role(role: str | None, parent_id: str | None = None) -> bool:
    """True for a child agent. Untagged rows (no role, no parent) are lead."""
    chosen = str(role or "").strip().lower()
    if chosen in LEAD_ROLES:
        return False
    if chosen in SUBAGENT_ROLES:
        return True
    return bool(str(parent_id or "").strip())


def is_subagent_row(row: dict[str, Any] | None) -> bool:
    if not isinstance(row, dict):
        return False
    from run_records.money import cost_row_role

    return is_subagent_role(cost_row_role(row), row.get("parent_id"))


def _blank_worker(worker_id: str) -> dict[str, Any]:
    return {
        "id": worker_id,
        "turn": 0,
        "checkpoint_index": 0,
        "status": "queued",
        "queue_position": None,
        "section_id": "",
        "label": "",
        "role": "worker",
        "parent_id": None,
        "parent_call_id": None,
        "tool_calls": [],
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "usd": None,
        "error": "",
    }


def _apply_identity(worker: dict[str, Any], event: dict[str, Any]) -> None:
    if event.get("parent_id"):
        worker["parent_id"] = event.get("parent_id")
    kind = str(event.get("event") or "")
    if kind in {"queued", "started", "finished", "failed", "stopped"}:
        parent_call = str(event.get("parent_call_id") or "").strip()
        if parent_call:
            worker["parent_call_id"] = parent_call
    if event.get("role"):
        worker["role"] = event.get("role")
    try:
        worker["checkpoint_index"] = int(event.get("checkpoint_index"))
    except (TypeError, ValueError):
        pass
    try:
        worker["turn"] = int(event.get("turn"))
    except (TypeError, ValueError):
        pass
    section_id = str(event.get("section_id") or "").strip()
    if section_id:
        worker["section_id"] = section_id
    label = str(event.get("label") or "").strip()
    if label:
        worker["label"] = label
    if "inputs" in event:
        worker["inputs"] = event.get("inputs")


def _append_or_finish_tool(worker: dict[str, Any], event: dict[str, Any], *, done: bool) -> None:
    tool = str(event.get("tool") or "tool")
    arguments = event.get("arguments")
    summary = str(event.get("result_summary") or "")
    call_id = str(event.get("call_id") or "").strip()
    parent_call = str(event.get("parent_call_id") or "").strip()
    tools = worker["tool_calls"]
    extra = {}
    if call_id:
        extra["call_id"] = call_id
    if parent_call:
        extra["parent_call_id"] = parent_call
    if event.get("verdict"):
        extra["verdict"] = event.get("verdict")
    if done:
        match = None
        if call_id:
            match = next(
                (
                    item
                    for item in tools
                    if str(item.get("call_id") or "") == call_id and item.get("status") == "running"
                ),
                None,
            )
        if match is not None:
            match["status"] = "done"
            if arguments is not None:
                match["arguments"] = arguments
            if summary:
                match["result_summary"] = summary
            if event.get("verdict"):
                match["verdict"] = event.get("verdict")
            if call_id:
                match["call_id"] = call_id
            return
        tools.append(
            {
                "tool": tool,
                "arguments": arguments,
                "result_summary": summary,
                "status": "done",
                **extra,
            }
        )
        return
    tools.append(
        {
            "tool": tool,
            "arguments": arguments,
            "result_summary": "",
            "status": "running",
            **extra,
        }
    )


def fold_cache_hits(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cache hits from workers.jsonl. These are not worker rows."""
    hits: list[dict[str, Any]] = []
    for event in events:
        if str(event.get("event") or "") != "cache_hit":
            continue
        question = str(event.get("question") or "").strip()
        section_id = str(event.get("section_id") or "").strip()
        try:
            checkpoint = int(event.get("checkpoint_index") or 0)
        except (TypeError, ValueError):
            checkpoint = 0
        try:
            turn = int(event.get("turn") or 0)
        except (TypeError, ValueError):
            turn = 0
        hit: dict[str, Any] = {
            "section_id": section_id,
            "question": question,
            "checkpoint_index": checkpoint,
            "turn": turn,
        }
        if event.get("inputs") is not None:
            hit["inputs"] = event.get("inputs")
        parent_call = str(event.get("parent_call_id") or "").strip()
        if parent_call:
            hit["parent_call_id"] = parent_call
        hits.append(hit)
    return hits


def fold_worker_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse lifecycle events into one row per worker."""
    workers: dict[str, dict[str, Any]] = {}
    for event in events:
        if str(event.get("event") or "") == "cache_hit":
            continue
        worker_id = str(event.get("worker_id") or "").strip()
        if not worker_id:
            continue
        worker = workers.get(worker_id)
        if worker is None:
            worker = _blank_worker(worker_id)
            workers[worker_id] = worker
        _apply_identity(worker, event)
        kind = str(event.get("event") or "")
        if kind == "queued":
            worker["status"] = "queued"
        elif kind == "started":
            worker["status"] = "running"
        elif kind == "tool_call":
            _append_or_finish_tool(worker, event, done=False)
        elif kind in {"tool", "tool_result"}:
            _append_or_finish_tool(worker, event, done=True)
        elif kind in {"finished", "failed", "stopped"}:
            worker["status"] = kind
            error = str(event.get("error") or "").strip()
            if error:
                worker["error"] = error
    rows = list(workers.values())
    queued = [
        worker
        for worker in sorted(rows, key=lambda item: (item["id"]))
        if worker["status"] == "queued"
    ]
    for index, worker in enumerate(queued, start=1):
        worker["queue_position"] = index
    rows.sort(key=lambda item: (item["checkpoint_index"], item["turn"], item["id"]))
    return rows
