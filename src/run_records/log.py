"""Append-only episodic run log.

Code writes every line. One ``tool_call`` event records one tool call from any
agent. ``revisit`` records a section opened again. ``relation_decision`` records
a relation hint and the decision that kept or replaced it. Role names are
free-form strings on the event; the schema does not name agent architectures.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline.jsonl import read_jsonl_dicts as read_jsonl

from run_records.context import current_agent
from run_records.hooks import notify_log
from run_records.names import run_log_path
from run_records.redact import redact

# Cap for result summaries and inspector stop/error strings (STA-330).
SUMMARY_LIMIT = 240
_SUMMARY_LIMIT = SUMMARY_LIMIT
_ARGUMENT_LIMIT = 2000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stamp(value: str | None) -> str:
    if value is None or value == "":
        return _now()
    if not isinstance(value, str):
        raise TypeError("timestamps must be strings")
    return value


def _optional_id(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except TypeError:
        return str(value)


def summarize_result(result: Any) -> tuple[str, int]:
    """Return a short redacted summary and the full result size in bytes."""
    raw = _as_text(result)
    size = len(raw.encode("utf-8", errors="replace"))
    text = raw.strip()
    if len(text) > _SUMMARY_LIMIT:
        text = text[:_SUMMARY_LIMIT] + "…"
    summary = redact(text)
    return summary if isinstance(summary, str) else str(summary), size


def _cap(value: Any, limit: int = _ARGUMENT_LIMIT) -> Any:
    if isinstance(value, str) and len(value) > limit:
        extra = len(value) - limit
        return value[:limit] + f"…[+{extra} chars]"
    if isinstance(value, dict):
        return {str(key): _cap(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [_cap(item, limit) for item in value]
    return value


def _tokens(value: Mapping[str, Any] | None) -> dict[str, int] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("tokens must be a mapping of prompt and completion counts")
    prompt = int(value.get("prompt") or value.get("prompt_tokens") or 0)
    completion = int(value.get("completion") or value.get("completion_tokens") or 0)
    total = value.get("total")
    if total is None:
        total = prompt + completion
    return {"prompt": prompt, "completion": completion, "total": int(total)}


def _cost(value: float | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    return round(float(value), 8)


def append_event(run_dir: Path, event: dict[str, Any]) -> dict[str, Any]:
    """Append one redacted object to ``run_log.jsonl`` and return it."""
    payload = dict(event)
    payload.setdefault("event_id", uuid.uuid4().hex)
    payload.setdefault("at", _now())
    cleaned = redact(payload)
    if not isinstance(cleaned, dict):
        cleaned = {"event": "invalid", "event_id": payload["event_id"], "at": payload["at"]}
    root = Path(run_dir)
    from run_records.log_streams import LOG_STREAM_RUN, get_run_logs

    get_run_logs(root).append(LOG_STREAM_RUN, cleaned)
    notify_log(root, cleaned)
    return cleaned


def read_run_log(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl(run_log_path(run_dir))


def log_tool_call(
    run_dir: Path,
    *,
    agent_id: str,
    tool: str,
    arguments: Any = None,
    result: Any = None,
    parent_id: str | None = None,
    role: str | None = None,
    tokens: Mapping[str, Any] | None = None,
    cost_usd: float | None = None,
    started_at: str | None = None,
    ended_at: str | None = None,
    result_summary: str | None = None,
    call_id: str | None = None,
    parent_call_id: str | None = None,
    turn: int | None = None,
) -> dict[str, Any]:
    """Record one completed tool call. The result is stored as a summary and a size."""
    agent = str(agent_id or "").strip()
    name = str(tool or "").strip()
    if not agent:
        raise ValueError("tool call requires agent_id")
    if not name:
        raise ValueError("tool call requires tool")
    summary, size = summarize_result(result)
    if result_summary is not None:
        summary = redact(str(result_summary).strip())
        if not isinstance(summary, str):
            summary = str(summary)
        if len(summary) > _SUMMARY_LIMIT:
            summary = summary[:_SUMMARY_LIMIT] + "…"
    event = {
        "event": "tool_call",
        "agent_id": agent,
        "parent_id": _optional_id(parent_id),
        "role": _optional_id(role),
        "tool": name,
        "arguments": _cap(redact(arguments)),
        "result_summary": summary,
        "result_bytes": size,
        "tokens": _tokens(tokens),
        "cost_usd": _cost(cost_usd),
        "started_at": _stamp(started_at),
        "ended_at": _stamp(ended_at),
    }
    call = _optional_id(call_id)
    if call:
        event["call_id"] = call
    parent_call = _optional_id(parent_call_id)
    if parent_call:
        event["parent_call_id"] = parent_call
    if turn is not None and not isinstance(turn, bool):
        try:
            event["turn"] = int(turn)
        except (TypeError, ValueError):
            pass
    return append_event(run_dir, event)


def log_section_visit(
    run_dir: Path,
    *,
    section_id: str,
    kind: str,
    questions: Sequence[str] | None = None,
    agent_id: str | None = None,
    call_id: str | None = None,
    worker_ids: Sequence[str] | None = None,
    parent_id: str | None = None,
    role: str | None = None,
    turn: int | None = None,
) -> dict[str, Any]:
    """Record one section visit: first ask, re-ask, finish, or fail."""
    section = str(section_id or "").strip()
    visit_kind = str(kind or "").strip()
    if not section:
        raise ValueError("section visit requires section_id")
    if not visit_kind:
        raise ValueError("section visit requires kind")
    asked = [str(item).strip() for item in (questions or []) if str(item).strip()]
    workers = [str(item).strip() for item in (worker_ids or []) if str(item).strip()]
    event: dict[str, Any] = {
        "event": "section_visit",
        "section_id": section,
        "kind": visit_kind,
        "questions": asked,
        "worker_ids": workers,
        "agent_id": _optional_id(agent_id),
        "parent_id": _optional_id(parent_id),
        "role": _optional_id(role),
        "call_id": _optional_id(call_id),
    }
    if turn is not None and not isinstance(turn, bool):
        try:
            event["turn"] = int(turn)
        except (TypeError, ValueError):
            pass
    return append_event(run_dir, event)


def log_revisit(
    run_dir: Path,
    *,
    section_id: str,
    reason: str,
    questions: Sequence[str],
    agent_id: str,
    parent_id: str | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    """Record a deliberate revisit: section, reason, and the new questions."""
    section = str(section_id or "").strip()
    why = str(reason or "").strip()
    agent = str(agent_id or "").strip()
    if not section:
        raise ValueError("revisit requires section_id")
    if not why:
        raise ValueError("revisit requires reason")
    if not agent:
        raise ValueError("revisit requires agent_id")
    asked = [str(item).strip() for item in questions if str(item).strip()]
    if not asked:
        raise ValueError("revisit requires questions")
    return append_event(
        run_dir,
        {
            "event": "revisit",
            "agent_id": agent,
            "parent_id": _optional_id(parent_id),
            "role": _optional_id(role),
            "section_id": section,
            "reason": why,
            "questions": asked,
        },
    )


def log_relation_decision(
    run_dir: Path,
    *,
    hint_agent_id: str,
    decision_agent_id: str,
    hint: str,
    decision: str,
    hint_target: str | None = None,
    decision_target: str | None = None,
    section_id: str | None = None,
    finding_id: str | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    """Record a relation hint and the decision about it.

    ``hint`` is what the suggesting agent reported. ``decision`` is what the
    deciding agent kept. Both agent ids are caller-supplied strings.
    """
    hinter = str(hint_agent_id or "").strip()
    decider = str(decision_agent_id or "").strip()
    hint_text = str(hint or "").strip()
    decision_text = str(decision or "").strip()
    if not hinter or not decider:
        raise ValueError("relation decision requires hint_agent_id and decision_agent_id")
    if not hint_text or not decision_text:
        raise ValueError("relation decision requires hint and decision")
    return append_event(
        run_dir,
        {
            "event": "relation_decision",
            "hint_agent_id": hinter,
            "decision_agent_id": decider,
            "role": _optional_id(role),
            "hint": hint_text,
            "hint_target": _optional_id(hint_target),
            "decision": decision_text,
            "decision_target": _optional_id(decision_target),
            "section_id": _optional_id(section_id),
            "finding_id": _optional_id(finding_id),
        },
    )


def log_history_skipped(
    run_dir: Path,
    *,
    tool: str,
    target: str,
    reason: str,
    detail: str = "",
) -> dict[str, Any]:
    """Record a graph edit that did not change node history.

    ``reason`` is ``failed``, ``noop``, or ``rejected``. Agent and role are
    copied from the current run-log context when one is bound. They are not
    written to node history.
    """
    why = str(reason or "").strip()
    if why not in {"failed", "noop", "rejected"}:
        why = "failed"
    event: dict[str, Any] = {
        "event": "history_skipped",
        "tool": str(tool or "").strip(),
        "target": str(target or "").strip(),
        "reason": why,
        "detail": _cap(str(detail or ""), 1000),
    }
    agent = current_agent()
    if agent is not None:
        event["agent_id"] = agent.agent_id
        event["parent_id"] = agent.parent_id
        from run_records.money import write_cost_actor_fields

        write_cost_actor_fields(
            event,
            role=agent.role,
            worker_kind=agent.worker_kind,
        )
    return append_event(run_dir, event)
