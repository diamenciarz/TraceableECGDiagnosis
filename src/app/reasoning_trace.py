"""Machine-readable log of one diagnosis-reasoning run.

One JSON object per line. Evaluation copies the file to
``tests/<id>/run.jsonl``. A viewer run writes the same events beside the
reasoning-cache JSON (``<name>_reasoning.jsonl``).

Every event has ``stage``. V3 has one stage, ``review``. A later harness
passes a different stage name per phase; the line shape stays the same.

``model_call``, ``stage``, ``rejection``, and ``submission`` are context for
a reader. The judge's tool steps still come from ``tool`` / ``tool_result``
plus the report file.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from run_records.redact import redact

SCHEMA_VERSION = 1
V3_STAGE = "review"
RUN_LOG_NAME = "run.jsonl"
NON_STEP_KINDS = frozenset({"stage", "model_call", "rejection", "submission"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


class RunLog:
    """Append-only JSONL trace. The file is replaced on the first event."""

    def __init__(self, path: Path | None = None, *, stage: str = V3_STAGE) -> None:
        self.path = Path(path) if path is not None else None
        self.stage = str(stage or V3_STAGE)
        self.events: list[dict[str, Any]] = []
        self._started = False

    def append(self, kind: str, content: Any, *, stage: str | None = None) -> dict[str, Any]:
        body = content if isinstance(content, dict) else {"value": content}
        event = redact(_jsonable({
            "schema_version": SCHEMA_VERSION,
            "at": _now(),
            "kind": str(kind),
            "stage": str(stage or self.stage or V3_STAGE),
            "content": body,
        }))
        if not isinstance(event, dict):
            event = {
                "schema_version": SCHEMA_VERSION,
                "at": _now(),
                "kind": str(kind),
                "stage": self.stage,
                "content": {},
            }
        self.events.append(event)
        if self.path is not None:
            if not self._started:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text("", encoding="utf-8")
                self._started = True
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        return event


def read_run_log(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return events
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def write_run_log(path: Path, events: list[dict[str, Any]]) -> None:
    """Write a finished trace. Each line is redacted again."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        safe = redact(_jsonable(event))
        if isinstance(safe, dict):
            lines.append(json.dumps(safe, ensure_ascii=False, default=str))
    target.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def cache_run_log_path(signal_id: str, graph_relative_path: str) -> Path:
    """JSONL sibling of the reasoning-cache JSON for this recording."""
    from app.reasoning_cache import disk_path
    from symptom_detection.rule_cache import run_key_from_graph_path

    return disk_path(signal_id, run_key_from_graph_path(graph_relative_path)).with_suffix(".jsonl")


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def apply_trace_usage(log: dict[str, Any], events: list[dict[str, Any]]) -> None:
    """Fill the reasoning log's token counters from ``model_call`` events."""
    prompt = 0
    completion = 0
    calls = 0
    usd = 0.0
    known = False
    for event in events:
        if not isinstance(event, dict) or event.get("kind") != "model_call":
            continue
        content = event.get("content") if isinstance(event.get("content"), dict) else {}
        calls += 1
        prompt += _as_int(content.get("prompt_tokens"))
        completion += _as_int(content.get("completion_tokens"))
        if content.get("cost_usd") is not None:
            try:
                usd += float(content["cost_usd"])
                known = True
            except (TypeError, ValueError):
                pass
    cost = log.get("cost")
    if not isinstance(cost, dict):
        cost = {}
        log["cost"] = cost
    cost["prompt_tokens"] = prompt
    cost["completion_tokens"] = completion
    cost["total_tokens"] = prompt + completion
    cost["iterations"] = calls
    if known:
        cost["usd"] = usd
