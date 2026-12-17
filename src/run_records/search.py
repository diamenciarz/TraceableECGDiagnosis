"""Log every search: tool, method, query, section ids, and scores.

The event is appended to the episodic run log and to ``search_log.jsonl``.
Tools are ``find_exact_text``, ``find_sections_mentioning``, and
``find_sections_about``. Methods are ``exact_match``, ``closest_match``,
``meaning_match``, and ``keyword_only``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import append_text
from run_records.log import append_event, read_jsonl
from run_records.names import SEARCH_METHODS, SEARCH_TOOLS, search_log_path
from run_records.redact import redact


def _choice(value: str, allowed: frozenset[str], label: str) -> str:
    chosen = str(value or "").strip().lower()
    if chosen not in allowed:
        names = ", ".join(sorted(allowed))
        raise ValueError(f"search {label} must be one of: {names}")
    return chosen


def _scores(
    section_ids: list[str],
    scores: Sequence[float] | Mapping[str, float] | None,
) -> list[float | None]:
    if scores is None:
        return [None] * len(section_ids)
    if isinstance(scores, Mapping):
        aligned: list[float | None] = []
        for section_id in section_ids:
            raw = scores.get(section_id)
            if raw is None or isinstance(raw, bool):
                aligned.append(None)
            else:
                aligned.append(float(raw))
        return aligned
    values = list(scores)
    if len(values) != len(section_ids):
        raise ValueError("scores must have one value per section id")
    aligned = []
    for raw in values:
        if raw is None or isinstance(raw, bool):
            aligned.append(None)
        else:
            aligned.append(float(raw))
    return aligned


def log_search(
    run_dir: Path,
    *,
    query: str,
    tool: str,
    method: str,
    section_ids: Sequence[str],
    scores: Sequence[float] | Mapping[str, float] | None = None,
    agent_id: str = "",
    parent_id: str | None = None,
    role: str | None = None,
) -> dict[str, Any]:
    """Record one search in the run log and in ``search_log.jsonl``."""
    text = str(query or "").strip()
    if not text:
        raise ValueError("search requires a query")
    ids = [str(item).strip() for item in section_ids if str(item).strip()]
    event: dict[str, Any] = {
        "event": "search",
        "query": text,
        "tool": _choice(tool, SEARCH_TOOLS, "tool"),
        "method": _choice(method, SEARCH_METHODS, "method"),
        "section_ids": ids,
        "scores": _scores(ids, scores),
        "agent_id": str(agent_id or "").strip() or None,
        "parent_id": str(parent_id).strip() if parent_id else None,
        "role": str(role).strip() if role else None,
    }
    written = append_event(run_dir, event)
    line = json.dumps(redact(written), ensure_ascii=False, default=str)
    root = Path(run_dir)
    append_text(search_log_path(root), line)
    return written


def read_search_log(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl(search_log_path(run_dir))
