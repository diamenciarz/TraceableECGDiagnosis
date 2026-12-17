"""Per-source provenance, aggregated by code.

``provenance.json`` holds the counters and the per-page token and cost rates.
Each increment is also appended to the episodic run log.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import append_text, replace_text
from run_records.hooks import notify_log
from run_records.names import RECORDS_SCHEMA_VERSION, provenance_path, run_log_path
from run_records.redact import redact

_COUNTERS = (
    "nodes_created",
    "nodes_merged",
    "nodes_recited",
    "nodes_content_changed",
    "conflicts_resolved",
    "tokens",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _non_negative(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _empty_source(source_id: str) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "version": "",
        "pages": None,
        "nodes_created": 0,
        "nodes_merged": 0,
        "nodes_recited": 0,
        "nodes_content_changed": 0,
        "conflicts_resolved": 0,
        "tokens": 0,
        "cost_usd": 0.0,
        "tokens_per_page": None,
        "cost_usd_per_page": None,
    }


def _rates(row: dict[str, Any]) -> None:
    pages = row.get("pages")
    if not isinstance(pages, int) or pages <= 0:
        row["tokens_per_page"] = None
        row["cost_usd_per_page"] = None
        return
    row["tokens_per_page"] = round(int(row["tokens"]) / pages, 4)
    row["cost_usd_per_page"] = round(float(row["cost_usd"]) / pages, 8)


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "records_schema_version": RECORDS_SCHEMA_VERSION,
            "updated_at": None,
            "selection_hash": "",
            "sources": {},
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    sources = payload.get("sources")
    if not isinstance(sources, dict):
        sources = {}
    return {
        "records_schema_version": RECORDS_SCHEMA_VERSION,
        "updated_at": payload.get("updated_at"),
        "selection_hash": str(payload.get("selection_hash") or ""),
        "sources": sources,
    }


def set_selection_hash(run_dir: Path, value: str) -> None:
    """Record the hash of the source selection this run reads."""
    path = provenance_path(Path(run_dir))
    document = _load(path)
    document["selection_hash"] = str(value)
    replace_text(path, json.dumps(document, indent=2, ensure_ascii=False) + "\n")


def load_provenance(run_dir: Path) -> dict[str, Any]:
    root = Path(run_dir)
    return _load(provenance_path(root))


def add_provenance(
    run_dir: Path,
    source_id: str,
    *,
    version: str | None = None,
    pages: int | None = None,
    nodes_created: int = 0,
    nodes_merged: int = 0,
    nodes_recited: int = 0,
    nodes_content_changed: int = 0,
    conflicts_resolved: int = 0,
    tokens: int = 0,
    cost_usd: float = 0.0,
) -> dict[str, Any]:
    """Add counts for one source and rewrite ``provenance.json``.

    ``pages`` is the page count used for per-page rates, not an increment.
    ``nodes_recited`` is a citation added with the content unchanged.
    """
    source = str(source_id or "").strip()
    if not source:
        raise ValueError("provenance requires source_id")
    if isinstance(cost_usd, bool) or not isinstance(cost_usd, (int, float)):
        raise TypeError("cost_usd must be a number")
    if float(cost_usd) < 0:
        raise ValueError("cost_usd must be >= 0")
    deltas = {
        "nodes_created": _non_negative(nodes_created, "nodes_created"),
        "nodes_merged": _non_negative(nodes_merged, "nodes_merged"),
        "nodes_recited": _non_negative(nodes_recited, "nodes_recited"),
        "nodes_content_changed": _non_negative(nodes_content_changed, "nodes_content_changed"),
        "conflicts_resolved": _non_negative(conflicts_resolved, "conflicts_resolved"),
        "tokens": _non_negative(tokens, "tokens"),
    }
    if pages is not None:
        pages = _non_negative(pages, "pages")
    root = Path(run_dir)
    path = provenance_path(root)
    event: dict[str, Any]
    row: dict[str, Any]
    document = _load(path)
    sources = document["sources"]
    current = sources.get(source)
    if not isinstance(current, dict):
        current = _empty_source(source)
    else:
        current = {**_empty_source(source), **current}
        current["source_id"] = source
    if version is not None and str(version).strip():
        current["version"] = str(version).strip()
    if pages is not None:
        current["pages"] = pages
    for name in _COUNTERS:
        current[name] = int(current.get(name) or 0) + deltas[name]
    current["cost_usd"] = round(float(current.get("cost_usd") or 0) + float(cost_usd), 8)
    _rates(current)
    sources[source] = current
    document["updated_at"] = _now()
    document["sources"] = sources
    replace_text(path, json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    event = redact(
        {
            "event": "provenance",
            "event_id": uuid.uuid4().hex,
            "at": document["updated_at"],
            "source_id": source,
            "version": current["version"],
            "pages": current["pages"],
            **deltas,
            "cost_usd": round(float(cost_usd), 8),
        }
    )
    if not isinstance(event, dict):
        event = {"event": "provenance", "source_id": source}
    line = json.dumps(event, ensure_ascii=False, default=str)
    append_text(run_log_path(root), line)
    row = dict(current)
    notify_log(root, event if isinstance(event, dict) else {"event": "provenance"})
    return row
