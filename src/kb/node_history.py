"""Read-side node history for reasoning: JSON load and pack-facing events.

Builder append/write and run-state loading stay in ``graph_building.node_history``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ENTRY_TYPES = (
    "source_conflict_resolved",
    "citation_added",
    "criterion_refined",
    "split",
    "merged",
    "edition_superseded",
    "global_rule_applied",
    "edge_from_cross_reference",
    "inference_reviewed",
)

ACTOR_KEYS = frozenset({"agent", "agent_name", "agent_id", "role", "subagent", "actor"})


def _kept_indexes(entry: dict[str, Any]) -> set[int] | None:
    if entry.get("type") != "source_conflict_resolved":
        return None
    outcome = entry.get("outcome") if isinstance(entry.get("outcome"), dict) else {}
    kind = outcome.get("kind")
    if kind == "one_kept":
        try:
            return {int(outcome.get("quote_index"))}
        except (TypeError, ValueError):
            return set()
    if kind == "several_kept":
        indexes: set[int] = set()
        for item in outcome.get("kept") or []:
            if not isinstance(item, dict):
                continue
            try:
                indexes.add(int(item.get("quote_index")))
            except (TypeError, ValueError):
                continue
        return indexes
    return set()


def _rejected_quote_texts(entries: list[dict[str, Any]]) -> set[str]:
    banned: set[str] = set()
    for entry in entries:
        kept = _kept_indexes(entry)
        if kept is None:
            continue
        for index, quote in enumerate(entry.get("quotes") or []):
            if not isinstance(quote, dict) or index in kept:
                continue
            text = str(quote.get("text") or "").strip()
            if text:
                banned.add(text)
    return banned


def _drop_banned_quotes(quotes: Any, banned: set[str]) -> Any:
    if not isinstance(quotes, list):
        return []
    kept_list: list[Any] = []
    for item in quotes:
        if isinstance(item, dict):
            text = str(item.get("text") or "").strip()
            if text and text not in banned:
                kept_list.append(item)
        elif str(item).strip() and str(item).strip() not in banned:
            kept_list.append(item)
    return kept_list


def _filter_reasoning_events(
    events: list[dict[str, Any]],
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    banned = _rejected_quote_texts(entries)
    strip = ACTOR_KEYS | {"reason", "outcome"}
    cleaned_rows: list[dict[str, Any]] = []
    for event in events:
        if event.get("type") in ENTRY_TYPES or event.get("layer") == "entry":
            continue
        cleaned = {key: value for key, value in event.items() if key not in strip}
        quotes = cleaned.get("quotes")
        if banned and quotes:
            cleaned["quotes"] = _drop_banned_quotes(quotes, banned)
        cleaned_rows.append(cleaned)
    return cleaned_rows


def reasoning_history_events(node_history: Any) -> list[dict[str, Any]]:
    """Operations the reasoning pack may read.

    Typed entries are omitted. Quote text that a conflict entry did not keep
    is omitted. Kept quotes on low-level operations stay, because the graph
    often stores citations only in history.
    """
    if node_history is None:
        return []
    entries: list[dict[str, Any]] = []
    if isinstance(node_history, list):
        events = [event for event in node_history if isinstance(event, dict)]
    elif isinstance(node_history, dict):
        raw_events = node_history.get("events")
        if isinstance(raw_events, list):
            events = [event for event in raw_events if isinstance(event, dict)]
        else:
            events = []
            by_node = node_history.get("by_node")
            if isinstance(by_node, dict):
                for node, rows in by_node.items():
                    for row in rows or []:
                        if not isinstance(row, dict):
                            continue
                        event = dict(row)
                        event.setdefault("node", node)
                        events.append(event)
        raw_entries = node_history.get("entries")
        if isinstance(raw_entries, list):
            entries = [entry for entry in raw_entries if isinstance(entry, dict)]
    else:
        return []
    return _filter_reasoning_events(events, entries)


def load_node_history(path: Path) -> dict[str, Any]:
    """Read a stored history JSON object. Missing or invalid files are empty."""
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}
