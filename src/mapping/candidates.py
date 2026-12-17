"""Candidate lists for the A3 code merge. Conflicts are a lead-facing view."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from mapping.types import CONFLICT_POLARITIES, DocumentResult


def conflict_subject_keys(candidates: list[dict[str, Any]]) -> list[str]:
    """Subject keys with two different asserted/negative values.

    ``not_mentioned`` never participates in a conflict.
    """
    grouped: dict[str, list[tuple[Any, str]]] = defaultdict(list)
    for row in candidates:
        polarity = str(row.get("polarity") or "")
        if polarity not in CONFLICT_POLARITIES:
            continue
        key = str(row.get("subject_key") or "").strip()
        if not key:
            continue
        grouped[key].append((row.get("value"), polarity))
    out: list[str] = []
    for key, pairs in grouped.items():
        distinct = set(pairs)
        if len(distinct) > 1:
            out.append(key)
    return sorted(out)


def lead_conflicts(results: list[DocumentResult]) -> list[dict[str, Any]]:
    """Nodes that reach the lead as conflicts (same-document disagreements)."""
    conflicts: list[dict[str, Any]] = []
    for result in results:
        keys = set(conflict_subject_keys(result.candidates))
        if not keys:
            continue
        by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in result.candidates:
            key = str(row.get("subject_key") or "")
            if key in keys:
                by_key[key].append(row)
        for key in sorted(by_key):
            rows = by_key[key]
            display = str(rows[0].get("node_name") or key)
            conflicts.append(
                {
                    "subject_key": key,
                    "node_name": display,
                    "document_id": result.document_id,
                    "candidates": rows,
                }
            )
    return conflicts
