"""Frozen-row numeric helpers shared by read tools and ref resolve."""

from __future__ import annotations

from typing import Any


def _outputs_from_frozen(row: dict[str, Any]) -> dict[int, Any]:
    raw = row.get("outputs") or {}
    out: dict[int, Any] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            try:
                out[int(key)] = value
            except (TypeError, ValueError):
                continue
    return out


def _numeric_values(raw: dict[str, Any], ordinals: list[int] | None) -> dict[int, float]:
    wanted = set(ordinals) if ordinals is not None else None
    out: dict[int, float] = {}
    if not isinstance(raw, dict):
        return out
    for key, value in raw.items():
        try:
            ordinal = int(key)
        except (TypeError, ValueError):
            continue
        if wanted is not None and ordinal not in wanted:
            continue
        try:
            if isinstance(value, bool) or value is None:
                continue
            out[ordinal] = float(value)
        except (TypeError, ValueError):
            continue
    return out
