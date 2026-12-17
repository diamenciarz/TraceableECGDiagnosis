"""One money field name for new run records, with legacy ``usd`` reads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

MONEY_FIELD = "cost_usd"
LEGACY_MONEY_FIELD = "usd"


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def row_cost_usd(row: Mapping[str, Any]) -> float | None:
    """Return the row charge, accepting legacy ``usd`` or canonical ``cost_usd``."""
    value = row.get(MONEY_FIELD)
    if value is None:
        value = row.get(LEGACY_MONEY_FIELD)
    return _as_float(value)


def set_row_cost_usd(row: dict[str, Any], usd: float | None) -> dict[str, Any]:
    """Write the canonical money field for new records."""
    if usd is not None:
        row[MONEY_FIELD] = round(float(usd), 8)
        row.pop(LEGACY_MONEY_FIELD, None)
    return row


def sum_row_cost_usd(rows: Sequence[Mapping[str, Any]]) -> float:
    return round(sum(row_cost_usd(row) or 0.0 for row in rows), 8)


def known_cost_usd(rows: Sequence[Mapping[str, Any]]) -> float | None:
    """One total for a ledger and for the inspector.

    No rows is null. A known ``$0`` is ``0.0``. One missing or unknown charge
    makes the total null.
    """
    if not rows:
        return None
    total = 0.0
    for row in rows:
        if row.get("usd_known") is False:
            return None
        usd = row_cost_usd(row)
        if usd is None:
            return None
        total += float(usd)
    return round(total, 8)


def attach_row_usd_view(row: dict[str, Any]) -> dict[str, Any]:
    """Mirror ``row_cost_usd`` onto the legacy ``usd`` key for in-memory/API rows."""
    charge = row_cost_usd(row)
    if charge is not None:
        row[LEGACY_MONEY_FIELD] = charge
    return row


def cost_row_role(row: Mapping[str, Any]) -> str:
    """Actor tag for grouping/filtering: ``worker_kind`` then legacy ``role``.

    Matches ``run_records.reader`` agent-kind resolution on cost rows.
    """
    for key in ("worker_kind", "role"):
        text = str(row.get(key) or "").strip()
        if text:
            return text
    return ""


def write_cost_actor_fields(
    row: dict[str, Any],
    *,
    role: str | None = None,
    worker_kind: str | None = None,
) -> dict[str, Any]:
    """Write either legacy ``role`` or V7 ``worker_kind``, never both."""
    kind = str(worker_kind or "").strip()
    if kind:
        row["worker_kind"] = kind
        row.pop("role", None)
        return row
    actor = str(role or "").strip()
    if actor:
        row["role"] = actor
        row.pop("worker_kind", None)
    return row
