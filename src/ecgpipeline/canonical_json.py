"""Stable JSON for hashes and on-disk cache keys."""

from __future__ import annotations

import json
from typing import Any


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def canonical_json(value: Any) -> str:
    """Serialize ``value`` with sorted keys and compact separators."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)
