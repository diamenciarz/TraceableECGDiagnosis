"""Shared tool-argument checks used by more than one agent family."""

from __future__ import annotations

from typing import Any

# Tools cap a requested list length at this value.
TOOL_MAX_TOP_K = 10
_TOP_K_ERROR = f"Error: top_k must be an integer from 1 to {TOOL_MAX_TOP_K}."


def _top_k_limit(value: Any) -> int | str:
    if isinstance(value, bool):
        return _TOP_K_ERROR
    try:
        limit = int(value)
    except (TypeError, ValueError):
        return _TOP_K_ERROR
    if limit < 1 or limit > TOOL_MAX_TOP_K:
        return _TOP_K_ERROR
    return limit


top_k_limit = _top_k_limit
