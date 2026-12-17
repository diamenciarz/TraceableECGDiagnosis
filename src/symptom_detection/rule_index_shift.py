"""Shift sample indexes in cached rule payloads between absolute and window coords."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

_PASSTHROUGH_KEYS = {
    "beat_ids",
    "value",
    "values",
    "formula",
    "node_name",
    "rule_name",
    "lead",
    "source",
    "metric_name",
    "delineation_features",
    "kind",
    "type",
    "name",
    "symptoms",
    "resulting_diagnoses",
    "satisfied",
    "satisfied_rules",
    "triggered_symptoms",
}


def shift_rule_indexes(payload: Any, delta: int) -> Any:
    """Return a deep copy of ``payload`` with sample indexes offset by ``delta``.

    ``beat_ids`` and metric ``value`` arrays are left unchanged. Empty/None
    index fields stay empty.
    """
    if delta == 0:
        return deepcopy(payload)
    return _shift(deepcopy(payload), int(delta))


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _shift(node: Any, delta: int) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _PASSTHROUGH_KEYS and key not in {
                "triggered_symptoms",
                "symptoms",
            }:
                out[key] = value
            elif key == "point" and _is_int(value):
                out[key] = int(value) + delta
            elif key == "points" and isinstance(value, list) and all(_is_int(item) for item in value):
                out[key] = [int(item) + delta for item in value]
            elif key == "range" and _is_pair(value):
                out[key] = [int(value[0]) + delta, int(value[1]) + delta]
            elif key == "ranges" and _is_pair_list(value):
                out[key] = [[int(start) + delta, int(end) + delta] for start, end in value]
            elif key == "indexes":
                out[key] = _shift_indexes_field(value, delta)
            elif key == "heartbeat_boundaries" and isinstance(value, list):
                out[key] = [int(item) + delta for item in value if _is_int(item)]
            else:
                out[key] = _shift(value, delta)
        return out
    if isinstance(node, list):
        if _is_pair_list(node):
            return [[int(start) + delta, int(end) + delta] for start, end in node]
        if node and all(_is_int(item) for item in node):
            return [int(item) + delta for item in node]
        return [_shift(item, delta) for item in node]
    return node


def _is_pair(value: Any) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(_is_int(item) for item in value)


def _is_pair_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(_is_pair(item) for item in value)


def _shift_indexes_field(value: Any, delta: int) -> Any:
    if isinstance(value, dict):
        out = dict(value)
        if "points" in out and isinstance(out["points"], list):
            out["points"] = [int(item) + delta for item in out["points"] if _is_int(item)]
        if "ranges" in out and isinstance(out["ranges"], list):
            shifted = []
            for pair in out["ranges"]:
                if _is_pair(pair):
                    shifted.append([int(pair[0]) + delta, int(pair[1]) + delta])
            out["ranges"] = shifted
        return out
    if _is_pair_list(value):
        return [[int(start) + delta, int(end) + delta] for start, end in value]
    if isinstance(value, list) and all(_is_int(item) for item in value):
        return [int(item) + delta for item in value]
    return value
