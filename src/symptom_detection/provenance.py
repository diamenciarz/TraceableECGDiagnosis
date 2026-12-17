from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict
import numpy as np

from symptom_detection.array_utils import _normalize_indexes


def _to_json_value(value: float | np.ndarray | np.bool_ | np.generic | bool) -> float | int | bool | list[Any] | None:
    """Convert numpy-rich values into JSON-serializable Python objects.

    NaN, positive infinity and negative infinity are converted to ``None``
    because they are not valid JSON values and represent missing/invalid
    metric results.
    """
    if isinstance(value, np.ndarray):
        return [
            None if isinstance(item, float) and not math.isfinite(item) else item
            for item in value.tolist()
        ]
    if isinstance(value, np.generic):
        return _to_json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value  # type: ignore[return-value]


@dataclass
class SymptomEvaluation:
    node_name: str
    value: float | np.ndarray
    indexes: np.ndarray
    trace: Dict[str, Any]
    beat_ids: np.ndarray | None = None

    def as_basic_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "node_name": self.node_name,
            "value": _to_json_value(self.value),
            "indexes": _normalize_indexes(self.indexes),
        }
        if self.beat_ids is not None and getattr(self.beat_ids, "size", 0):
            payload["beat_ids"] = self.beat_ids.tolist()
        return payload

    def as_trace_dict(self) -> Dict[str, Any]:
        payload = self.as_basic_dict()
        for key, value in self.trace.items():
            if key in {"node_name", "value", "indexes"}:
                continue
            payload[key] = value
        trace_indexes = self.trace.get("indexes")
        normalized = payload["indexes"]
        if (
            isinstance(trace_indexes, dict)
            and not normalized.get("points")
            and not normalized.get("ranges")
            and (trace_indexes.get("points") or trace_indexes.get("ranges"))
        ):
            payload["indexes"] = trace_indexes
        return payload


def to_json_value(value: float | np.ndarray | np.bool_ | np.generic | bool) -> float | int | bool | list[Any]:
    return _to_json_value(value)
