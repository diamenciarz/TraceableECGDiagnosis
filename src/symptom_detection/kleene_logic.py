"""Kleene three-valued logic for rule and formula evaluation (STA-338)."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

# Bump when rule or metric semantics change (Kleene logic, short-circuit
# behaviour, or how a metric value is computed).
# 3: STA-421 past-end drop + STA-380 baseline
RULE_LOGIC_VERSION = 3


def is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, Real):
        try:
            return not math.isfinite(float(value))
        except (TypeError, OverflowError, ValueError):
            return True
    return False


def kleene_or_scalar(a: Any, b: Any) -> bool | None:
    a_missing = is_missing_scalar(a)
    b_missing = is_missing_scalar(b)
    if not a_missing and bool(a):
        return True
    if not b_missing and bool(b):
        return True
    if a_missing or b_missing:
        return None
    return False


def kleene_and_scalar(a: Any, b: Any) -> bool | None:
    a_missing = is_missing_scalar(a)
    b_missing = is_missing_scalar(b)
    if not a_missing and not bool(a):
        return False
    if not b_missing and not bool(b):
        return False
    if a_missing or b_missing:
        return None
    return True


def kleene_not_scalar(a: Any) -> bool | None:
    if is_missing_scalar(a):
        return None
    return not bool(a)


def kleene_or_reduce(items: list[Any]) -> bool | None:
    reduced: bool | None = False
    for item in items:
        reduced = kleene_or_scalar(reduced, item)
        if reduced is True:
            return True
    return reduced


def kleene_and_reduce(items: list[Any]) -> bool | None:
    reduced: bool | None = True
    for item in items:
        reduced = kleene_and_scalar(reduced, item)
        if reduced is False:
            return False
    return reduced


def compare_scalar(a: Any, op_name: str, b: Any, *, ops: dict[str, Any]) -> bool | None:
    if is_missing_scalar(a) or is_missing_scalar(b):
        return None
    func = ops.get(str(op_name))
    if func is None:
        raise ValueError(f"Unsupported comparison {op_name!r}")
    return bool(func(a, b))
