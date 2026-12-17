"""The one rule for reading a value list that may or may not carry beat ids.

A trace or rule dict carries ``value`` and ``beat_ids``. A beat id is the key of
its value only when the ids are present, parse as integers, and line up one to
one with the values. In every other case there is no beat attribution: the
values are returned as ``unattributed`` and no beat index is ever invented
from list positions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple


class BeatValues(NamedTuple):
    attributed: tuple[tuple[int, Any], ...]
    unattributed: tuple[Any, ...]


_EMPTY = BeatValues((), ())


def _parse_ids(beat_ids: Any, expected: int) -> list[int] | None:
    if not isinstance(beat_ids, (list, tuple)) or len(beat_ids) != expected:
        return None
    ids: list[int] = []
    for raw in beat_ids:
        if isinstance(raw, bool):
            return None
        try:
            ids.append(int(raw))
        except (TypeError, ValueError):
            return None
    return ids


def beat_values(node: Mapping[str, Any]) -> BeatValues:
    """Split ``node["value"]`` into beat-attributed pairs and unattributed values.

    ``None`` gives nothing. A scalar is a single unattributed value. A list is
    attributed only when ``node["beat_ids"]`` is a same-length list of integers.
    """
    raw = node.get("value")
    if raw is None:
        return _EMPTY
    if not isinstance(raw, list):
        return BeatValues((), (raw,))
    ids = _parse_ids(node.get("beat_ids"), len(raw))
    if ids is None:
        return BeatValues((), tuple(raw))
    return BeatValues(tuple(zip(ids, raw)), ())
