"""Read an ``inspect_beat_signal`` result: rows of up to 10 mV values led by the window sample index."""

from __future__ import annotations

from typing import Any, Sequence


def samples_from_rows(rows: Sequence[Sequence[Any]]) -> dict[int, float]:
    """``{window sample index: value}``: row ``r``, value ``j`` is sample ``r[0] + j`` at ``r[1 + j]``."""
    out: dict[int, float] = {}
    for row in rows:
        for offset, value in enumerate(row[1:]):
            out[int(row[0]) + offset] = float(value)
    return out
