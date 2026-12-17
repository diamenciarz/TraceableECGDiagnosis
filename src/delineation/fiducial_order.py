"""Shared per-beat, per-lead fiducial order check (STA-359).

Required order, where present:

    P onset ≤ P peak ≤ P offset ≤ QRS onset < R peak < QRS offset
    ≤ T onset ≤ T peak ≤ T offset

A J point (QRS offset) at or after the next R peak on the same lead is also
a violation when that next R exists. The next R is the measured end of the
RR interval. There is no duration constant.

Violating fiducials are set to NaN. The beat is kept and values are not
shifted. Downstream metrics already skip non-finite fiducials.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any

ORDERED_FIDUCIALS: tuple[str, ...] = (
    "P_onsets",
    "P_peaks",
    "P_offsets",
    "R_onsets",
    "R_peaks",
    "R_offsets",
    "T_onsets",
    "T_peaks",
    "T_offsets",
)

# Relation from ORDERED_FIDUCIALS[i] to ORDERED_FIDUCIALS[i + 1].
# True means strict `<`; False means `≤`.
_LINK_STRICT: tuple[bool, ...] = (
    False,  # P onset ≤ P peak
    False,  # P peak ≤ P offset
    False,  # P offset ≤ QRS onset
    True,  # QRS onset < R peak
    True,  # R peak < QRS offset
    False,  # QRS offset ≤ T onset
    False,  # T onset ≤ T peak
    False,  # T peak ≤ T offset
)

MISSING = float("nan")


def is_finite_sample(value: Any) -> bool:
    """True when ``value`` is a finite sample index."""
    return finite_sample(value) is not None


def finite_sample(value: Any) -> float | None:
    """Return a finite sample index, or None when missing."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _requires_strict(left_index: int, right_index: int) -> bool:
    return any(_LINK_STRICT[index] for index in range(left_index, right_index))


def _pair_holds(left: float, right: float, *, strict: bool) -> bool:
    return left < right if strict else left <= right


def violating_fiducials(
    lead_feats: Mapping[str, Any],
    next_r: float | None = None,
) -> tuple[set[str], int]:
    """Fiducial names involved in order or next-R violations on one beat-lead.

    Returns the names to set missing and the number of violation events
    (each failing ordered pair, plus a J point at or beyond the next R).
    """
    present: list[tuple[int, str, float]] = []
    for index, name in enumerate(ORDERED_FIDUCIALS):
        sample = finite_sample(lead_feats.get(name))
        if sample is None:
            continue
        present.append((index, name, sample))

    involved: set[str] = set()
    events = 0
    for left_pos, (left_index, left_name, left_value) in enumerate(present):
        for right_index, right_name, right_value in present[left_pos + 1 :]:
            if _pair_holds(
                left_value,
                right_value,
                strict=_requires_strict(left_index, right_index),
            ):
                continue
            involved.add(left_name)
            involved.add(right_name)
            events += 1

    j_point = finite_sample(lead_feats.get("R_offsets"))
    following_r = finite_sample(next_r)
    if j_point is not None and following_r is not None and j_point >= following_r:
        involved.add("R_offsets")
        events += 1
    return involved, events


def apply_lead_order_check(
    lead_feats: MutableMapping[str, Any],
    next_r: float | None = None,
) -> int:
    """Set involved fiducials on one beat-lead to NaN. Return event count."""
    involved, events = violating_fiducials(lead_feats, next_r)
    for name in involved:
        lead_feats[name] = MISSING
    return events


def apply_fiducial_order_check(beats: Sequence[Any]) -> dict[str, int]:
    """Apply the check to every beat and lead. Return per-lead event counts.

    ``beats`` are objects with a ``leads`` map of lead → fiducial → sample.
    Missing or non-finite values are ignored. The next R on the same lead,
    when present, is the RR-based J-point limit.
    """
    counts: dict[str, int] = {}
    n_beats = len(beats)
    for index, beat in enumerate(beats):
        leads = getattr(beat, "leads", None)
        if not isinstance(leads, dict):
            continue
        next_leads = getattr(beats[index + 1], "leads", None) if index + 1 < n_beats else None
        if not isinstance(next_leads, dict):
            next_leads = {}
        for lead, feats in leads.items():
            if not isinstance(feats, dict):
                continue
            following = next_leads.get(lead) if isinstance(next_leads.get(lead), dict) else {}
            events = apply_lead_order_check(
                feats,
                finite_sample((following or {}).get("R_peaks")),
            )
            if events:
                counts[str(lead)] = counts.get(str(lead), 0) + events
    return counts


def format_violation_counts(counts: Mapping[str, int]) -> str:
    """Compact per-lead counts for a log line."""
    items = [(str(lead), int(count)) for lead, count in counts.items() if int(count) > 0]
    if not items:
        return "none"
    items.sort(key=lambda item: item[0])
    return " ".join(f"{lead}={count}" for lead, count in items)
