"""CPU-only beat coverage against expert QRS intervals.

The scorer reads expert fiducials after delineation. It is not an adapter
input. An expert interval is the lead-II pair ``[R_onset, R_offset]`` when
both bounds are present. A missing bound is not filled in.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _as_int_list(raw: object) -> list[int]:
    if raw is None:
        return []
    values: list[int] = []
    for item in list(raw):  # type: ignore[arg-type]
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if number != number:
            continue
        values.append(int(round(number)))
    return values


def _expert_lead_ii(expert_label: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not isinstance(expert_label, Mapping):
        return {}
    delineation = expert_label.get("delineation")
    if isinstance(delineation, Mapping) and isinstance(delineation.get("II"), Mapping):
        return delineation["II"]
    if "R_onsets" in expert_label or "R_offsets" in expert_label:
        return expert_label
    return {}


def _expert_intervals(lead: Mapping[str, Any]) -> list[tuple[int, int]]:
    onsets = _as_int_list(lead.get("R_onsets"))
    offsets = _as_int_list(lead.get("R_offsets"))
    count = min(len(onsets), len(offsets))
    intervals: list[tuple[int, int]] = []
    for index in range(count):
        onset = int(onsets[index])
        offset = int(offsets[index])
        if offset < onset:
            continue
        intervals.append((onset, offset))
    return intervals


def _beat_anchor(beat: Any) -> int | None:
    if isinstance(beat, Mapping):
        raw = beat.get("anchor")
    else:
        raw = getattr(beat, "anchor", None)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _stretch(expert_label: Mapping[str, Any] | None) -> tuple[int, int] | None:
    """Half-open annotated stretch. A label with no marks has no stretch."""
    if not isinstance(expert_label, dict):
        return None
    from evaluation.delineation_experiments import annotated_stretch_from_label

    return annotated_stretch_from_label(expert_label, lead="II")


def beat_coverage(
    beats: Sequence[Any],
    expert_label: Mapping[str, Any] | None,
) -> dict[str, int]:
    """Coverage inside the expert-annotated stretch.

    The splitter still runs on the full record. This scorer only counts
    anchors and expert QRS intervals inside the lead-II
    ``annotated_stretch_from_label`` (half-open). Anchors outside that
    stretch are ``outside_annotated``.

    ``inside`` is the number of pipeline anchors inside the stretch.
    ``outside_annotated`` is the number outside it. ``spurious`` is an
    inside anchor that sits in no expert lead-II ``[R_onset, R_offset]``.
    ``split`` is an expert interval inside the stretch that contains more
    than one anchor. ``kept`` / ``missed`` use the same intervals.
    Anchors that were not stamped are not invented.
    """
    lead = _expert_lead_ii(expert_label)
    intervals = _expert_intervals(lead)
    anchors = [anchor for beat in beats if (anchor := _beat_anchor(beat)) is not None]
    stretch = _stretch(expert_label if isinstance(expert_label, dict) else None)
    if stretch is None:
        inside_anchors = list(anchors)
        outside = 0
        considered = list(intervals)
    else:
        lo, hi = stretch
        inside_anchors = [anchor for anchor in anchors if lo <= anchor < hi]
        outside = sum(1 for anchor in anchors if not (lo <= anchor < hi))
        considered = [
            (onset, offset)
            for onset, offset in intervals
            if offset >= lo and onset < hi
        ]
    kept = 0
    missed = 0
    split = 0
    for onset, offset in considered:
        hits = sum(1 for anchor in inside_anchors if onset <= anchor <= offset)
        if hits == 1:
            kept += 1
        elif hits == 0:
            missed += 1
        else:
            split += 1
    spurious = sum(
        1
        for anchor in inside_anchors
        if not any(onset <= anchor <= offset for onset, offset in considered)
    )
    return {
        "inside": len(inside_anchors),
        "outside_annotated": outside,
        "spurious": spurious,
        "split": split,
        "kept": kept,
        "missed": missed,
    }
