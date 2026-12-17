"""Where a rule fired: the attributed beats whose stored output is true.

Built on the frozen row that ``case_reads`` writes from ``beat_values()``: its
``outputs`` hold only beat-attributed values. Unattributed outputs are never
turned into beats, so a rule with only those has no fired ordinals.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reasoning.frozen_rows import _outputs_from_frozen
from symptom_detection.AnomalyDetector import AnomalyDetector


def fired_ordinals(row: Mapping[str, Any]) -> list[int]:
    """Sorted attributed beats on which the rule's output is truthy.

    Truthiness is ``AnomalyDetector.reduce_stored_rule_value``: ``None`` is
    unknown, ``3.0`` is true, ``0`` and ``False`` are not. Beats outside the
    rule's evaluable ordinals are dropped when the row lists them.
    """
    evaluable = row.get("evaluable_ordinals")
    allowed = {int(item) for item in evaluable} if evaluable else None
    fired = [
        beat
        for beat, value in _outputs_from_frozen(dict(row)).items()
        if AnomalyDetector.reduce_stored_rule_value(value) is True
        and (allowed is None or beat in allowed)
    ]
    return sorted(fired)


def has_only_unattributed_outputs(row: Mapping[str, Any]) -> bool:
    """True when the rule has output values but none is attributed to a beat."""
    return bool(row.get("unattributed_outputs")) and not _outputs_from_frozen(dict(row))
