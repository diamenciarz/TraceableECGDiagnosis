"""The one effective beat list.

Beats the signal check flagged as artifact (``beat_artifact`` overrides) are left
out, the remaining R peaks are put in time order and numbered densely from 0.
Measurements, rules, the beat tools and the report take their beat ordinals from
:func:`effective_beat_list` and from nowhere else. The shared delineation cache
and the stage artifact are never changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from reasoning.run_overrides import artifact_peak_samples
from symptom_detection.delineation_cache import beat_r_peak_sample


@dataclass(frozen=True)
class EffectiveBeat:
    ordinal: int
    peak: int | None
    payload: Any = None


def beat_peak(beat: Any) -> int | None:
    """The sample that places a delineated beat in the window: its anchor, else its R peak.

    The case's ``beat_index.peak_to_ordinal`` and a ``beat_artifact`` entry use this sample
    (``cache.owned_r_peaks``), which can differ by a few samples from one lead's R peak.
    """
    anchor = getattr(beat, "anchor", None)
    return int(anchor) if anchor is not None else beat_r_peak_sample(beat)


def effective_beat_list(
    items: Iterable[tuple[int | None, Any]],
    entries: Iterable[Mapping[str, Any]] | None,
) -> list[EffectiveBeat]:
    """``(r_peak_sample, payload)`` pairs of one source, minus artifact peaks, dense ordinals.

    Pairs are ordered by R peak (stable, so a caller can break ties by its own
    order). A beat without a peak sorts last.
    """
    excluded = artifact_peak_samples(entries)
    kept: list[tuple[int | None, Any]] = []
    for peak, payload in items:
        sample = None if peak is None else int(peak)
        if sample is not None and sample in excluded:
            continue
        kept.append((sample, payload))
    kept.sort(key=lambda item: (item[0] is None, item[0] if item[0] is not None else 0))
    return [EffectiveBeat(ordinal=index, peak=peak, payload=payload) for index, (peak, payload) in enumerate(kept)]
