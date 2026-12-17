"""Tunable analysis-window constants and sample-range helpers.

The visible window and the rule slot are both ``ANALYSIS_WINDOW_SECONDS``.
Slots are a fixed grid from sample 0. The NeuroKit edge pad is how far
delineation may look past a slot boundary.
"""

from __future__ import annotations

# Visible analysis window. Records longer than this are viewed as a sliding slice.
ANALYSIS_WINDOW_SECONDS = 10.0

# Extra samples fed to NeuroKit on each side of a gap (filters / DWT edge transients).
# Not shown in the plots; beats whose R-peak falls only in the pad are dropped.
DELINEATION_EDGE_PAD_SECONDS = 2.0

# NeuroKit `ecg_segment` refuses inputs shorter than ~4 s. Tiny leftover gaps
# after a slide are expanded to at least this before delineate().
MIN_DELINEATE_SECONDS = 4.0

# Frontend debounce for evaluate-after-slide (milliseconds). Mirrored in TS.
EVALUATE_DEBOUNCE_MS = 250

# Axios timeout for evaluate only (milliseconds). Mirrored in TS.
AXIOS_EVALUATE_TIMEOUT_MS = 180_000


def samples_for_seconds(seconds: float, sampling_rate: int) -> int:
    fs = max(1, int(sampling_rate))
    return max(1, int(round(float(seconds) * fs)))


def analysis_window_sample_count(n_samples: int, sampling_rate: int) -> int:
    n_samples = max(0, int(n_samples))
    if n_samples == 0:
        return 0
    cap = samples_for_seconds(ANALYSIS_WINDOW_SECONDS, sampling_rate)
    return min(n_samples, cap)


def clamp_analysis_window(
    start_sample: int | None,
    end_sample: int | None,
    n_samples: int,
    sampling_rate: int,
) -> tuple[int, int]:
    """Return a half-open ``[start, end)`` window of at most ``ANALYSIS_WINDOW_SECONDS``."""
    n_samples = max(0, int(n_samples))
    if n_samples == 0:
        return 0, 0

    length = analysis_window_sample_count(n_samples, sampling_rate)
    if n_samples <= length:
        return 0, n_samples

    if start_sample is None or end_sample is None:
        return 0, length

    start = int(start_sample)
    end = int(end_sample)
    requested = end - start
    if requested <= 0:
        requested = length
    span = min(length, requested)
    start = max(0, min(start, n_samples - span))
    return start, start + span


def padded_range(
    start_sample: int,
    end_sample: int,
    n_samples: int,
    sampling_rate: int,
) -> tuple[int, int]:
    """Expand ``[start, end)`` by the NeuroKit edge pad, clipped to the recording."""
    n_samples = max(0, int(n_samples))
    pad = samples_for_seconds(DELINEATION_EDGE_PAD_SECONDS, sampling_rate)
    start = max(0, int(start_sample) - pad)
    end = min(n_samples, int(end_sample) + pad)
    if end < start:
        return 0, n_samples
    return start, end


def ensure_min_delineate_range(
    start_sample: int,
    end_sample: int,
    n_samples: int,
    sampling_rate: int,
) -> tuple[int, int]:
    """Grow ``[start, end)`` to at least ``MIN_DELINEATE_SECONDS``, clipped to the recording."""
    n_samples = max(0, int(n_samples))
    start = int(start_sample)
    end = int(end_sample)
    if n_samples <= 0 or end <= start:
        return 0, n_samples
    min_len = min(n_samples, samples_for_seconds(MIN_DELINEATE_SECONDS, sampling_rate))
    if end - start >= min_len:
        return max(0, start), min(n_samples, end)
    extra = min_len - (end - start)
    start -= extra // 2
    end = start + min_len
    if start < 0:
        start = 0
        end = min_len
    if end > n_samples:
        end = n_samples
        start = max(0, end - min_len)
    return start, end


def merge_ranges(ranges: list[tuple[int, int]], min_gap: int = 0) -> list[tuple[int, int]]:
    if not ranges:
        return []
    ordered = sorted((int(start), int(end)) for start, end in ranges if end > start)
    if not ordered:
        return []
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + min_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def subtract_covered(
    request: tuple[int, int],
    covered: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return sub-ranges of ``request`` that are not in ``covered`` (half-open)."""
    start, end = int(request[0]), int(request[1])
    if end <= start:
        return []
    remaining = [(start, end)]
    for cov_start, cov_end in merge_ranges(covered):
        next_remaining: list[tuple[int, int]] = []
        for seg_start, seg_end in remaining:
            if cov_end <= seg_start or cov_start >= seg_end:
                next_remaining.append((seg_start, seg_end))
                continue
            if seg_start < cov_start:
                next_remaining.append((seg_start, min(seg_end, cov_start)))
            if cov_end < seg_end:
                next_remaining.append((max(seg_start, cov_end), seg_end))
        remaining = [(s, e) for s, e in next_remaining if e > s]
        if not remaining:
            break
    return remaining


def slot_span_samples(sampling_rate: int, slot_seconds: float | None = None) -> int:
    """Samples in one grid slot. Production uses ``ANALYSIS_WINDOW_SECONDS``."""
    seconds = ANALYSIS_WINDOW_SECONDS if slot_seconds is None else float(slot_seconds)
    return samples_for_seconds(seconds, sampling_rate)


def slot_index_for_sample(
    sample: int,
    sampling_rate: int,
    slot_seconds: float | None = None,
) -> int:
    """Slot that owns ``sample``. A sample on a grid line belongs to the later slot."""
    span = slot_span_samples(sampling_rate, slot_seconds)
    if int(sample) <= 0:
        return 0
    return int(sample) // span


def slot_bounds(
    slot_index: int,
    n_samples: int,
    sampling_rate: int,
    slot_seconds: float | None = None,
) -> tuple[int, int]:
    """Half-open ``[start, end)`` for ``slot_index``, clipped to the recording."""
    n_samples = max(0, int(n_samples))
    span = slot_span_samples(sampling_rate, slot_seconds)
    start = max(0, int(slot_index)) * span
    end = min(n_samples, start + span)
    return start, end


def slot_is_complete(
    slot_index: int,
    n_samples: int,
    sampling_rate: int,
    slot_seconds: float | None = None,
) -> bool:
    """True when the recording already covers the whole slot."""
    span = slot_span_samples(sampling_rate, slot_seconds)
    return int(n_samples) >= (int(slot_index) + 1) * span


def slots_overlapping(
    start_sample: int,
    end_sample: int,
    n_samples: int,
    sampling_rate: int,
    slot_seconds: float | None = None,
) -> list[int]:
    """Slot indexes touched by the half-open sample range, in order."""
    n_samples = max(0, int(n_samples))
    start = int(start_sample)
    end = int(end_sample)
    if n_samples <= 0 or end <= start:
        return []
    start = max(0, start)
    end = min(n_samples, end)
    if end <= start:
        return []
    span = slot_span_samples(sampling_rate, slot_seconds)
    first = start // span
    last = (end - 1) // span
    return list(range(first, last + 1))


def completed_slot_count(
    n_samples: int,
    sampling_rate: int,
    slot_seconds: float | None = None,
) -> int:
    span = slot_span_samples(sampling_rate, slot_seconds)
    if span <= 0:
        return 0
    return max(0, int(n_samples)) // span


def window_payload(
    start_sample: int,
    end_sample: int,
    n_samples: int,
    sampling_rate: int,
) -> dict[str, float | int]:
    fs = max(1, int(sampling_rate))
    start = int(start_sample)
    end = int(end_sample)
    return {
        "start_sample": start,
        "end_sample": end,
        "start_seconds": start / fs,
        "end_seconds": end / fs,
        "duration_seconds": n_samples / fs if n_samples else 0.0,
        "n_samples": int(n_samples),
    }
