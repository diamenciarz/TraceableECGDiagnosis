"""Shared wave-run helpers for class-mask delineators (STA-368).

Onsets and offsets are the first and last samples of a contiguous class run.
Cross-lead QRS consensus is an overlap cluster of vote-lead QRS runs — the
same lead set NeuroKit uses for R-peak voting. A beat confirmed on more
than one vote lead is kept even when other leads have no QRS there. No
duration constant is used: fragments are merged only when they overlap a
consensus beat, and they are dropped when they do not.
"""

from __future__ import annotations

from math import gcd
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.signal import resample_poly

# Bundled codec_v6_int8.onnx native rate (vitaldb/openecg).
OPENECG_FS = 500

# OpenECG frame classes (openecg.eval SUPER_*).
FRAME_NONE = 0
FRAME_P = 1
FRAME_QRS = 2
FRAME_T = 3
FRAME_PACED_QRS = 4

QRS_CLASSES = (FRAME_QRS, FRAME_PACED_QRS)


def fold_paced_qrs(frame: np.ndarray) -> np.ndarray:
    """Copy ``frame`` with paced QRS (4) folded to QRS (2)."""
    out = np.asarray(frame, dtype=np.int16).copy()
    out[out == FRAME_PACED_QRS] = FRAME_QRS
    return out


def contiguous_runs(values: np.ndarray, class_id: int | None = None) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` runs. ``class_id=None`` treats ``values`` as a bool mask."""
    arr = np.asarray(values)
    if arr.size == 0:
        return []
    mask = arr.astype(bool) if class_id is None else arr == int(class_id)
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    delta = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(delta == 1)
    ends = np.flatnonzero(delta == -1) - 1
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def majority_presence_mask(masks: Sequence[np.ndarray]) -> np.ndarray:
    """True where strictly more than half of the masks are True (no duration constant)."""
    if not masks:
        return np.array([], dtype=bool)
    stacked = np.stack([np.asarray(mask, dtype=bool) for mask in masks], axis=0)
    n_leads = int(stacked.shape[0])
    return stacked.sum(axis=0) * 2 > n_leads


def _overlap_clusters(
    runs: Sequence[tuple[int, int, int]],
) -> list[list[tuple[int, int, int]]]:
    """Union-find clusters of ``(lead_index, start, end)`` runs that overlap."""
    n = len(runs)
    parent = list(range(n))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for i in range(n):
        left = (runs[i][1], runs[i][2])
        for j in range(i + 1, n):
            if run_overlaps(left, (runs[j][1], runs[j][2])):
                union(i, j)
    clusters: dict[int, list[tuple[int, int, int]]] = {}
    for index, run in enumerate(runs):
        clusters.setdefault(find(index), []).append(run)
    return list(clusters.values())


def consensus_qrs_runs(
    qrs_masks: Mapping[str, np.ndarray],
    vote_leads: Sequence[str],
) -> list[tuple[int, int]]:
    """Global QRS beats from overlapping vote-lead runs.

    Sample-wise majority drops a beat when QRS labels do not coincide on the
    same sample. Cluster by overlap instead: a beat is kept when it is
    confirmed on more than one vote lead (or on the only vote lead). A
    single-lead fragment with no overlapping partner is dropped. No duration
    constant.
    """
    leads = [lead for lead in vote_leads if lead in qrs_masks] or list(qrs_masks)
    if not leads:
        return []
    labeled: list[tuple[int, int, int]] = []
    for lead_index, lead in enumerate(leads):
        for start, end in contiguous_runs(qrs_masks[lead]):
            labeled.append((lead_index, start, end))
    if not labeled:
        return []
    min_leads = 1 if len(leads) == 1 else 2
    consensus: list[tuple[int, int]] = []
    for members in _overlap_clusters(labeled):
        if len({item[0] for item in members}) < min_leads:
            continue
        consensus.append((min(item[1] for item in members), max(item[2] for item in members)))
    consensus.sort(key=lambda item: (item[0], item[1]))
    return consensus


def run_overlaps(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return int(left[0]) <= int(right[1]) and int(left[1]) >= int(right[0])


def merge_fragments_into_consensus(
    fragments: Sequence[tuple[int, int]],
    consensus: Sequence[tuple[int, int]],
) -> list[tuple[int, int] | None]:
    """One slot per consensus beat: first overlapping start through last overlapping end.

    A lead that has no overlapping fragment keeps a ``None`` slot so beat
    indexes stay aligned. Fragments that do not overlap any consensus beat
    are dropped.
    """
    merged: list[tuple[int, int] | None] = []
    for beat in consensus:
        overlapping = [fragment for fragment in fragments if run_overlaps(fragment, beat)]
        if not overlapping:
            merged.append(None)
            continue
        merged.append(
            (min(start for start, _end in overlapping), max(end for _start, end in overlapping))
        )
    return merged


def pair_waves_to_qrs(
    p_runs: Sequence[tuple[int, int]],
    qrs_runs: Sequence[tuple[int, int] | None],
    t_runs: Sequence[tuple[int, int]],
    consensus: Sequence[tuple[int, int]] | None = None,
) -> list[tuple[tuple[int, int] | None, tuple[int, int] | None, tuple[int, int] | None]]:
    """Pair P and T to each consensus beat using that beat's RR gap.

    ``consensus`` is the global beat list. ``qrs_runs`` is that lead's merged
    QRS (``None`` when the lead has no run). P/T windows use the consensus
    anchors so a missing QRS on one lead does not renumber its neighbours.
    """
    anchors = list(consensus) if consensus is not None else [run for run in qrs_runs if run is not None]
    n_beats = len(anchors)
    lead_qrs = list(qrs_runs)
    if len(lead_qrs) < n_beats:
        lead_qrs.extend([None] * (n_beats - len(lead_qrs)))
    beats: list[tuple[tuple[int, int] | None, tuple[int, int] | None, tuple[int, int] | None]] = []
    for index, anchor in enumerate(anchors):
        prev_end = anchors[index - 1][1] if index else -1
        next_start = anchors[index + 1][0] if index + 1 < n_beats else None
        p_run = None
        for run in p_runs:
            if run[0] > prev_end and run[1] < anchor[0]:
                p_run = run
        t_run = None
        for run in t_runs:
            if run[0] > anchor[1] and (next_start is None or run[1] < next_start):
                t_run = run
                break
        qrs = lead_qrs[index] if index < len(lead_qrs) else None
        beats.append((p_run, qrs, t_run))
    return beats


def peak_from_baseline_deviation(signal: np.ndarray, start: int, end: int) -> int:
    """Sample of max |signal − local baseline| in ``[start, end]``.

    Local baseline is the mean of the two run endpoints (the samples already
    chosen as onset and offset). No extra window.
    """
    samples = np.asarray(signal, dtype=float).ravel()
    lo = max(0, int(start))
    hi = min(int(samples.size) - 1, int(end))
    if hi < lo:
        return lo
    segment = samples[lo : hi + 1]
    baseline = 0.5 * (float(segment[0]) + float(segment[-1]))
    return lo + int(np.argmax(np.abs(segment - baseline)))


def resample_to_hz(values: np.ndarray, src_fs: int, dest_fs: int) -> np.ndarray:
    """``resample_poly`` from ``src_fs`` to ``dest_fs``. Identity when rates match."""
    series = np.asarray(values, dtype=float).ravel()
    src = int(src_fs)
    dest = int(dest_fs)
    if src <= 0 or dest <= 0:
        raise ValueError(f"sampling rates must be positive, got src_fs={src_fs!r} dest_fs={dest_fs!r}")
    if src == dest:
        return series
    factor = gcd(src, dest)
    return np.asarray(resample_poly(series, dest // factor, src // factor), dtype=float).ravel()


def map_index_to_src(index: int, src_fs: int, dest_fs: int, src_len: int) -> int:
    """Map a ``dest_fs`` sample index back to ``[0, src_len)`` at ``src_fs``."""
    if src_len <= 1:
        return 0
    mapped = int(round(int(index) * int(src_fs) / float(int(dest_fs))))
    return min(max(mapped, 0), int(src_len) - 1)


def map_runs_to_src(
    runs: Iterable[tuple[int, int]],
    src_fs: int,
    dest_fs: int,
    src_len: int,
) -> list[tuple[int, int]]:
    mapped: list[tuple[int, int]] = []
    for start, end in runs:
        left = map_index_to_src(start, src_fs, dest_fs, src_len)
        right = map_index_to_src(end, src_fs, dest_fs, src_len)
        if right < left:
            left, right = right, left
        mapped.append((left, right))
    return mapped
