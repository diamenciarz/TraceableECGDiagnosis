"""Canonical beats stored on an es2 delineation artifact.

Rules and seed read this selection. They do not read the mutable delineation
cache to discover which fiducials were chosen.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from symptom_detection.beat_ir import (
    BEAT_POLICY,
    BeatBoundary,
    DelineationIR,
    HeartbeatRecord,
    missing_fiducials,
)
from symptom_detection.delineation_cache import SignalDelineationCache, beat_r_peak_sample


def canonical_beat(
    beat: HeartbeatRecord,
    *,
    produced_fiducials: Sequence[str] | None = None,
    lead_status: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    leads: dict[str, dict[str, int]] = {}
    for lead, feats in (beat.leads or {}).items():
        samples: dict[str, int] = {}
        for key, value in dict(feats or {}).items():
            try:
                samples[str(key)] = int(value)
            except (TypeError, ValueError):
                continue
        if samples:
            leads[str(lead)] = samples
    row: dict[str, Any] = {
        "beat_id": int(beat.beat_id),
        "start": int(beat.boundary.start),
        "end": int(beat.boundary.end),
        "leads": leads,
        "baseline_fallback": str(beat.baseline_fallback or ""),
        "anchor": None if beat.anchor is None else int(beat.anchor),
    }
    if produced_fiducials is not None:
        status = {str(lead): str(value) for lead, value in dict(lead_status or {}).items()}
        ir = DelineationIR(
            beats=[beat],
            lead_names=list(status or leads),
            fs=1,
            signal_length=max(int(beat.boundary.end), 1),
            produced_fiducials=tuple(str(key) for key in produced_fiducials),
            lead_status=status,
            beat_policy=BEAT_POLICY,
        )
        missing: dict[str, list[str]] = {}
        leads_to_report = set(leads)
        leads_to_report.update(lead for lead, value in status.items() if value == "delineated")
        for lead in leads_to_report:
            if status.get(lead) == "failed":
                continue
            if status and status.get(lead) not in {None, "", "delineated"}:
                continue
            if status and lead not in status:
                continue
            if not status:
                # No lead status was supplied, so a missing list would be a guess.
                continue
            missing[lead] = missing_fiducials(ir, beat, lead)
        row["missing"] = missing
    return row


def beat_from_canonical(row: Mapping[str, Any]) -> HeartbeatRecord:
    leads = {
        str(lead): {str(key): int(value) for key, value in dict(feats or {}).items()}
        for lead, feats in dict(row.get("leads") or {}).items()
        if isinstance(feats, Mapping)
    }
    raw_anchor = row.get("anchor", None)
    anchor = None if raw_anchor is None else int(raw_anchor)
    return HeartbeatRecord(
        beat_id=int(row.get("beat_id") or 0),
        boundary=BeatBoundary(int(row.get("start") or 0), int(row.get("end") or 0)),
        leads=leads,
        baseline_fallback=str(row.get("baseline_fallback") or ""),
        anchor=anchor,
    )


def has_selection(artifact: Mapping[str, Any] | None) -> bool:
    return isinstance(artifact, Mapping) and isinstance(artifact.get("beats"), list)


def cache_from_selection(artifact: Mapping[str, Any]) -> SignalDelineationCache:
    """A transient cache built only from the selected artifact."""
    cache = SignalDelineationCache()
    cache.beats = [
        beat_from_canonical(row)
        for row in artifact.get("beats") or []
        if isinstance(row, Mapping)
    ]
    coverage: list[tuple[int, int]] = []
    for pair in artifact.get("coverage") or []:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            coverage.append((int(pair[0]), int(pair[1])))
    cache.covered_ranges = coverage
    # The artifact already carries the delineator identity (output.delineator_identity.digest);
    # the sample count is the end of the covered range. source_mtime stays 0.0: the content is
    # pinned by waveform_digest, not by a file mtime.
    identity = artifact.get("delineator_identity")
    if isinstance(identity, Mapping):
        cache.identity_digest = str(identity.get("digest") or "")
    cache.n_samples = max((end for _start, end in coverage), default=0)
    cache.used_strategy = str(artifact.get("strategy") or "")
    produced = artifact.get("produced_fiducials")
    if isinstance(produced, (list, tuple)):
        cache.produced_fiducials = tuple(str(key) for key in produced)
    status_map = artifact.get("lead_status")
    if isinstance(status_map, Mapping):
        cache.lead_status = {str(lead): str(value) for lead, value in status_map.items()}
    policy = str(artifact.get("beat_policy") or "").strip()
    if policy:
        cache.beat_policy = policy
    status = str(artifact.get("delineation_status") or "").strip()
    if status:
        cache.delineation_status = status
    ranges = artifact.get("no_qrs_ranges")
    restored: list[tuple[int, int]] = []
    if isinstance(ranges, list):
        for pair in ranges:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                restored.append((int(pair[0]), int(pair[1])))
    elif status == "no_qrs":
        restored = list(coverage)
    cache.no_qrs_ranges = restored
    return cache


def selection_artifact(
    beats: Sequence[HeartbeatRecord],
    *,
    produced_fiducials: Sequence[str],
    lead_status: Mapping[str, str],
    beat_policy: str = BEAT_POLICY,
    delineation_status: str = "",
    coverage: Sequence[Sequence[int]] | None = None,
    no_qrs_ranges: Sequence[Sequence[int]] | None = None,
    strategy: str = "",
) -> dict[str, Any]:
    """es2 delineation artifact: anchors, missing keys, and the beat policy."""
    return {
        "beats": [
            canonical_beat(
                beat,
                produced_fiducials=produced_fiducials,
                lead_status=lead_status,
            )
            for beat in beats
        ],
        "produced_fiducials": [str(key) for key in produced_fiducials],
        "lead_status": {str(lead): str(value) for lead, value in lead_status.items()},
        "beat_policy": str(beat_policy or ""),
        "delineation_status": str(delineation_status or ""),
        "coverage": [list(pair) for pair in (coverage or [])],
        "no_qrs_ranges": [list(pair) for pair in (no_qrs_ranges or [])],
        "strategy": str(strategy or ""),
    }


def artifact_from_cache(cache: SignalDelineationCache) -> dict[str, Any]:
    """Build the es2 artifact from the cache the rule path already holds."""
    return selection_artifact(
        cache.beats,
        produced_fiducials=cache.produced_fiducials,
        lead_status=cache.lead_status,
        beat_policy=cache.beat_policy or BEAT_POLICY,
        delineation_status=cache.delineation_status,
        coverage=cache.covered_ranges,
        no_qrs_ranges=cache.no_qrs_ranges,
        strategy=cache.used_strategy,
    )


def window_beats_from_selection(
    artifact: Mapping[str, Any],
    start: int,
    end: int,
) -> list[HeartbeatRecord]:
    return cache_from_selection(artifact).select_window_beats(int(start), int(end))


def r_peaks_from_selection(artifact: Mapping[str, Any]) -> list[int]:
    peaks: list[int] = []
    for beat in cache_from_selection(artifact).beats:
        peak = beat_r_peak_sample(beat)
        if peak is not None:
            peaks.append(int(peak))
    return peaks
