"""Whole-recording delineate + rule evaluation (no UI window).

The Graph Viewer caps analysis at 10 s so plots stay interactive. NeuroKit2
``ecg_delineate(..., method="dwt")`` has no documented maximum length: it
resamples the full lead to 2 kHz and runs a 9-scale à-trous filter, then
searches locally around each R peak. STAFF III records (minutes at 1000 Hz)
are therefore delineated in one call unless the caller sets a window.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from delineation.delineation_utils import IDelineator, Signal
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.beat_ir import DelineationIR, HeartbeatRecord, build_ir_from_heartbeat_records
from symptom_detection.ecg_features import compute_ecg_metrics
from symptom_detection.delineation_runtime import get_delineator as load_delineator


def signal_from_arrays(
    samples: np.ndarray,
    fs: int,
    channels: list[str],
    metadata: dict[str, Any] | None = None,
) -> Signal:
    """Build a ``Signal`` dict from a ``(n_leads, n_samples)`` array."""
    matrix = np.asarray(samples)
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D signal, got shape {matrix.shape}")
    if matrix.shape[0] == len(channels):
        leads = matrix
    elif matrix.shape[1] == len(channels):
        leads = matrix.T
    else:
        raise ValueError(f"Cannot map shape {matrix.shape} onto {len(channels)} channels")
    payload: Signal = {
        "sampling_rate": int(fs),
        "channels": {name: np.asarray(leads[i], dtype=float) for i, name in enumerate(channels)},
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    return payload


def slice_signal(signal: Signal, start: int, end: int) -> Signal:
    """Half-open ``[start, end)`` view of every lead."""
    start = max(0, int(start))
    payload: Signal = {
        "sampling_rate": int(signal["sampling_rate"]),
        "channels": {lead: np.asarray(values)[start:end] for lead, values in signal["channels"].items()},
    }
    meta = dict(signal.get("metadata") or {})
    prior = int(meta.get("window_start_sample") or 0)
    meta["window_start_sample"] = prior + start
    payload["metadata"] = meta
    return payload


def beat_in_sample_range(beat: HeartbeatRecord, start: int, end: int) -> bool:
    """True when the beat has an R peak (else any fiducial) in ``[start, end)``."""
    start_i, end_i = int(start), int(end)
    r_samples: list[int] = []
    other_in = False
    for feats in beat.leads.values():
        if not isinstance(feats, dict):
            continue
        if "R_peaks" in feats and feats["R_peaks"] is not None:
            try:
                r_samples.append(int(feats["R_peaks"]))
            except (TypeError, ValueError, OverflowError):
                pass
        for key, value in feats.items():
            if key == "R_peaks" or value is None:
                continue
            try:
                sample = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if start_i <= sample < end_i:
                other_in = True
    if r_samples:
        return any(start_i <= sample < end_i for sample in r_samples)
    return other_in


def filter_beats_to_sample_range(
    beats: Sequence[HeartbeatRecord],
    start: int,
    end: int,
) -> list[HeartbeatRecord]:
    """Keep beats in ``[start, end)`` and reindex ``beat_id`` from 0."""
    kept = [beat for beat in beats if beat_in_sample_range(beat, start, end)]
    return [
        beat.replace(beat_id=index)
        for index, beat in enumerate(kept)
    ]


def evaluate_recording(
    signal: Signal,
    *,
    detector: AnomalyDetector | None = None,
    graph_path: Path | str | None = None,
    delineator: IDelineator | None = None,
    include_trace: bool = True,
    requested_metrics: list[tuple[str, str]] | None = None,
    subject: dict[str, Any] | None = None,
    keep_sample_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Delineate one recording and run the knowledge-graph rules on it.

    Parameters
    ----------
    signal
        Full (or already-sliced) 12-lead ``Signal``.
    detector / graph_path
        Pass an existing ``AnomalyDetector`` or a GraphML path. One is required
        if you want rule output.
    delineator
        Defaults to the single OpenECG resolver. Evaluation jobs pass an
        explicit delineator instance when they already built one.
    include_trace
        Forwarded to ``evaluate_rules``. Traces carry per-beat indexes so STAFF
        evaluation can score *when* a rule fired, not only whether it fired
        anywhere in the file (``evaluate_rules`` uses ``np.any`` on arrays).
    requested_metrics
        Optional ``[(lead, metric_name), ...]`` passed to ``compute_ecg_metrics``.
    keep_sample_range
        Optional half-open ``[start, end)`` in **signal** coordinates. After
        delineation, beats outside this range are dropped before rules run.
        ``None`` keeps every beat (default, existing callers unchanged).

    Returns
    -------
    dict with ``cleaned``, ``beats``, ``ir``, ``rules``, ``metrics``.

    ``rules`` is the ``evaluate_rules`` result. Diagnosis inputs are decided
    there, in dependency order. An undecided diagnosis is missing, not false.
    """
    from symptom_detection.delineation_cache import delineation_is_non_evaluable

    engine = delineator if delineator is not None else load_delineator(None)[0]
    cleaned, beats = engine.delineate(signal)
    if keep_sample_range is not None:
        beats = filter_beats_to_sample_range(beats, int(keep_sample_range[0]), int(keep_sample_range[1]))
    n_samples = max((int(np.asarray(v).shape[0]) for v in signal["channels"].values()), default=1)
    meta = cleaned.get("metadata") if isinstance(cleaned, dict) else {}
    delineation_status = str((meta or {}).get("delineation_status") or "")
    ir: DelineationIR = build_ir_from_heartbeat_records(
        beats,
        fs=int(signal["sampling_rate"]),
        lead_names=list(signal["channels"].keys()),
        signal_length=n_samples,
        delineation_status=delineation_status or None,
    )
    if delineation_is_non_evaluable(delineation_status):
        return {
            "cleaned": cleaned,
            "beats": beats,
            "ir": ir,
            "rules": None,
            "metrics": None,
            "delineation_status": delineation_status,
            "not_evaluable": True,
        }

    if detector is None and graph_path is not None:
        detector = AnomalyDetector.from_graphml(Path(graph_path))

    rules: dict[str, Any] | None = None
    if detector is not None:
        cleaned_arrays = {lead: np.asarray(values) for lead, values in cleaned["channels"].items()}
        rules = detector.evaluate_rules(
            ecg_signals=cleaned_arrays,
            fs=int(signal["sampling_rate"]),
            delineations=ir,
            include_trace=include_trace,
            subject=subject,
        )

    metrics = None
    if requested_metrics:
        metrics = compute_ecg_metrics(cleaned, beats, requested_metrics)

    return {
        "cleaned": cleaned,
        "beats": beats,
        "ir": ir,
        "rules": rules,
        "metrics": metrics,
    }
