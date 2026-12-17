"""Report-only frontal QRS axis and basic rhythm inputs.

These helpers read existing fiducials. They are not registered in
``NUMERICAL_METRICS`` / ``VECTOR_METRICS`` and are not rule inputs.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from delineation.delineation_utils import Signal, get_features_from_heartbeats
from symptom_detection.beat_ir import (
    HeartbeatRecord,
    consecutive_r_peak_pairs,
    is_finite_fiducial,
    lead_has_features,
)

# Preferred rhythm strip: Kligfield et al. Circulation 2007;115:1306-1324
# (AHA/ACCF/HRS Part I), measurement of rhythm from a continuous lead-II
# recording when one lead is used for cycle length.
RHYTHM_LEAD = "II"

# Leads I (0°) and aVF (+90°) are the quadrant pair on the hexaxial frame
# used for the mean frontal QRS axis (Kligfield et al. Circulation
# 2007;115:1306-1324, mean frontal-plane QRS axis from net limb-lead
# amplitudes; lead angles as in the Einthoven–Goldberger hexaxial system).
AXIS_LEAD_I = "I"
AXIS_LEAD_AVF = "aVF"

# Sinus arrhythmia / irregularity: Mason et al. J Am Coll Cardiol.
# 2007;49:1128-1135 (AHA/ACCF/HRS Part II) names sinus arrhythmia
# (statement 23). The conventional pairing used with that statement is a
# PP/RR range greater than 0.12 s or 10% of the mean cycle (Kligfield et al.
# Circulation 2007;115:1306-1324 for PP/RR measurement; Surawicz B,
# Knilans TK. Chou's Electrocardiography in Clinical Practice. 6th ed.
# Saunders; 2008).
RR_VARIATION_LIMIT_MS = 120.0
RR_VARIATION_LIMIT_FRACTION = 0.10

SINUS_RHYTHM_LABEL = "sinus rhythm"
IRREGULAR_WITH_P_LABEL = "irregular with P before each QRS"
REGULAR_WITHOUT_P_LABEL = "regular without P before QRS"
IRREGULAR_WITHOUT_P_LABEL = "irregular without P before QRS"
MIXED_P_LABEL = "P not before every QRS"


def _finite_sample(value: Any) -> int | None:
    if not is_finite_fiducial(value):
        return None
    return int(round(float(value)))


def _channel(signal: Mapping[str, Any], lead: str) -> np.ndarray | None:
    channels = signal.get("channels") if isinstance(signal, Mapping) else None
    if not isinstance(channels, Mapping):
        return None
    raw = channels.get(lead)
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=float).ravel()
    return arr if arr.size else None


def net_qrs_amplitude(channel: np.ndarray, onset: int, offset: int) -> float | None:
    """Algebraic sum of samples from QRS onset through offset (net area)."""
    start = int(onset)
    stop = int(offset)
    if stop < start:
        return None
    n = int(channel.size)
    if start < 0 or stop >= n:
        return None
    segment = np.asarray(channel[start : stop + 1], dtype=float)
    if segment.size == 0:
        return None
    return float(np.sum(segment))


def frontal_qrs_axis_degrees(
    signal: Signal | Mapping[str, Any],
    heartbeats: Sequence[HeartbeatRecord],
) -> float | None:
    """Mean frontal QRS axis in degrees from net QRS amplitude in I and aVF.

    θ = atan2(net_aVF, net_I), the arctangent form of the I/aVF quadrant
    method (Kligfield et al. Circulation 2007;115:1306-1324).
    """
    lead_i = _channel(signal, AXIS_LEAD_I)
    lead_avf = _channel(signal, AXIS_LEAD_AVF)
    if lead_i is None or lead_avf is None:
        return None
    features, _beat_ids = get_features_from_heartbeats(
        list(heartbeats),
        [
            (AXIS_LEAD_I, "R_onsets"),
            (AXIS_LEAD_I, "R_offsets"),
            (AXIS_LEAD_AVF, "R_onsets"),
            (AXIS_LEAD_AVF, "R_offsets"),
        ],
    )
    onsets_i = features.get(AXIS_LEAD_I, {}).get("R_onsets") or []
    offsets_i = features.get(AXIS_LEAD_I, {}).get("R_offsets") or []
    onsets_avf = features.get(AXIS_LEAD_AVF, {}).get("R_onsets") or []
    offsets_avf = features.get(AXIS_LEAD_AVF, {}).get("R_offsets") or []
    nets_i: list[float] = []
    nets_avf: list[float] = []
    for onset_i, offset_i, onset_avf, offset_avf in zip(
        onsets_i, offsets_i, onsets_avf, offsets_avf, strict=False
    ):
        net_i = net_qrs_amplitude(lead_i, int(onset_i), int(offset_i))
        net_avf = net_qrs_amplitude(lead_avf, int(onset_avf), int(offset_avf))
        if net_i is None or net_avf is None:
            continue
        nets_i.append(net_i)
        nets_avf.append(net_avf)
    if not nets_i:
        return None
    mean_i = float(np.mean(np.asarray(nets_i, dtype=float)))
    mean_avf = float(np.mean(np.asarray(nets_avf, dtype=float)))
    if mean_i == 0.0 and mean_avf == 0.0:
        return None
    return float(np.degrees(np.arctan2(mean_avf, mean_i)))


def p_precedes_qrs(heartbeat: HeartbeatRecord, lead: str) -> bool | None:
    """Whether a P fiducial on ``lead`` precedes that beat's QRS.

    Sinus rhythm requires a P wave before each QRS (Mason et al. J Am Coll
    Cardiol. 2007;49:1128-1135, statement 20). Same-beat P_onset/P_peak
    before R_onset/R_peak is the fiducial form of that requirement
    (Kligfield et al. Circulation 2007;115:1306-1324, PR measured from P
    onset to QRS onset).
    """
    feats = heartbeat.leads.get(lead) or {}
    r = _finite_sample(feats.get("R_onsets"))
    if r is None:
        r = _finite_sample(feats.get("R_peaks"))
    if r is None:
        return None
    p = _finite_sample(feats.get("P_onsets"))
    if p is None:
        p = _finite_sample(feats.get("P_peaks"))
    if p is None:
        return False
    return p < r


def rhythm_lead(heartbeats: Sequence[HeartbeatRecord]) -> str | None:
    """Lead II when it has R peaks; otherwise the first lead that does."""
    beats = list(heartbeats)
    if any(lead_has_features(beat, RHYTHM_LEAD, ("R_peaks",)) for beat in beats):
        return RHYTHM_LEAD
    for beat in beats:
        for lead, feats in beat.leads.items():
            if "R_peaks" in feats and is_finite_fiducial(feats.get("R_peaks")):
                return str(lead)
    return None


def rr_intervals_ms(
    heartbeats: Sequence[HeartbeatRecord],
    sampling_rate: float,
    lead: str,
) -> list[float]:
    fs = float(sampling_rate)
    if fs <= 0:
        return []
    pairs = consecutive_r_peak_pairs(list(heartbeats), lead=lead)
    return [(float(r1) - float(r0)) / fs * 1000.0 for _beat_id, r0, r1 in pairs]


def rr_is_regular(rr_ms: Sequence[float]) -> bool | None:
    """True when the RR range is ≤ 120 ms and ≤ 10% of the mean RR.

    Thresholds: Mason et al. 2007 statement 23 with the conventional
    0.12 s / 10% cycle-length pairing (see module constants).
    """
    values = [float(item) for item in rr_ms if np.isfinite(item)]
    if not values:
        return None
    mean_rr = float(np.mean(np.asarray(values, dtype=float)))
    if mean_rr <= 0:
        return None
    span = float(max(values) - min(values))
    return span <= RR_VARIATION_LIMIT_MS and (span / mean_rr) <= RR_VARIATION_LIMIT_FRACTION


def classify_rhythm_label(*, p_before_each_qrs: bool, rr_regular: bool, mixed_p: bool) -> str:
    if mixed_p:
        return MIXED_P_LABEL
    if p_before_each_qrs and rr_regular:
        return SINUS_RHYTHM_LABEL
    if p_before_each_qrs:
        return IRREGULAR_WITH_P_LABEL
    if rr_regular:
        return REGULAR_WITHOUT_P_LABEL
    return IRREGULAR_WITHOUT_P_LABEL


def rhythm_inputs(
    heartbeats: Sequence[HeartbeatRecord],
    sampling_rate: float,
    lead: str | None = None,
) -> dict[str, Any] | None:
    """P-before-each-QRS and RR regularity on the rhythm lead."""
    beats = list(heartbeats)
    chosen = lead or rhythm_lead(beats)
    if chosen is None:
        return None
    flags = [p_precedes_qrs(beat, chosen) for beat in beats]
    present = [flag for flag in flags if flag is not None]
    if not present:
        return None
    rr_ms = rr_intervals_ms(beats, sampling_rate, chosen)
    regular = rr_is_regular(rr_ms)
    if regular is None:
        return None
    p_before_each = all(present)
    mixed_p = any(present) and not p_before_each
    label = classify_rhythm_label(
        p_before_each_qrs=p_before_each,
        rr_regular=regular,
        mixed_p=mixed_p,
    )
    return {
        "lead": chosen,
        "label": label,
        "p_before_each_qrs": p_before_each,
        "rr_regular": regular,
        "mixed_p": mixed_p,
        "n": len(present),
        "rr_ms": rr_ms,
    }
