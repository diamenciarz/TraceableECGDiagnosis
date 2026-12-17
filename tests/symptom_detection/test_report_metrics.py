"""Frontal QRS axis and rhythm inputs from synthetic fiducials (STA-356)."""

from __future__ import annotations

import numpy as np

from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.report_metrics import (
    IRREGULAR_WITH_P_LABEL,
    SINUS_RHYTHM_LABEL,
    frontal_qrs_axis_degrees,
    rhythm_inputs,
)


FS = 500
BEAT_LEN = 500
QRS_ONSET = 180
QRS_OFFSET = 220
R_PEAK = 200
P_ONSET = 80
T_OFFSET = 380
N_BEATS = 4


def _fiducials(shift: int, *, with_p: bool = True) -> dict[str, int]:
    feats = {
        "R_onsets": QRS_ONSET + shift,
        "R_peaks": R_PEAK + shift,
        "R_offsets": QRS_OFFSET + shift,
        "T_offsets": T_OFFSET + shift,
    }
    if with_p:
        feats["P_onsets"] = P_ONSET + shift
        feats["P_peaks"] = P_ONSET + 20 + shift
    return feats


def _beats(*, with_p: bool = True) -> list[HeartbeatRecord]:
    beats: list[HeartbeatRecord] = []
    for index in range(N_BEATS):
        shift = index * BEAT_LEN
        feats = _fiducials(shift, with_p=with_p)
        beats.append(
            HeartbeatRecord(
                beat_id=index,
                boundary=BeatBoundary(shift, shift + BEAT_LEN),
                leads={"I": dict(feats), "II": dict(feats), "aVF": dict(feats)},
            )
        )
    return beats


def _signal(*, i_sign: float, avf_sign: float) -> dict:
    n = N_BEATS * BEAT_LEN
    lead_i = np.zeros(n, dtype=float)
    lead_avf = np.zeros(n, dtype=float)
    lead_ii = np.zeros(n, dtype=float)
    for index in range(N_BEATS):
        shift = index * BEAT_LEN
        start = QRS_ONSET + shift
        stop = QRS_OFFSET + shift + 1
        lead_i[start:stop] = i_sign
        lead_avf[start:stop] = avf_sign
        lead_ii[start:stop] = 1.0
    return {
        "sampling_rate": FS,
        "channels": {"I": lead_i, "II": lead_ii, "aVF": lead_avf},
    }


def test_frontal_axis_normal_quadrant_from_equal_positive_i_and_avf():
    axis = frontal_qrs_axis_degrees(_signal(i_sign=1.0, avf_sign=1.0), _beats())
    assert axis is not None
    assert abs(axis - 45.0) < 1e-6


def test_frontal_axis_left_from_positive_i_and_negative_avf():
    axis = frontal_qrs_axis_degrees(_signal(i_sign=1.0, avf_sign=-1.0), _beats())
    assert axis is not None
    assert abs(axis - (-45.0)) < 1e-6


def test_rhythm_regular_with_p_before_each_qrs_is_sinus():
    payload = rhythm_inputs(_beats(with_p=True), FS)
    assert payload is not None
    assert payload["label"] == SINUS_RHYTHM_LABEL
    assert payload["p_before_each_qrs"] is True
    assert payload["rr_regular"] is True
    assert payload["lead"] == "II"


def test_rhythm_irregular_when_rr_span_exceeds_cited_limit():
    beats = _beats(with_p=True)
    late = dict(beats[-1].leads["II"])
    late["R_peaks"] = late["R_peaks"] + 200
    late["R_onsets"] = late["R_onsets"] + 200
    late["R_offsets"] = late["R_offsets"] + 200
    beats[-1].leads["II"] = late
    beats[-1].leads["I"] = dict(late)
    beats[-1].leads["aVF"] = dict(late)
    payload = rhythm_inputs(beats, FS)
    assert payload is not None
    assert payload["rr_regular"] is False
    assert payload["p_before_each_qrs"] is True
    assert payload["label"] == IRREGULAR_WITH_P_LABEL
