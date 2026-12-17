"""STA-359: shared per-beat fiducial order check."""

from __future__ import annotations

from ecgpipeline.content_hash import LOADING_NONE
import copy
import json
import math

import numpy as np
import pytest

from delineation.fiducial_order import (
    apply_fiducial_order_check,
    format_violation_counts,
    violating_fiducials,
)
from delineation.signal_utils import load_npy_with_metadata
from ecgpipeline.content_hash import (
    DELINEATION_KEY_PREFIX,
    FIDUCIAL_ORDER_VERSION,
    delineation_key_hash,
    short_digest,
)
from ecgpipeline.paths import UPLOADED_LABEL_FILENAME, UPLOADED_SIGNAL_FILENAME
from tests.dataset_paths import committed_record_dir, missing_record_reason, record_signal_id
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord, flatten_delineation_ir
from symptom_detection.ecg_features import metric_ST_deviation_J_point
from symptom_detection.evaluate_recording import signal_from_arrays

INFERIOR = ("II", "III", "aVF")


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _beat(beat_id: int, leads: dict[str, dict[str, float | int]]) -> HeartbeatRecord:
    return HeartbeatRecord(
        beat_id=beat_id,
        boundary=BeatBoundary(0, 1000),
        leads={lead: dict(feats) for lead, feats in leads.items()},
    )


def _clean_lead(*, shift: int = 0) -> dict[str, int]:
    return {
        "P_onsets": 100 + shift,
        "P_peaks": 120 + shift,
        "P_offsets": 140 + shift,
        "R_onsets": 180 + shift,
        "R_peaks": 200 + shift,
        "R_offsets": 230 + shift,
        "T_onsets": 260 + shift,
        "T_peaks": 280 + shift,
        "T_offsets": 400 + shift,
        "Q_peaks": 190 + shift,
        "S_peaks": 220 + shift,
    }


def _nan_names(feats: dict[str, float | int]) -> set[str]:
    return {name for name, value in feats.items() if not _finite(value)}


@pytest.mark.parametrize(
    "broken, expected_nan",
    [
        ({"P_onsets": 130}, {"P_onsets", "P_peaks"}),
        ({"P_peaks": 150}, {"P_peaks", "P_offsets"}),
        ({"P_offsets": 190}, {"P_offsets", "R_onsets"}),
        ({"R_onsets": 200}, {"R_onsets", "R_peaks"}),
        ({"R_offsets": 200}, {"R_peaks", "R_offsets"}),
        ({"R_offsets": 270}, {"R_offsets", "T_onsets"}),
        ({"T_onsets": 290}, {"T_onsets", "T_peaks"}),
        ({"T_peaks": 410}, {"T_peaks", "T_offsets"}),
    ],
    ids=[
        "p_onset_after_p_peak",
        "p_peak_after_p_offset",
        "p_offset_after_qrs_onset",
        "qrs_onset_not_before_r",
        "r_not_before_qrs_offset",
        "qrs_offset_after_t_onset",
        "t_onset_after_t_peak",
        "t_peak_after_t_offset",
    ],
)
def test_each_order_violation_nulls_only_involved_fiducials(broken, expected_nan):
    clean = _clean_lead()
    dirty = _clean_lead()
    dirty.update(broken)
    beats = [
        _beat(0, {"II": dirty, "V1": _clean_lead()}),
        _beat(1, {"II": _clean_lead(shift=400), "V1": _clean_lead(shift=400)}),
    ]
    before_other = copy.deepcopy(beats[0].leads["V1"])
    before_next = copy.deepcopy(beats[1].leads["II"])

    counts = apply_fiducial_order_check(beats)

    assert _nan_names(beats[0].leads["II"]) == expected_nan
    for name, value in dirty.items():
        if name in expected_nan:
            assert not _finite(beats[0].leads["II"][name])
        else:
            assert beats[0].leads["II"][name] == value
    assert beats[0].leads["V1"] == before_other
    assert beats[1].leads["II"] == before_next
    assert counts["II"] >= 1
    assert "V1" not in counts


def test_clean_beats_are_untouched():
    original = _clean_lead()
    beats = [_beat(0, {"II": dict(original)})]
    counts = apply_fiducial_order_check(beats)
    assert counts == {}
    assert beats[0].leads["II"] == original


def test_j_point_at_or_after_next_r_is_nulled_only():
    first = _clean_lead()
    first["R_offsets"] = 600
    first["T_onsets"] = 620
    first["T_peaks"] = 640
    first["T_offsets"] = 680
    second = _clean_lead(shift=400)
    beats = [_beat(0, {"II": first}), _beat(1, {"II": second})]

    counts = apply_fiducial_order_check(beats)

    assert not _finite(beats[0].leads["II"]["R_offsets"])
    assert beats[0].leads["II"]["R_peaks"] == 200
    assert beats[0].leads["II"]["T_onsets"] == 620
    assert beats[1].leads["II"] == second
    assert counts["II"] >= 1


def test_wide_qrs_in_order_is_kept():
    """A long but ordered QRS is not a violation; there is no duration ceiling."""
    wide = _clean_lead()
    wide.pop("R_onsets")
    wide["R_offsets"] = 200 + 119
    wide["T_onsets"] = 200 + 121
    wide["T_peaks"] = 200 + 140
    wide["T_offsets"] = 200 + 200
    beats = [_beat(0, {"II": dict(wide)})]
    assert apply_fiducial_order_check(beats) == {}
    assert beats[0].leads["II"] == wide


def test_missing_next_r_skips_rr_limit():
    first = _clean_lead()
    first["R_offsets"] = 600
    first["T_onsets"] = 620
    first["T_peaks"] = 640
    first["T_offsets"] = 680
    beats = [_beat(0, {"II": first})]
    involved, events = violating_fiducials(first, next_r=None)
    assert "R_offsets" not in involved
    assert events == 0
    assert apply_fiducial_order_check(beats) == {}
    assert beats[0].leads["II"]["R_offsets"] == 600


def test_format_violation_counts_is_counts_only():
    assert format_violation_counts({}) == "none"
    assert format_violation_counts({"III": 2, "II": 5}) == "II=5 III=2"


def test_flatten_skips_nan_fiducials():
    from symptom_detection.beat_ir import DelineationIR

    beat = _beat(0, {"II": {"R_peaks": 200, "R_offsets": float("nan"), "T_onsets": 260}})
    ir = DelineationIR(beats=[beat], lead_names=["II"], fs=500, signal_length=1000)
    flat = flatten_delineation_ir(ir)
    assert flat["II"]["R_peaks"] == [200]
    assert "R_offsets" not in flat["II"]
    assert flat["II"]["T_onsets"] == [260]


def test_delineation_key_changes_with_fiducial_order_version():
    current = delineation_key_hash("sh1:abc", "NeurokitDwt", loading=LOADING_NONE)
    legacy = short_digest(
        {"signal_content": "sh1:abc", "strategy": "NeurokitDwt"},
        DELINEATION_KEY_PREFIX,
    )
    assert FIDUCIAL_ORDER_VERSION == "3"
    assert current != legacy
    assert current == delineation_key_hash("sh1:abc", "NeurokitDwt", loading=LOADING_NONE)


def test_shared_delineate_path_applies_order_check():
    from delineation.delineation_models.neurokit_base import NeuroKitDelineator

    signal = {"sampling_rate": 500, "channels": {"II": np.zeros(500)}}
    features = {
        "II": {
            "P_onsets": np.array([100.0]),
            "P_peaks": np.array([120.0]),
            "P_offsets": np.array([190.0]),
            "Q_peaks": np.array([185.0]),
            "R_onsets": np.array([180.0]),
            "R_peaks": np.array([200.0]),
            "R_offsets": np.array([230.0]),
            "S_peaks": np.array([220.0]),
            "T_onsets": np.array([260.0]),
            "T_peaks": np.array([280.0]),
            "T_offsets": np.array([400.0]),
        }
    }
    delineator = NeuroKitDelineator()
    delineator.get_ecg_parameters = lambda _signal: (signal, features, set())
    cleaned, beats = delineator.delineate(signal)
    assert len(beats) == 1
    lead = beats[0].leads["II"]
    assert not _finite(lead["P_offsets"])
    assert not _finite(lead["R_onsets"])
    assert lead["R_peaks"] == 200
    assert lead["Q_peaks"] == 185
    assert cleaned["metadata"]["fiducial_order_violations"]["II"] >= 1


def test_synthetic_late_inferior_j_is_not_used_for_st():
    """LUDB-33-shaped artefact: inferior J near R+260 ms sits on the T wave."""
    fs = 500
    r_peak = 200
    late_j = r_peak + int(round(0.260 * fs))
    t_onset = r_peak + int(round(0.180 * fs))
    channel = np.zeros(800)
    channel[140] = 0.05
    channel[180] = 0.02
    channel[late_j] = 0.35
    signal = {"sampling_rate": fs, "channels": {lead: channel.copy() for lead in INFERIOR}}
    dirty = {
        "P_offsets": 140,
        "R_onsets": 180,
        "R_peaks": r_peak,
        "R_offsets": late_j,
        "T_onsets": t_onset,
        "T_peaks": t_onset + 20,
        "T_offsets": t_onset + 80,
    }
    beats = [_beat(0, {lead: dict(dirty) for lead in INFERIOR})]

    apply_fiducial_order_check(beats)

    for lead in INFERIOR:
        feats = beats[0].leads[lead]
        assert not _finite(feats["R_offsets"])
        assert feats["R_peaks"] == r_peak
        values, _indexes, _names, beat_ids = metric_ST_deviation_J_point(signal, beats, lead)
        assert list(beat_ids) == []
        assert len(values) == 0


def _load_ludb_33():
    folder = committed_record_dir("ludb", "33")
    if folder is None:
        pytest.skip(missing_record_reason("ludb", "33"))
    npy = folder / UPLOADED_SIGNAL_FILENAME
    label_path = folder / UPLOADED_LABEL_FILENAME
    matrix, sampling_rate, names = load_npy_with_metadata(npy)
    label = json.loads(label_path.read_text(encoding="utf-8"))
    signal = signal_from_arrays(
        matrix,
        sampling_rate,
        names,
        metadata={
            "dataset": "ludb",
            "record_id": "33",
            "signal_id": record_signal_id(folder, "ludb", "33"),
            "window_start_sample": 0,
            "source_path": str(npy),
        },
    )
    return signal, label, sampling_rate


def test_ludb_33_remaining_inferior_j_points_obey_order():
    signal, _label, _fs = _load_ludb_33()
    from delineation.delineation_models.NeurokitDwt import NeuroKitDwtDelineator

    cleaned, beats = NeuroKitDwtDelineator().delineate(signal)
    assert cleaned["metadata"]["fiducial_order_violations"]

    for lead in INFERIOR:
        for index, beat in enumerate(beats):
            feats = beat.leads.get(lead) or {}
            r_peak = feats.get("R_peaks")
            j_point = feats.get("R_offsets")
            t_onset = feats.get("T_onsets")
            if _finite(r_peak) and _finite(j_point):
                assert int(j_point) > int(r_peak)
            if _finite(j_point) and _finite(t_onset):
                assert int(j_point) <= int(t_onset)
            if index + 1 < len(beats) and _finite(j_point):
                next_r = (beats[index + 1].leads.get(lead) or {}).get("R_peaks")
                if _finite(next_r):
                    assert int(j_point) < int(next_r)
        _values, _indexes, _names, beat_ids = metric_ST_deviation_J_point(signal, beats, lead)
        for beat_id in beat_ids:
            beat = next(item for item in beats if item.beat_id == beat_id)
            feats = beat.leads[lead]
            assert _finite(feats.get("R_offsets"))
