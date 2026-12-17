import numpy as np

from delineation.delineation_utils import Signal, get_features_from_heartbeats
from symptom_detection.beat_ir import (
    BeatBoundary,
    HeartbeatRecord,
    build_delineation_ir,
    flatten_delineation_ir,
)
from symptom_detection.ecg_features import (
    compute_ecg_metrics,
    metric_P_amplitude,
    metric_PR_interval,
    metric_QRS_duration,
    metric_QT_interval,
    metric_QTc_Bazett,
    metric_QTc_Fridericia,
    metric_ST_deviation_J_point,
    metric_T_amplitude,
)


def test_boundaries_follow_qrs_anchors_not_tp_midpoints():
    """Three R peaks become three beats. The cut is the R midpoint, not the T–P midpoint.

    The old T–P cut between ~101 and ~119 sat near 110. The QRS cut between the
    median anchors 51 and 249 is 150. The stored end is OpenECG's inclusive end,
    so the last beat ends at 599 for a 600-sample record, not at 600.
    """
    delineations = {
        "II": {
            "T_offsets": np.array([100.0, 300.0]),
            "P_onsets": np.array([120.0, 320.0, 520.0]),
            "R_peaks": np.array([50.0, 250.0, 450.0]),
        },
        "V5": {
            "T_offsets": np.array([102.0, 298.0]),
            "P_onsets": np.array([118.0, 322.0, 518.0]),
            "R_peaks": np.array([52.0, 248.0, 452.0]),
        },
    }
    ir = build_delineation_ir(delineations, fs=500, signal_length=600, lead_names=["II", "V5"])
    assert len(ir.beats) == 3
    assert [beat.anchor for beat in ir.beats] == [51, 249, 451]
    assert [(beat.boundary.start, beat.boundary.end) for beat in ir.beats] == [
        (0, 150),
        (150, 350),
        (350, 599),
    ]


def test_build_ir_drops_nans_and_groups_by_beat():
    delineations = {
        "II": {
            "P_peaks": np.array([np.nan, 180.0, np.nan, 380.0]),
            "R_peaks": np.array([200.0, 400.0]),
            "T_offsets": np.array([240.0, 440.0]),
            "P_onsets": np.array([160.0, 360.0]),
            "mean_RR": 200.0,
        }
    }
    ir = build_delineation_ir(delineations, fs=500, signal_length=500, lead_names=["II"])
    assert ir.per_lead_mean_rr["II"] == 200.0
    # Only finite P peaks appear
    p_samples = []
    for beat in ir.beats:
        if "P_peaks" in beat.leads.get("II", {}):
            p_samples.append(beat.leads["II"]["P_peaks"])
    assert p_samples == [180, 380] or set(p_samples) == {180, 380}


def test_flatten_ir_finite_only():
    delineations = {
        "II": {
            "R_peaks": np.array([10.0, np.nan, 30.0]),
            "T_offsets": np.array([15.0, 35.0]),
            "P_onsets": np.array([5.0, 25.0]),
        }
    }
    ir = build_delineation_ir(delineations, fs=250, signal_length=50, lead_names=["II"])
    flat = flatten_delineation_ir(ir)
    assert all(isinstance(v, int) for v in flat["II"].get("R_peaks", []))
    assert np.nan not in flat["II"].get("R_peaks", [])


def test_p_amplitude_skips_missing_and_returns_empty_not_nan_placeholder():
    ecg = np.zeros(500)
    ecg[180] = 0.25
    ecg[380] = 0.3
    signal: Signal = {"sampling_rate": 500, "channels": {"II": ecg}}
    delineations = {
        "II": {
            "P_peaks": np.array([np.nan, 180.0, np.nan, 380.0]),
            "R_peaks": np.array([200.0, 400.0]),
            "T_offsets": np.array([240.0, 440.0]),
            "P_onsets": np.array([160.0, 360.0]),
        }
    }
    ir = build_delineation_ir(delineations, fs=500, signal_length=500, lead_names=["II"])
    out = metric_P_amplitude(signal, ir.beats, lead="II")
    values, indexes, features, beat_ids = out
    assert list(values) == [0.25, 0.3]
    assert list(indexes) == [180, 380]
    assert len(beat_ids) == 2
    assert features == [("II", "P_peaks")]

    # Empty case
    empty_ir = build_delineation_ir(
        {"II": {"R_peaks": np.array([10.0])}},
        fs=500,
        signal_length=20,
        lead_names=["II"],
    )
    out2 = metric_P_amplitude(
        signal,
        empty_ir.beats,
        lead="II",
    )
    values2, indexes2, _, beat_ids2 = out2
    assert len(values2) == 0
    assert len(indexes2) == 0
    assert len(beat_ids2) == 0


def test_compute_ecg_metrics_interval_same_beat_only():
    ecg = np.zeros(500)
    signal: Signal = {"sampling_rate": 500, "channels": {"II": ecg}}
    delineations = {
        "II": {
            "R_onsets": np.array([190.0, 390.0]),
            "R_offsets": np.array([210.0, 410.0]),
            "R_peaks": np.array([200.0, 400.0]),
            "T_offsets": np.array([240.0, 440.0]),
            "P_onsets": np.array([160.0, 360.0]),
        }
    }
    ir = build_delineation_ir(delineations, fs=500, signal_length=500, lead_names=["II"])

    results = compute_ecg_metrics(signal, ir.beats, [("II", "qrs_duration")])

    payload = results[("II", "qrs_duration")]
    metric_values = payload.get("values", [])
    assert len(metric_values) == 2


def test_qtc_bazett_unpacks_features_and_beat_ids_correctly():
    """Regression: QTc must not treat delineation feature names as beat_ids."""
    ecg = np.zeros(500)
    signal: Signal = {"sampling_rate": 500, "channels": {"II": ecg}}
    delineations = {
        "II": {
            "R_onsets": np.array([190.0, 390.0]),
            "R_offsets": np.array([210.0, 410.0]),
            "R_peaks": np.array([200.0, 400.0]),
            "T_offsets": np.array([240.0, 440.0]),
            "P_onsets": np.array([160.0, 360.0]),
            "mean_RR": 200.0,
        }
    }
    ir = build_delineation_ir(delineations, fs=500, signal_length=500, lead_names=["II"])
    out = metric_QTc_Bazett(
        signal,
        ir.beats,
        lead="II",
    )
    values, indexes, features, beat_ids = out
    assert len(values) == 2
    assert not np.isnan(values).any()
    assert features == [("II", "R_onsets"), ("II", "T_offsets")]
    assert len(beat_ids) == 2
    assert all(isinstance(int(b), int) for b in beat_ids)


def _heartbeat(beat_id: int, start: int, end: int, features: dict[str, int]) -> HeartbeatRecord:
    return HeartbeatRecord(
        beat_id=beat_id,
        boundary=BeatBoundary(start, end),
        leads={"II": dict(features)},
    )


def _beat_with_p(beat_id: int = 0) -> HeartbeatRecord:
    return _heartbeat(
        beat_id,
        0,
        1000,
        {
            "P_onsets": 100,
            "P_peaks": 120,
            "P_offsets": 140,
            "R_onsets": 180,
            "R_peaks": 200,
            "R_offsets": 230,
            "T_onsets": 260,
            "T_peaks": 280,
            "T_offsets": 400,
        },
    )


def _beat_without_p(beat_id: int = 1) -> HeartbeatRecord:
    return _heartbeat(
        beat_id,
        1000,
        3000,
        {
            "R_onsets": 2180,
            "R_peaks": 2200,
            "R_offsets": 2230,
            "T_onsets": 2260,
            "T_peaks": 2280,
            "T_offsets": 2400,
        },
    )


def _qtc_test_beats(*, rr_samples: int, qt_samples: int = 200) -> list[HeartbeatRecord]:
    """Two beats on lead II with fixed QT and consecutive RR in samples (fs=500)."""
    r0, r1 = 100, 100 + rr_samples
    return [
        _heartbeat(
            0,
            0,
            r1,
            {
                "R_onsets": r0,
                "R_peaks": r0,
                "R_offsets": r0 + 40,
                "T_offsets": r0 + qt_samples,
            },
        ),
        _heartbeat(
            1,
            r1,
            r1 + rr_samples,
            {
                "R_onsets": r1,
                "R_peaks": r1,
                "R_offsets": r1 + 40,
                "T_offsets": r1 + qt_samples,
            },
        ),
    ]


def test_qtc_formulas_use_rr_in_seconds_at_fs_500():
    fs = 500
    signal: Signal = {"sampling_rate": fs, "channels": {"II": np.zeros(3000)}}

    beats_rr_500 = _qtc_test_beats(rr_samples=500)
    bazett_500, _, _, _ = metric_QTc_Bazett(signal, beats_rr_500, lead="II")
    frid_500, _, _, _ = metric_QTc_Fridericia(signal, beats_rr_500, lead="II")
    assert np.allclose(bazett_500, 400.0)
    assert np.allclose(frid_500, 400.0)

    beats_rr_250 = _qtc_test_beats(rr_samples=250)
    bazett_250, _, _, _ = metric_QTc_Bazett(signal, beats_rr_250, lead="II")
    frid_250, _, _, _ = metric_QTc_Fridericia(signal, beats_rr_250, lead="II")
    assert np.allclose(bazett_250, 400.0 / np.sqrt(0.5))
    assert np.allclose(frid_250, 400.0 / np.cbrt(0.5))


def _two_beat_signal() -> tuple[Signal, list[HeartbeatRecord]]:
    ecg = np.zeros(3000)
    ecg[120] = 0.2
    ecg[200] = 1.0
    ecg[280] = 0.3
    ecg[2200] = 1.1
    ecg[2280] = 0.4
    signal: Signal = {"sampling_rate": 500, "channels": {"II": ecg}}
    return signal, [_beat_with_p(0), _beat_without_p(1)]


def test_missing_p_wave_skips_only_p_dependent_metrics():
    """STA-380: ST keeps the beat without a P (ids [0, 1]); P and PR still skip it."""
    signal, beats = _two_beat_signal()

    p_values, _, _, p_ids = metric_P_amplitude(signal, beats, lead="II")
    pr_values, _, _, pr_ids = metric_PR_interval(signal, beats, lead="II")
    ste_values, _, _, ste_ids = metric_ST_deviation_J_point(signal, beats, lead="II")
    qrs_values, _, _, qrs_ids = metric_QRS_duration(signal, beats, lead="II")
    t_values, _, _, t_ids = metric_T_amplitude(signal, beats, lead="II")
    qt_values, _, _, qt_ids = metric_QT_interval(signal, beats, lead="II")

    assert list(p_ids) == [0]
    assert list(pr_ids) == [0]
    assert list(ste_ids) == [0, 1]
    assert list(qrs_ids) == [0, 1]
    assert list(t_ids) == [0, 1]
    assert list(qt_ids) == [0, 1]
    assert len(p_values) == 1
    assert len(qrs_values) == 2
    assert len(ste_values) == 2
    assert not np.isnan(np.asarray(p_values)).any()
    assert not np.isnan(np.asarray(pr_values)).any()
    assert not np.isnan(np.asarray(ste_values)).any()
    assert not np.isnan(np.asarray(qrs_values)).any()
    assert not np.isnan(np.asarray(t_values)).any()
    assert not np.isnan(np.asarray(qt_values)).any()


def test_get_features_from_heartbeats_drops_nan_and_missing_requested_peaks():
    beats = [
        _beat_with_p(0),
        _heartbeat(1, 1000, 2000, {"P_peaks": float("nan"), "R_peaks": 1200}),
        _beat_without_p(2),
    ]
    features, ids = get_features_from_heartbeats(beats, [("II", "P_peaks")])
    assert ids == [0]
    assert features["II"]["P_peaks"] == [120]
    assert all(np.isfinite(features["II"]["P_peaks"]))

    r_features, r_ids = get_features_from_heartbeats(beats, [("II", "R_peaks")])
    assert r_ids == [0, 1, 2]
    assert r_features["II"]["R_peaks"] == [200, 1200, 2200]
