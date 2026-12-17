import numpy as np
import pytest

from symptom_detection.analysis_window import (
    ANALYSIS_WINDOW_SECONDS,
    DELINEATION_EDGE_PAD_SECONDS,
    clamp_analysis_window,
    merge_ranges,
    padded_range,
    samples_for_seconds,
    slot_index_for_sample,
    slot_span_samples,
    slots_overlapping,
    subtract_covered,
)
from symptom_detection.delineation_cache import SignalDelineationCache, shift_heartbeat
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord


def test_clamp_defaults_to_first_window():
    fs = 500
    n = int(ANALYSIS_WINDOW_SECONDS * fs * 4)  # 120 s
    start, end = clamp_analysis_window(None, None, n, fs)
    assert start == 0
    assert end == int(ANALYSIS_WINDOW_SECONDS * fs)


def test_clamp_short_recording_is_full_signal():
    start, end = clamp_analysis_window(0, 10_000, 5_000, 500)
    assert (start, end) == (0, 5_000)


def test_clamp_caps_length_and_stays_in_bounds():
    fs = 500
    n = 100_000
    cap = samples_for_seconds(ANALYSIS_WINDOW_SECONDS, fs)
    start, end = clamp_analysis_window(90_000, 200_000, n, fs)
    assert end - start == cap
    assert 0 <= start < end <= n


def test_padded_range_clips_to_recording():
    fs = 500
    start, end = padded_range(0, 15_000, 15_000, fs)
    assert start == 0
    assert end == 15_000
    start, end = padded_range(10_000, 20_000, 40_000, fs)
    pad = samples_for_seconds(DELINEATION_EDGE_PAD_SECONDS, fs)
    assert start == 10_000 - pad
    assert end == 20_000 + pad


def test_subtract_covered_returns_only_gaps():
    gaps = subtract_covered((0, 100), [(0, 40), (70, 100)])
    assert gaps == [(40, 70)]


def test_merge_ranges_joins_adjacent():
    assert merge_ranges([(0, 10), (10, 20), (40, 50)]) == [(0, 20), (40, 50)]


def _beat(r_peak: int, start: int, end: int) -> HeartbeatRecord:
    return HeartbeatRecord(
        beat_id=0,
        boundary=BeatBoundary(start, end),
        leads={"II": {"R_peaks": r_peak}},
    )


def test_drop_coverage_uncovers_a_span():
    cache = SignalDelineationCache()
    cache.add_beats([_beat(100, 0, 200), _beat(300, 200, 400)], 0, 400)
    cache.drop_coverage(100, 300)
    assert cache.covered_ranges == [(0, 100), (300, 400)]
    assert cache.uncovered(0, 400) == [(100, 300)]


def test_cache_appends_only_new_interior_beats():
    cache = SignalDelineationCache()
    cache.add_beats([_beat(100, 0, 200), _beat(300, 200, 400)], 0, 400)
    cache.add_beats([_beat(300, 200, 400), _beat(500, 400, 600)], 400, 600)
    r_peaks = [beat.leads["II"]["R_peaks"] for beat in cache.beats]
    assert r_peaks == [100, 300, 500]
    assert cache.covered_ranges == [(0, 600)]
    assert cache.uncovered(0, 600) == []
    assert cache.uncovered(500, 800) == [(600, 800)]


def test_select_window_beats_shifts_to_window_origin():
    cache = SignalDelineationCache()
    cache.add_beats([_beat(12_000, 11_000, 13_000)], 10_000, 20_000)
    selected = cache.select_window_beats(10_000, 20_000)
    assert len(selected) == 1
    assert selected[0].leads["II"]["R_peaks"] == 2_000
    assert selected[0].boundary.start == 1_000


def test_slot_index_and_r_peak_ownership_at_boundaries():
    fs = 500
    span = slot_span_samples(fs)
    assert span == int(ANALYSIS_WINDOW_SECONDS * fs)
    assert slot_index_for_sample(span - 1, fs) == 0
    assert slot_index_for_sample(span, fs) == 1
    n_samples = span * 4
    assert slots_overlapping(span, span * 2, n_samples, fs) == [1]
    mid = span // 2
    assert slots_overlapping(mid, mid + span, n_samples, fs) == [0, 1]

    pad = samples_for_seconds(DELINEATION_EDGE_PAD_SECONDS, fs)
    early = HeartbeatRecord(
        beat_id=0,
        boundary=BeatBoundary(span - 200, span + 80),
        leads={"II": {"R_peaks": span - 1, "T_offsets": span + 50}},
    )
    late = HeartbeatRecord(
        beat_id=1,
        boundary=BeatBoundary(span - 20, span + 200),
        leads={"II": {"R_peaks": span}},
    )
    cache = SignalDelineationCache(n_samples=n_samples)
    cache.add_beats([early, late], 0, n_samples)
    slot0 = cache.select_owned_beats(0, span, 0, span + pad)
    assert [beat.leads["II"]["R_peaks"] for beat in slot0] == [span - 1]
    assert slot0[0].leads["II"]["T_offsets"] == span + 50
    slot1 = cache.select_owned_beats(span, span * 2, span - pad, span * 2 + pad)
    assert [beat.leads["II"]["R_peaks"] for beat in slot1] == [pad]
    assert cache.owned_r_peaks(0, span) == [span - 1]
    assert cache.owned_r_peaks(span, span * 2) == [span]


def test_ste_jpoint_accepts_empty_index_lists():
    from symptom_detection.ecg_features import _st_deviation_with_delay

    signal = {"sampling_rate": 500, "channels": {"II": np.zeros(1000)}}
    values, indexes, _features, beats = _st_deviation_with_delay(signal, [], "II", 0)
    assert list(values) == []
    assert list(indexes) == []
    assert beats == []


def test_ste_jpoint_reports_millimetres_not_millivolts():
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.ecg_features import MM_PER_MV, _st_deviation_with_delay

    channel = np.zeros(400)
    channel[80] = 0.0
    channel[120] = 0.0
    channel[200] = 0.2
    signal = {"sampling_rate": 500, "channels": {"II": channel}}
    beat = HeartbeatRecord(
        beat_id=0,
        boundary=BeatBoundary(0, 400),
        leads={"II": {"P_offsets": 80, "R_onsets": 120, "R_offsets": 200}},
    )
    values, indexes, _features, beats = _st_deviation_with_delay(signal, [beat], "II", 0)
    assert list(beats) == [0]
    assert list(indexes) == [200]
    assert float(values[0]) == 0.2 * MM_PER_MV
    assert float(values[0]) == 2.0


def test_ste_jpoint_uses_the_window_before_qrs_onset_when_p_is_missing():
    """STA-380: a missing P uses the 20 ms window before QRS onset, flag or not."""
    from delineation.delineation_utils import BASELINE_FALLBACK_QRS_ONSET
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.ecg_features import MM_PER_MV, _st_deviation_with_delay

    channel = np.zeros(400)
    channel[120] = 0.05  # x[q] is not part of the window [q-10, q-1]
    channel[200] = 0.25
    signal = {"sampling_rate": 500, "channels": {"II": channel}}
    for flag in (BASELINE_FALLBACK_QRS_ONSET, ""):
        beat = HeartbeatRecord(
            beat_id=3,
            boundary=BeatBoundary(0, 400),
            leads={"II": {"R_onsets": 120, "R_offsets": 200}},
            baseline_fallback=flag,
        )
        values, indexes, features, beats = _st_deviation_with_delay(signal, [beat], "II", 0)
        assert list(beats) == [3]
        assert list(indexes) == [200]
        assert features == [("II", "P_offsets"), ("II", "R_onsets"), ("II", "R_offsets")]
        assert float(values[0]) == pytest.approx(0.25 * MM_PER_MV)
        assert float(values[0]) == pytest.approx(2.5)


def test_ste_jpoint_keeps_a_beat_without_p_on_every_arm():
    """Replaces the drop-on-missing-P test: no arm drops a beat for a missing P."""
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.ecg_features import _st_deviation_with_delay

    channel = np.zeros(400)
    channel[200] = 0.25
    signal = {"sampling_rate": 500, "channels": {"II": channel}}
    beat = HeartbeatRecord(
        beat_id=3,
        boundary=BeatBoundary(0, 400),
        leads={"II": {"R_onsets": 120, "R_offsets": 200}},
    )
    values, indexes, _features, beats = _st_deviation_with_delay(signal, [beat], "II", 0)
    assert len(values) == 1
    assert list(indexes) == [200]
    assert beats == [3]


def test_shift_heartbeat_offsets_fiducials():
    moved = shift_heartbeat(_beat(5, 0, 10), 100)
    assert moved.leads["II"]["R_peaks"] == 105
    assert moved.boundary.start == 100


def test_shift_heartbeat_keeps_openecg_baseline_fallback():
    from delineation.delineation_utils import BASELINE_FALLBACK_QRS_ONSET

    beat = HeartbeatRecord(
        beat_id=0,
        boundary=BeatBoundary(0, 10),
        leads={"II": {"R_peaks": 5}},
        baseline_fallback=BASELINE_FALLBACK_QRS_ONSET,
    )
    moved = shift_heartbeat(beat, 100)
    assert moved.baseline_fallback == BASELINE_FALLBACK_QRS_ONSET


def test_select_window_beats_drops_fiducials_outside_new_slice():
    """Sliding left from the end must not keep T/R indexes past the new window."""
    cache = SignalDelineationCache()
    window_len = 15_000
    recording_end = 40_000
    old_start = recording_end - window_len  # 25000
    beat = HeartbeatRecord(
        beat_id=0,
        boundary=BeatBoundary(recording_end - 400, recording_end + 50),
        leads={
            "II": {
                "R_peaks": recording_end - 200,
                "R_onsets": recording_end - 220,
                "T_peaks": recording_end - 20,
                "R_offsets": recording_end + 10,
            }
        },
    )
    cache.add_beats([beat], old_start, recording_end)

    shift = 80
    new_start = old_start - shift
    new_end = recording_end - shift
    selected = cache.select_window_beats(new_start, new_end)
    assert len(selected) == 1
    edge_feats = selected[0].leads["II"]
    assert "T_peaks" not in edge_feats
    assert "R_offsets" not in edge_feats
    assert 0 <= edge_feats["R_peaks"] < window_len
    assert 0 <= edge_feats["R_onsets"] < window_len

    in_window = HeartbeatRecord(
        beat_id=1,
        boundary=BeatBoundary(new_start + 100, new_start + 500),
        leads={
            "II": {
                "R_peaks": new_start + 200,
                "T_peaks": new_end + 20,
                "P_offsets": new_start - 5,
            }
        },
    )
    cache.add_beats([in_window], new_start, new_end)
    selected = cache.select_window_beats(new_start, new_end)
    assert len(selected) == 2
    for beat in selected:
        feats = beat.leads["II"]
        assert "T_peaks" not in feats
        assert "P_offsets" not in feats
        for sample in feats.values():
            assert 0 <= sample < window_len
