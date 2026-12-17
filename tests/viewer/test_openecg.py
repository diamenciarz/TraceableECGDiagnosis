"""OpenEcg strategy: QRS fragment merge, fallback, evaluation defaults."""

from __future__ import annotations

import json

import numpy as np
import pytest

from delineation.delineation_models.OpenEcg import (
    OPENECG_STRATEGY,
    USED_STRATEGY_KEY,
    OpenEcgDelineator,
    features_from_frames,
    openecg_imports_ok,
    stamp_used_strategy,
)
from delineation.errors import DelineatorInferenceError
from delineation.delineation_utils import (
    BASELINE_FALLBACK_KEY,
    BASELINE_FALLBACK_QRS_ONSET,
    Signal,
    aligned_features_to_heartbeat_list,
)
from delineation.wave_runs import (
    FRAME_P,
    FRAME_QRS,
    FRAME_T,
    consensus_qrs_runs,
    contiguous_runs,
    merge_fragments_into_consensus,
)
from ecgpipeline.paths import UPLOADED_LABEL_FILENAME, UPLOADED_SIGNAL_FILENAME
from tests.dataset_paths import committed_record_dir, missing_record_reason, record_signal_id
from symptom_detection.delineation_runtime import (
    DEFAULT_DELINEATOR,
    get_delineator,
    list_available_strategy_names,
    resolve_strategy_name,
)


def _blank_frame(n: int) -> np.ndarray:
    return np.zeros(n, dtype=np.int16)


def _paint(frame: np.ndarray, start: int, end: int, class_id: int) -> None:
    frame[start : end + 1] = class_id


def _split_run_frames(n: int = 400) -> dict[str, np.ndarray]:
    """II and V5 have one solid QRS; V2 is the same beat split into 3 fragments."""
    ii = _blank_frame(n)
    v5 = _blank_frame(n)
    v2 = _blank_frame(n)
    _paint(ii, 100, 160, FRAME_QRS)
    _paint(v5, 100, 160, FRAME_QRS)
    _paint(v2, 100, 110, FRAME_QRS)
    _paint(v2, 120, 130, FRAME_QRS)
    _paint(v2, 145, 160, FRAME_QRS)
    _paint(v2, 300, 310, FRAME_QRS)  # no consensus beat — must drop
    _paint(v2, 70, 85, FRAME_P)
    _paint(v2, 180, 220, FRAME_T)
    _paint(ii, 70, 85, FRAME_P)
    _paint(ii, 180, 220, FRAME_T)
    return {"II": ii, "V5": v5, "V2": v2}


def _signal_from_frames(frames: dict[str, np.ndarray]) -> Signal:
    n = next(iter(frames.values())).size
    channels = {}
    for lead, frame in frames.items():
        series = np.zeros(n, dtype=float)
        qrs = frame == FRAME_QRS
        series[qrs] = 1.2
        series[frame == FRAME_P] = 0.2
        series[frame == FRAME_T] = 0.4
        channels[lead] = series
    return {"sampling_rate": 500, "channels": channels}


def test_openecg_is_selectable_and_default():
    names = list_available_strategy_names()
    assert "OpenEcg" in names
    delineator, name = get_delineator("OpenEcg")
    assert name == "OpenEcg"
    assert delineator.__class__.__name__ == "OpenEcgDelineator"


def test_split_qrs_fragments_merge_to_one_beat():
    frames = _split_run_frames()
    v2_fragments = contiguous_runs(frames["V2"], FRAME_QRS)
    assert v2_fragments == [(100, 110), (120, 130), (145, 160), (300, 310)]

    masks = {lead: frame == FRAME_QRS for lead, frame in frames.items()}
    consensus = consensus_qrs_runs(masks, ["II", "V5", "V2"])
    assert consensus == [(100, 160)]

    merged = merge_fragments_into_consensus(v2_fragments, consensus)
    assert merged == [(100, 160)]

    signal = _signal_from_frames(frames)
    features = features_from_frames(signal, frames, vote_leads=["II", "V5", "V2"])
    v2 = features["V2"]
    assert np.isfinite(v2["R_onsets"]).sum() == 1
    assert v2["R_onsets"][0] == 100
    assert v2["R_offsets"][0] == 160
    assert v2["P_onsets"][0] == 70
    assert v2["P_offsets"][0] == 85
    assert v2["T_onsets"][0] == 180
    assert v2["T_offsets"][0] == 220
    assert 300 not in v2["R_onsets"][np.isfinite(v2["R_onsets"])].tolist()


def test_openecg_inference_error_does_not_switch_strategy(monkeypatch):
    delineator = OpenEcgDelineator()

    def boom(_signal):
        raise RuntimeError("onnx missing")

    monkeypatch.setattr(delineator, "get_ecg_parameters", boom)
    signal: Signal = {"sampling_rate": 500, "channels": {"II": np.zeros(2000)}}
    with pytest.raises(DelineatorInferenceError):
        delineator.delineate(signal)
    stamped = stamp_used_strategy(
        {"sampling_rate": 500, "channels": {}},
        OPENECG_STRATEGY,
        baseline_fallback=BASELINE_FALLBACK_QRS_ONSET,
    )
    assert stamped["metadata"][USED_STRATEGY_KEY] == OPENECG_STRATEGY
    assert stamped["metadata"][BASELINE_FALLBACK_KEY] == BASELINE_FALLBACK_QRS_ONSET


def test_empty_request_is_openecg():
    from pathlib import Path

    assert DEFAULT_DELINEATOR == "OpenEcg"
    assert resolve_strategy_name(None) == "OpenEcg"
    assert resolve_strategy_name("") == "OpenEcg"
    with pytest.raises(ValueError):
        resolve_strategy_name("neurokit")
    repo = Path(__file__).resolve().parents[2]
    job = (repo / "src/app/evaluation_job.py").read_text(encoding="utf-8")
    assert "EVALUATION_DEFAULT_STRATEGY" not in job
    assert "return resolve_delineator(text or None).strategy" in job


def test_ludb_55_v1_v2_j_within_20ms_of_labels():
    if not openecg_imports_ok():
        pytest.skip("openecg/onnxruntime not installed")
    folder = committed_record_dir("ludb", "55")
    if folder is None:
        pytest.skip(missing_record_reason("ludb", "55"))
    npy = folder / UPLOADED_SIGNAL_FILENAME
    label_path = folder / UPLOADED_LABEL_FILENAME

    from delineation.signal_utils import load_npy_with_metadata
    from symptom_detection.evaluate_recording import signal_from_arrays

    matrix, sampling_rate, names = load_npy_with_metadata(npy)
    label = json.loads(label_path.read_text(encoding="utf-8"))
    signal = signal_from_arrays(
        matrix,
        sampling_rate,
        names,
        metadata={
            "dataset": "ludb",
            "record_id": "55",
            "signal_id": record_signal_id(folder, "ludb", "55"),
            "source_path": str(npy),
        },
    )
    _cleaned, features, _consensus = OpenEcgDelineator().get_ecg_parameters(signal)
    fs = int(sampling_rate)
    tol = int(round(0.020 * fs))
    human = label["delineation"]
    for lead in ("V1", "V2"):
        pred = np.asarray(features[lead]["R_offsets"], dtype=float)
        pred = pred[np.isfinite(pred)].astype(int)
        truth = np.asarray(human[lead]["R_offsets"], dtype=int)
        assert pred.size > 0
        matched = 0
        for offset in pred:
            if np.any(np.abs(truth - int(offset)) <= tol):
                matched += 1
        assert matched / pred.size >= 0.80, f"{lead}: {matched}/{pred.size} J within 20 ms"


def _two_beat_frames() -> dict[str, np.ndarray]:
    """Two consensus beats. V2 is missing QRS on beat 1; II/V5 have both."""
    n = 700
    frames = {lead: _blank_frame(n) for lead in ("II", "V5", "V2")}
    for lead in ("II", "V5"):
        _paint(frames[lead], 100, 160, FRAME_QRS)
        _paint(frames[lead], 400, 460, FRAME_QRS)
        _paint(frames[lead], 70, 85, FRAME_P)
        _paint(frames[lead], 180, 220, FRAME_T)
        _paint(frames[lead], 370, 385, FRAME_P)
        _paint(frames[lead], 480, 520, FRAME_T)
    _paint(frames["V2"], 100, 160, FRAME_QRS)
    _paint(frames["V2"], 70, 85, FRAME_P)
    _paint(frames["V2"], 180, 220, FRAME_T)
    return frames


def test_two_lead_overlap_keeps_beat_when_others_lack_qrs():
    """A beat on II+V5 stays even if V4/V3/V2/I/aVF have no QRS there."""
    n = 700
    vote = ["II", "V5", "V4", "V3", "V2", "I", "aVF"]
    frames = {lead: _blank_frame(n) for lead in vote}
    for lead in vote:
        _paint(frames[lead], 100, 160, FRAME_QRS)
    _paint(frames["II"], 400, 460, FRAME_QRS)
    _paint(frames["V5"], 400, 460, FRAME_QRS)
    masks = {lead: frame == FRAME_QRS for lead, frame in frames.items()}
    consensus = consensus_qrs_runs(masks, vote)
    assert consensus == [(100, 160), (400, 460)]
    # Single-lead orphan is still dropped.
    _paint(frames["V2"], 600, 610, FRAME_QRS)
    masks = {lead: frame == FRAME_QRS for lead, frame in frames.items()}
    assert consensus_qrs_runs(masks, vote) == [(100, 160), (400, 460)]


def test_consensus_beats_stay_aligned_across_leads():
    frames = _two_beat_frames()
    signal = _signal_from_frames(frames)
    features = features_from_frames(signal, frames, vote_leads=["II", "V5", "V2"])
    n_consensus = 2
    for lead in ("II", "V5", "V2"):
        assert len(features[lead]["R_peaks"]) == n_consensus
        assert len(features[lead]["P_offsets"]) == n_consensus
    assert features["II"]["R_onsets"][0] == 100
    assert features["II"]["R_onsets"][1] == 400
    assert features["V2"]["R_onsets"][0] == 100
    assert np.isnan(features["V2"]["R_onsets"][1])
    assert features["V2"]["P_offsets"][0] == 85
    # Beat 1 P on V2 is absent; must stay NaN, not steal beat 0's P.
    assert np.isnan(features["V2"]["P_onsets"][1])
    beats = aligned_features_to_heartbeat_list(
        features, [(0, 349), (350, 699)]
    )
    assert [beat.beat_id for beat in beats] == [0, 1]
    assert beats[0].leads["V2"]["R_onsets"] == 100
    assert "R_onsets" not in (beats[1].leads.get("V2") or {})
    assert beats[1].leads["II"]["R_onsets"] == 400


def test_contiguous_two_lead_elevation_fires_per_aligned_beat():
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.ecg_features import metric_ST_deviation_J_point

    n = 800
    channel_ii = np.zeros(n)
    channel_iii = np.zeros(n)
    # Two beats, J 0.2 mV above PR on both contiguous inferior leads.
    for p_off, r_on, r_off in ((80, 120, 200), (480, 520, 600)):
        channel_ii[r_off] = 0.2
        channel_iii[r_off] = 0.2
    signal: Signal = {"sampling_rate": 500, "channels": {"II": channel_ii, "III": channel_iii}}
    beats = [
        HeartbeatRecord(
            beat_id=0,
            boundary=BeatBoundary(0, 399),
            leads={
                "II": {"P_offsets": 80, "R_onsets": 120, "R_offsets": 200},
                "III": {"P_offsets": 80, "R_onsets": 120, "R_offsets": 200},
            },
            baseline_fallback=BASELINE_FALLBACK_QRS_ONSET,
        ),
        HeartbeatRecord(
            beat_id=1,
            boundary=BeatBoundary(400, 799),
            leads={
                "II": {"R_onsets": 520, "R_offsets": 600},  # no P: QRS-onset fallback
                "III": {"P_offsets": 480, "R_onsets": 520, "R_offsets": 600},
            },
            baseline_fallback=BASELINE_FALLBACK_QRS_ONSET,
        ),
    ]
    ii_vals, _ii_j, _ii_f, ii_ids = metric_ST_deviation_J_point(signal, beats, "II")
    iii_vals, _iii_j, _iii_f, iii_ids = metric_ST_deviation_J_point(signal, beats, "III")
    assert list(ii_ids) == [0, 1]
    assert list(iii_ids) == [0, 1]
    assert len(ii_vals) == 2 and len(iii_vals) == 2
    fired = [
        beat_id
        for beat_id, ii, iii in zip(ii_ids, ii_vals, iii_vals)
        if float(ii) >= 1.0 and float(iii) >= 1.0
    ]
    assert fired == [0, 1]


def test_openecg_st_arrays_line_up_beat_for_beat_across_leads():
    """ST beat_ids are consensus indexes, so a contiguous AND uses the same beat."""
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.ecg_features import metric_ST_deviation_J_point

    n = 800
    channel_ii = np.zeros(n)
    channel_iii = np.zeros(n)
    channel_ii[200] = 0.2
    channel_iii[200] = 0.2
    channel_ii[600] = 0.2
    signal: Signal = {"sampling_rate": 500, "channels": {"II": channel_ii, "III": channel_iii}}
    beats = [
        HeartbeatRecord(
            beat_id=0,
            boundary=BeatBoundary(0, 399),
            leads={
                "II": {"R_onsets": 120, "R_offsets": 200},
                "III": {"R_onsets": 120, "R_offsets": 200},
            },
            baseline_fallback=BASELINE_FALLBACK_QRS_ONSET,
        ),
        HeartbeatRecord(
            beat_id=1,
            boundary=BeatBoundary(400, 799),
            leads={"II": {"R_onsets": 520, "R_offsets": 600}},
            baseline_fallback=BASELINE_FALLBACK_QRS_ONSET,
        ),
    ]
    # No Signal metadata: same as AnomalyDetector.evaluate_rules.
    ii_vals, _ii_j, _ii_f, ii_ids = metric_ST_deviation_J_point(signal, beats, "II")
    iii_vals, _iii_j, _iii_f, iii_ids = metric_ST_deviation_J_point(signal, beats, "III")
    assert list(ii_ids) == [0, 1]
    assert list(iii_ids) == [0]
    ii_by_id = {int(beat_id): float(value) for beat_id, value in zip(ii_ids, ii_vals)}
    iii_by_id = {int(beat_id): float(value) for beat_id, value in zip(iii_ids, iii_vals)}
    shared = sorted(set(ii_by_id) & set(iii_by_id))
    assert shared == [0]
    assert ii_by_id[0] >= 1.0 and iii_by_id[0] >= 1.0
    # Beat 1 is still consensus index 1 on II; it is not renumbered to 0.
    assert 1 in ii_by_id and 1 not in iii_by_id


def test_staff_iii_window_beat_indexes_align_when_present():
    if not openecg_imports_ok():
        pytest.skip("openecg/onnxruntime not installed")
    folder = committed_record_dir("staff_iii", "077c")
    if folder is None:
        pytest.skip(missing_record_reason("staff_iii", "077c"))
    npy = folder / UPLOADED_SIGNAL_FILENAME

    from delineation.signal_utils import load_npy_with_metadata
    from symptom_detection.evaluate_recording import signal_from_arrays

    matrix, sampling_rate, names = load_npy_with_metadata(npy)
    fs = int(sampling_rate)
    # Last 10 s of the first inflation (deflation at sample 123000).
    end = min(int(matrix.shape[-1]), 123_000)
    start = max(0, end - 10 * fs)
    if matrix.shape[0] == len(names):
        window = matrix[:, start:end]
    else:
        window = matrix[start:end].T
    signal = signal_from_arrays(
        window,
        fs,
        names,
        metadata={"dataset": "staff_iii", "record_id": "077c", "window_start_sample": start},
    )
    delineator = OpenEcgDelineator()
    _params, features, _consensus = delineator.get_ecg_parameters(signal)
    cleaned, beats = delineator.delineate(signal)
    assert (cleaned.get("metadata") or {}).get(USED_STRATEGY_KEY) == OPENECG_STRATEGY
    assert (cleaned.get("metadata") or {}).get(BASELINE_FALLBACK_KEY) == BASELINE_FALLBACK_QRS_ONSET
    assert all(beat.baseline_fallback == BASELINE_FALLBACK_QRS_ONSET for beat in beats)
    consensus_n = len(next(iter(features.values()))["R_peaks"])
    assert beats
    n_beats = len(beats)
    assert n_beats == consensus_n
    ids = [beat.beat_id for beat in beats]
    assert ids == list(range(n_beats))
    leads_with_r = []
    for lead in ("II", "III", "aVF"):
        r_ids = [
            beat.beat_id
            for beat in beats
            if lead in beat.leads and np.isfinite(float(beat.leads[lead].get("R_peaks", np.nan)))
        ]
        leads_with_r.append(r_ids)
        qrs_ids = [
            beat.beat_id
            for beat in beats
            if lead in beat.leads
            and np.isfinite(float(beat.leads[lead].get("R_onsets", np.nan)))
            and np.isfinite(float(beat.leads[lead].get("R_offsets", np.nan)))
        ]
        # A QRS run on this lead must produce an ST value (PR or QRS-onset baseline).
        from symptom_detection.ecg_features import metric_ST_deviation_J_point

        st_vals, _j, _f, st_ids = metric_ST_deviation_J_point(cleaned, beats, lead)
        assert list(st_ids) == qrs_ids
        assert len(st_vals) == len(qrs_ids)
    # Same id space: any lead's R ids are a subset of the global beat list.
    for r_ids in leads_with_r:
        assert set(r_ids) <= set(ids)
