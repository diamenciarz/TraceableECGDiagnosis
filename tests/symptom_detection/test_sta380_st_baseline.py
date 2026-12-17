"""STA-380: one ST-deviation baseline rule for every delineator."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from delineation.delineation_utils import BASELINE_FALLBACK_QRS_ONSET
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.beat_ir import BeatBoundary, DelineationIR, HeartbeatRecord
from symptom_detection.ecg_features import (
    BASELINE_REF_PQ_WINDOW,
    BASELINE_REF_QRS_ONSET,
    MM_PER_MV,
    ST_BASELINE_MAX_PTP_MV,
    ST_BASELINE_MIN_MS,
    ST_BASELINE_WINDOW_MS,
    compute_ecg_metrics,
    metric_ST_deviation_60ms,
    metric_ST_deviation_80ms,
    metric_ST_deviation_J_point,
)

ST_METRICS = (
    ("st_deviation_j_point", 0),
    ("st_deviation_60ms", 60),
    ("st_deviation_80ms", 80),
)


def _beat(beat_id: int, p, q, j, *, flag: str = "") -> HeartbeatRecord:
    feats: dict = {}
    if q is not None:
        feats["R_onsets"] = q
    if j is not None:
        feats["R_offsets"] = j
    if p is not None:
        feats["P_offsets"] = p
    return HeartbeatRecord(
        beat_id=beat_id,
        boundary=BeatBoundary(0, 100000),
        leads={"II": feats},
        baseline_fallback=flag,
        anchor=beat_id,
    )


def _signal(channel: np.ndarray, fs: int) -> dict:
    return {"channels": {"II": np.asarray(channel, dtype=float)}, "sampling_rate": fs}


def _st(channel, fs: int, beats, metric: str = "st_deviation_j_point") -> dict:
    return compute_ecg_metrics(_signal(channel, fs), beats, [("II", metric)])[("II", metric)]


def _ramp(n: int) -> np.ndarray:
    # 0.1 mV per 1000 samples: any window of <= 10 samples has a peak-to-peak < 0.05 mV.
    return np.arange(n, dtype=float) * 1e-4


# -- AC1: NeuroKit-shaped and OpenECG-shaped beats are identical --------------------------


def test_neurokit_and_openecg_shaped_beats_give_identical_values_for_all_three_st_metrics() -> None:
    rng = np.random.default_rng(380)
    channel = rng.normal(0.0, 0.004, 2000)
    layout = [(0, 250, 262, 310), (1, None, 612, 660), (2, 900, 930, 980), (3, 1400, 1460, 1500)]
    for metric, _ms in ST_METRICS:
        out = {}
        for arm, flag in (("neurokit", ""), ("openecg", BASELINE_FALLBACK_QRS_ONSET)):
            beats = [_beat(i, p, q, j, flag=flag) for i, p, q, j in layout]
            out[arm] = _st(channel, 500, beats, metric)
        a, b = out["neurokit"], out["openecg"]
        np.testing.assert_array_equal(a["values"], b["values"])
        np.testing.assert_array_equal(a["intervals"], b["intervals"])
        assert list(a["heartbeat_indexes"]) == list(b["heartbeat_indexes"]) == [0, 1, 2, 3]
        assert a["baseline_refs"] == b["baseline_refs"]


# -- AC2: a beat without P is kept on every arm ---------------------------------------------


@pytest.mark.parametrize("flag", ["", BASELINE_FALLBACK_QRS_ONSET])
def test_a_beat_with_no_p_is_kept_on_every_arm(flag: str) -> None:
    channel = _ramp(1000)
    beats = [_beat(0, 100, 150, 200, flag=flag), _beat(1, None, 450, 500, flag=flag)]
    payload = _st(channel, 500, beats)
    assert list(payload["heartbeat_indexes"]) == [0, 1]
    assert not np.isnan(payload["values"]).any()
    assert payload["baseline_refs"] == [BASELINE_REF_PQ_WINDOW, BASELINE_REF_PQ_WINDOW]


# -- AC3: arithmetic at 250 and 360 Hz --------------------------------------------------------


@pytest.mark.parametrize(
    "fs, w, m, off60, off80",
    [(250, 5, 3, 15, 20), (360, 7, 4, 21, 28), (500, 10, 5, 30, 40)],
)
def test_window_and_offset_arithmetic(fs: int, w: int, m: int, off60: int, off80: int) -> None:
    assert (ST_BASELINE_WINDOW_MS, ST_BASELINE_MIN_MS) == (20, 10)
    n = 1000
    channel = _ramp(n)
    q, j = 300, 340
    beats = [_beat(0, None, q, j)]
    for metric, ms in ST_METRICS:
        offset = {0: 0, 60: off60, 80: off80}[ms]
        payload = _st(channel, fs, beats, metric)
        assert list(payload["intervals"]) == [j + offset]
        # Exact window [q-w, q-1].
        expected = (channel[j + offset] - channel[q - w : q].mean()) * MM_PER_MV
        assert float(payload["values"][0]) == pytest.approx(expected, abs=1e-12)
        assert payload["baseline_refs"] == [BASELINE_REF_PQ_WINDOW]
    # n-1 kept, n dropped at J+60 and J+80.
    for metric, offset in (("st_deviation_60ms", off60), ("st_deviation_80ms", off80)):
        kept = _st(channel, fs, [_beat(0, None, q, n - 1 - offset)], metric)
        dropped = _st(channel, fs, [_beat(0, None, q, n - offset)], metric)
        assert list(kept["intervals"]) == [n - 1]
        assert len(dropped["values"]) == 0 and list(dropped["heartbeat_indexes"]) == []


@pytest.mark.parametrize("fs, w, m", [(250, 5, 3), (360, 7, 4)])
def test_minimum_length_m_after_a_clip_versus_m_minus_one(fs: int, w: int, m: int) -> None:
    channel = _ramp(1000)
    q = 300
    # P offset m samples before q: the clipped window has exactly m samples.
    at_m = _st(channel, fs, [_beat(0, q - m, q, 340)])
    assert at_m["baseline_refs"] == [BASELINE_REF_PQ_WINDOW]
    assert float(at_m["values"][0]) == pytest.approx((channel[340] - channel[q - m : q].mean()) * MM_PER_MV)
    # m-1 samples: too short, so x[q] is the reference.
    below = _st(channel, fs, [_beat(0, q - m + 1, q, 340)])
    assert below["baseline_refs"] == [BASELINE_REF_QRS_ONSET]
    assert float(below["values"][0]) == pytest.approx((channel[340] - channel[q]) * MM_PER_MV)


# -- AC4: window mean, P clip, fallbacks, clip-first order --------------------------------------


def _window_channel() -> np.ndarray:
    ch = np.zeros(400)
    ch[95:100] = [0.00, 0.01, 0.02, 0.03, 0.04]  # window at 250 Hz, q = 100
    ch[100] = 0.5  # spike at q: never part of the window
    ch[140] = 0.3
    return ch


def test_window_mean_ignores_a_spike_at_q_and_fallback_would_use_it() -> None:
    ch = _window_channel()
    window = _st(ch, 250, [_beat(0, None, 100, 140)])
    assert window["baseline_refs"] == [BASELINE_REF_PQ_WINDOW]
    assert float(window["values"][0]) == pytest.approx((0.3 - 0.02) * MM_PER_MV)
    fallback = _st(ch, 250, [_beat(0, 100, 100, 140)])  # p >= q
    assert fallback["baseline_refs"] == [BASELINE_REF_QRS_ONSET]
    assert float(fallback["values"][0]) == pytest.approx((0.3 - 0.5) * MM_PER_MV)


def test_p_inside_the_window_averages_only_p_to_q_minus_one() -> None:
    ch = _window_channel()
    inside = _st(ch, 250, [_beat(0, 97, 100, 140)])
    assert inside["baseline_refs"] == [BASELINE_REF_PQ_WINDOW]
    assert float(inside["values"][0]) == pytest.approx((0.3 - np.mean([0.02, 0.03, 0.04])) * MM_PER_MV)
    # Different value on each side of the clip.
    before = _st(ch, 250, [_beat(0, 90, 100, 140)])
    assert float(before["values"][0]) == pytest.approx((0.3 - 0.02) * MM_PER_MV)
    assert float(inside["values"][0]) != pytest.approx(float(before["values"][0]))
    # P offset exactly at the window start leaves it whole.
    at_start = _st(ch, 250, [_beat(0, 95, 100, 140)])
    assert float(at_start["values"][0]) == pytest.approx((0.3 - 0.02) * MM_PER_MV)


def test_p_at_or_after_q_falls_back_and_a_start_before_the_record_falls_back() -> None:
    ch = _window_channel()
    for p in (100, 120):
        out = _st(ch, 250, [_beat(0, p, 100, 140)])
        assert out["baseline_refs"] == [BASELINE_REF_QRS_ONSET]
    early = np.full(200, 0.1)
    early[60] = 0.4
    # q = 3 at 250 Hz: [q-w, q-1] = [-2, 2] starts before the record.
    out = _st(early, 250, [_beat(0, None, 3, 60)])
    assert out["baseline_refs"] == [BASELINE_REF_QRS_ONSET]
    assert float(out["values"][0]) == pytest.approx((0.4 - 0.1) * MM_PER_MV)


def test_clip_is_applied_before_the_start_is_tested_at_the_record_start() -> None:
    """q = 4, w = 5 (250 Hz): the unclipped start is -1, but P = 1 clips it to 1.

    Testing the start before clipping would fall back; clipping first keeps the
    three-sample window [1, 3] (m = 3).
    """
    ch = np.zeros(200)
    ch[1:4] = [0.01, 0.02, 0.03]
    ch[4] = 0.4
    ch[60] = 0.3
    out = _st(ch, 250, [_beat(0, 1, 4, 60)])
    assert out["baseline_refs"] == [BASELINE_REF_PQ_WINDOW]
    assert float(out["values"][0]) == pytest.approx((0.3 - 0.02) * MM_PER_MV)
    # And the unclipped record-start window (no P) still falls back.
    no_p = _st(ch, 250, [_beat(0, None, 4, 60)])
    assert no_p["baseline_refs"] == [BASELINE_REF_QRS_ONSET]


# -- AC5: peak-to-peak gate -----------------------------------------------------------------------


def test_peak_to_peak_above_the_limit_falls_back_and_below_keeps_the_window() -> None:
    assert ST_BASELINE_MAX_PTP_MV == 0.05
    for spread, ref in ((0.06, BASELINE_REF_QRS_ONSET), (0.04, BASELINE_REF_PQ_WINDOW)):
        ch = np.zeros(400)
        ch[95] = spread
        ch[100] = 0.2
        ch[140] = 0.5
        out = _st(ch, 250, [_beat(0, None, 100, 140)])
        assert out["baseline_refs"] == [ref]
        mean = ch[95:100].mean()
        base = mean if ref == BASELINE_REF_PQ_WINDOW else 0.2
        assert float(out["values"][0]) == pytest.approx((0.5 - base) * MM_PER_MV)


# -- AC6: non-finite samples, missing fiducials ----------------------------------------------------


def test_nan_in_the_window_falls_back_but_nan_at_q_or_j_or_missing_fiducials_drop() -> None:
    ch = np.zeros(400)
    ch[100] = 0.1
    ch[140] = 0.4
    ch[97] = np.nan
    nan_window = _st(ch, 250, [_beat(0, None, 100, 140)])
    assert nan_window["baseline_refs"] == [BASELINE_REF_QRS_ONSET]
    assert float(nan_window["values"][0]) == pytest.approx((0.4 - 0.1) * MM_PER_MV)
    assert np.isfinite(nan_window["values"]).all()

    nan_q = ch.copy()
    nan_q[100] = np.nan
    nan_j = ch.copy()
    nan_j[140] = np.nan
    beats = [
        _beat(0, None, 100, 140),   # kept (NaN window -> fallback)
        _beat(1, None, None, 140),  # QRS onset missing: dropped
        _beat(2, None, 100, None),  # J missing: dropped
    ]
    out = _st(ch, 250, beats)
    assert list(out["heartbeat_indexes"]) == [0]
    for bad in (nan_q, nan_j):
        dropped = _st(bad, 250, [_beat(0, None, 100, 140)])
        assert len(dropped["values"]) == 0
        assert list(dropped["heartbeat_indexes"]) == []
        assert dropped["baseline_refs"] == []
    # Lengths always equal; every beat dropped gives empty arrays (unknown downstream).
    assert len(out["values"]) == len(out["intervals"]) == len(out["heartbeat_indexes"]) == len(out["baseline_refs"])
    all_dropped = _st(ch, 250, beats[1:])
    assert len(all_dropped["values"]) == len(all_dropped["intervals"]) == 0
    assert all_dropped["heartbeat_indexes"] == [] and all_dropped["baseline_refs"] == []


# -- AC7: baseline_refs reach the payload and the trace, for ST only ---------------------------------


def test_baseline_refs_are_aligned_and_only_on_st_metrics() -> None:
    channel = _ramp(1000)
    beats = [_beat(0, 100, 150, 200), _beat(1, None, 450, 500), _beat(2, 700, 2, 800)]
    # beat 2 has q = 2: its start is before the record, so x[q] is the reference.
    requested = [("II", name) for name, _ in ST_METRICS] + [
        ("II", "qrs_duration"),
        ("II", "r_amplitude"),
        ("II", "pr_interval"),
    ]
    results = compute_ecg_metrics(_signal(channel, 500), beats, requested)
    for name, _ms in ST_METRICS:
        payload = results[("II", name)]
        assert len(payload["baseline_refs"]) == len(payload["values"]) == len(payload["heartbeat_indexes"])
        assert payload["baseline_refs"] == [BASELINE_REF_PQ_WINDOW, BASELINE_REF_PQ_WINDOW, BASELINE_REF_QRS_ONSET]
    for name in ("qrs_duration", "r_amplitude", "pr_interval"):
        assert "baseline_refs" not in results[("II", name)]
    # The public per-metric functions keep the 4-tuple.
    for func in (metric_ST_deviation_J_point, metric_ST_deviation_60ms, metric_ST_deviation_80ms):
        assert len(func(_signal(channel, 500), beats, "II")) == 4


def test_a_real_st_trace_carries_baseline_refs_and_counts() -> None:
    channel = _ramp(1000)
    beats = [_beat(0, 100, 150, 200), _beat(1, None, 450, 500), _beat(2, 700, 2, 800)]
    graph = nx.DiGraph()
    graph.add_node("ste_j", type="ECG", ecg_feature={"name": "st_deviation_j_point", "lead": "II"})
    graph.add_node("amp", type="ECG", ecg_feature={"name": "r_amplitude", "lead": "II"})
    detector = AnomalyDetector(graph)
    ir = DelineationIR(beats=beats, lead_names=["II"], fs=500, signal_length=1000)
    st = detector.calculate_symptom_value("ste_j", {"II": channel}, 500, ir, include_trace=True)
    assert st["baseline_refs"] == [BASELINE_REF_PQ_WINDOW, BASELINE_REF_PQ_WINDOW, BASELINE_REF_QRS_ONSET]
    assert st["baseline_ref_counts"] == {BASELINE_REF_PQ_WINDOW: 2, BASELINE_REF_QRS_ONSET: 1}
    assert len(st["baseline_refs"]) == len(st["beat_ids"]) == len(st["value"])
    amp = detector.calculate_symptom_value("amp", {"II": channel}, 500, ir, include_trace=True)
    assert "baseline_refs" not in amp


# -- AC8: LUDB run_one reports the ref counts -----------------------------------------------------------


class _FakeDelineator:
    def __init__(self, beats: list[HeartbeatRecord] | None = None, *, boom: bool = False) -> None:
        self.beats = beats or []
        self.boom = boom

    def delineate(self, signal):
        if self.boom:
            raise RuntimeError("delineator failed")
        return signal, list(self.beats)


def _ludb_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ecgpipeline.paths as pathmod
    import evaluation.delineation_experiments as experiments

    datasets = tmp_path / "datasets"
    folder = datasets / "ludb" / "records" / "7"
    folder.mkdir(parents=True)
    label = {"dataset": "ludb", "record_id": "7", "fs": 500, "n_samples": 1000, "channels": ["II", "V1"], "diagnoses": []}
    (folder / "label.json").write_text(json.dumps(label), encoding="utf-8")
    np.save(folder / "signal.npy", np.stack([_ramp(1000), _ramp(1000) * 2]))
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(pathmod, "DATASETS_ROOT", datasets)
    monkeypatch.setattr(pathmod, "UPLOADED_ROOT", empty)
    monkeypatch.setattr(experiments, "DATASETS_ROOT", datasets)


def _run_one(tmp_path: Path, delineator: _FakeDelineator) -> dict:
    import evaluation.delineation_experiments as experiments

    graph = nx.DiGraph()
    graph.add_node("ste_j", type="ECG", ecg_feature={"name": "st_deviation_j_point", "lead": "II"})
    return experiments.run_one(
        "7",
        experiments.Condition(name="gt", delineator="GroundTruthLudb", offset_ms=0, seed=None),
        detector=AnomalyDetector(graph),
        graph_run_path=tmp_path / "Graph.graphml",
        delineator=delineator,
        restrict_to_annotated=False,
    )


def test_ludb_run_one_ref_count_total_equals_the_number_of_j_point_st_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ludb_root(tmp_path, monkeypatch)
    beats = [
        HeartbeatRecord(
            beat_id=0,
            boundary=BeatBoundary(0, 400),
            leads={
                "II": {"P_offsets": 100, "R_onsets": 150, "R_offsets": 200},
                "V1": {"R_onsets": 152, "R_offsets": 204},  # no P
            },
            anchor=150,
        ),
        HeartbeatRecord(
            beat_id=1,
            boundary=BeatBoundary(400, 800),
            leads={"II": {"R_onsets": 2, "R_offsets": 560}, "V1": {"R_onsets": 550}},  # V1: no J, dropped
            anchor=500,
        ),
    ]
    row = _run_one(tmp_path, _FakeDelineator(beats))
    assert row["error"] is None
    expected = compute_ecg_metrics(
        _signal(_ramp(1000), 500) | {"channels": {"II": _ramp(1000), "V1": _ramp(1000) * 2}},
        beats,
        [("II", "st_deviation_j_point"), ("V1", "st_deviation_j_point")],
    )
    n_values = sum(len(p["values"]) for p in expected.values())
    assert n_values == 3
    assert sum(row["st_baseline_ref_counts"].values()) == n_values
    assert row["st_baseline_ref_counts"] == {BASELINE_REF_PQ_WINDOW: 2, BASELINE_REF_QRS_ONSET: 1}


def test_ludb_run_one_ref_counts_are_empty_with_no_beat_and_null_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ludb_root(tmp_path, monkeypatch)
    assert _run_one(tmp_path, _FakeDelineator([]))["st_baseline_ref_counts"] == {}
    errored = _run_one(tmp_path, _FakeDelineator(boom=True))
    assert errored["error"]
    assert errored["st_baseline_ref_counts"] is None


# -- AC10: version pins and the app rule key -----------------------------------------------------------


def test_rule_logic_version_pin_and_the_app_rules_key_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.cache_keys as cache_keys
    import app.cache_resolve as cache_resolve
    import symptom_detection.signal_eval as signal_eval
    from app.reasoning_cache import _rules_key_for
    from symptom_detection.kleene_logic import RULE_LOGIC_VERSION

    assert RULE_LOGIC_VERSION == 3
    monkeypatch.setattr(cache_resolve, "delineation_key_for", lambda signal_id, strategy: "dk")
    monkeypatch.setattr(cache_resolve, "kb_hash_for", lambda graph_path: "kb")
    monkeypatch.setattr(signal_eval, "scripts_hash_for_graph", lambda path: "scripts")
    current = _rules_key_for("uploaded:x/y", "run/Graph.graphml", "NeurokitDwt", "values")
    monkeypatch.setattr(cache_keys, "RULE_LOGIC_VERSION", 2)
    master = _rules_key_for("uploaded:x/y", "run/Graph.graphml", "NeurokitDwt", "values")
    assert current != master
