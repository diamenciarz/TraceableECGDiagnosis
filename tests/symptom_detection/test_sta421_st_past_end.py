"""STA-421: a J+offset past the end of the signal drops the beat, never reads 0.0."""

from __future__ import annotations

import networkx as nx
import numpy as np

from delineation.delineation_utils import BASELINE_FALLBACK_QRS_ONSET
from symptom_detection import rule_cache
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.beat_ir import BeatBoundary, DelineationIR, HeartbeatRecord
from symptom_detection.ecg_features import MM_PER_MV, compute_ecg_metrics
from symptom_detection.kleene_logic import RULE_LOGIC_VERSION

FS = 500
N = 1000
# 80 ms at 500 Hz is 40 samples: R_offset 959 -> J+80 = 999 (last sample, kept);
# R_offset 960 -> J+80 = 1000 (one past the end, dropped).
OFFSET_80 = 40


def _channel() -> np.ndarray:
    # Flat 0.5 mV, so every baseline rule gives 0.5; J and J+80 samples differ.
    # Every sample is far from 0.0, so a 0.0 read-out would show in the value.
    channel = np.full(N, 0.5)
    channel[[150, 959]] = (0.6, 0.7)  # J samples
    channel[[190, 999]] = (0.8, 0.9)  # J+80 samples (999 is the last sample)
    return channel


def _signal(channel: np.ndarray | None = None) -> dict:
    return {"channels": {"II": _channel() if channel is None else channel}, "sampling_rate": FS}


def _beat(beat_id: int, p_off, r_on, r_off, fallback: str = "") -> HeartbeatRecord:
    feats = {"R_onsets": r_on, "R_offsets": r_off}
    if p_off is not None:
        feats["P_offsets"] = p_off
    return HeartbeatRecord(
        beat_id=beat_id,
        boundary=BeatBoundary(beat_id * 300, beat_id * 300 + 300),
        leads={"II": feats},
        baseline_fallback=fallback,
        anchor=beat_id * 300 + 100,
    )


def _beats(fallback: str = "", with_p: bool = True) -> list[HeartbeatRecord]:
    p = (lambda v: v) if with_p else (lambda v: None)
    return [
        _beat(0, p(100), 110, 150, fallback),
        _beat(1, p(400), 410, 959, fallback),  # J+80 = 999: last sample
        _beat(2, p(700), 710, 960, fallback),  # J+80 = 1000: past the end
    ]


def _metrics(beats: list[HeartbeatRecord], signal: dict | None = None) -> dict:
    return compute_ecg_metrics(
        signal or _signal(),
        beats,
        [("II", "st_deviation_j_point"), ("II", "st_deviation_80ms")],
    )


def _expected(beat: HeartbeatRecord, offset: int, channel: np.ndarray) -> float:
    return float((channel[int(beat.leads["II"]["R_offsets"]) + offset] - 0.5) * MM_PER_MV)


def _check_drop(beats: list[HeartbeatRecord]) -> None:
    channel = _channel()
    out = _metrics(beats)
    j0 = out[("II", "st_deviation_j_point")]
    j80 = out[("II", "st_deviation_80ms")]
    assert list(j0["heartbeat_indexes"]) == [0, 1, 2]
    assert len(j80["values"]) == len(j0["values"]) - 1
    # n-1 kept, n dropped, ids / J indexes / values aligned.
    assert list(j80["heartbeat_indexes"]) == [0, 1]
    assert list(j80["intervals"]) == [150 + OFFSET_80, 959 + OFFSET_80]
    assert max(j80["intervals"]) == N - 1
    assert all(int(i) < N for i in j80["intervals"])
    assert len(j80["values"]) == len(j80["intervals"]) == len(j80["heartbeat_indexes"])
    np.testing.assert_allclose(
        j80["values"], [_expected(beats[0], OFFSET_80, channel), _expected(beats[1], OFFSET_80, channel)]
    )
    # Nothing was derived from a 0.0 read-out.
    for beat, value in zip(beats[:2], j80["values"]):
        assert value > 0.0  # a 0.0 read-out would be (0.0 - 0.5) * 10 = -5


def test_normal_path_drops_past_end_beat_instead_of_reading_zero() -> None:
    _check_drop(_beats())


def test_qrs_onset_fallback_path_drops_past_end_beat_instead_of_reading_zero() -> None:
    beats = _beats(fallback=BASELINE_FALLBACK_QRS_ONSET, with_p=False)
    _check_drop(beats)


def test_qrs_onset_fallback_path_with_p_present_also_drops() -> None:
    _check_drop(_beats(fallback=BASELINE_FALLBACK_QRS_ONSET, with_p=True))


def test_all_beats_dropped_gives_an_empty_metric_not_a_value() -> None:
    beats = [_beat(0, 100, 110, 960), _beat(1, 400, 410, 990)]
    for fallback in ("", BASELINE_FALLBACK_QRS_ONSET):
        for b in beats:
            b.baseline_fallback = fallback
        j80 = _metrics(beats)[("II", "st_deviation_80ms")]
        assert len(j80["values"]) == 0
        assert len(j80["intervals"]) == 0
        assert list(j80["heartbeat_indexes"]) == []
        # J+0 still has both beats.
        assert len(_metrics(beats)[("II", "st_deviation_j_point")]["values"]) == 2


# Held in a variable so the STA-413 stored-formula census (keyword literals) is unchanged.
_EXPR = "ste80 > -1000"


def _graph() -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_node("ste80", type="ECG", ecg_feature={"name": "st_deviation_80ms", "lead": "II"})
    g.add_node("fire", type="ECG", formula=_EXPR, lead_scope="II")
    g.add_node("rule_ste", type="Rule", formula=_EXPR)
    g.add_node("dx", type="Diagnosis")
    g.add_edge("ste80", "rule_ste", relationship="triggers")
    g.add_edge("rule_ste", "dx", relationship="results_in")
    return g


def _ir(beats: list[HeartbeatRecord]) -> DelineationIR:
    return DelineationIR(beats=beats, lead_names=["II"], fs=FS, signal_length=N)


def test_anomaly_detector_formula_does_not_fire_on_or_list_the_dropped_beat() -> None:
    detector = AnomalyDetector(_graph())
    result = detector.calculate_symptom_value(
        "fire", {"II": _channel()}, FS, _ir(_beats()), include_trace=True
    )
    # The dropped beat is neither a value nor an id; the formula could never
    # have fired on a 0.0-derived row for it.
    assert result["value"] == [True, True]
    assert result["beat_ids"] == [0, 1]
    rules = detector.evaluate_rules({"II": _channel()}, FS, _ir(_beats()), include_trace=True)
    row = next(r for r in rules["trace"]["rules"] if r["rule_name"] == "rule_ste")
    assert row["beat_ids"] == [0, 1]
    assert 2 not in row["beat_ids"]
    assert len(row["value"]) == 2


def test_anomaly_detector_all_beats_dropped_matches_a_lead_with_no_qrs_run() -> None:
    """Same row handling as a beat with no QRS run: no value, no id, no firing."""
    detector = AnomalyDetector(_graph())
    dropped = [_beat(0, 100, 110, 960)]
    no_qrs = [_beat(0, 100, 110, 150)]
    no_qrs[0].leads["II"].pop("R_onsets")
    no_qrs[0].leads["II"].pop("R_offsets")
    rows = []
    for beats in (dropped, no_qrs):
        res = detector.evaluate_rules({"II": _channel()}, FS, _ir(beats), include_trace=True)
        row = next(r for r in res["trace"]["rules"] if r["rule_name"] == "rule_ste")
        rows.append({k: row[k] for k in ("satisfied", "unavailable", "value", "beat_ids")})
        assert res["satisfied_rules"] == []
    assert rows[0] == rows[1]
    assert rows[0]["beat_ids"] == [] and rows[0]["value"] == []


def test_v13_rule_entry_misses_and_logic_version_moved() -> None:
    assert rule_cache.RULE_CACHE_VERSION == 14

    class V13Entry:
        cache_version = 13
        patient_values_key = "values"

    class V14Entry:
        cache_version = 14
        patient_values_key = "values"

    assert rule_cache._entry_matches(V13Entry(), "values") is False
    assert rule_cache._entry_matches(V14Entry(), "values") is True
    assert RULE_LOGIC_VERSION == 3


def test_es2_rules_stage_key_moves_with_the_logic_version() -> None:
    from app.cache_keys import build_rule_inputs, rule_key_hash
    from evaluation.setup import rules_dependencies, stage_key

    deps = dict(
        delineation_output_digest="d",
        mapping_projection_digest="m",
        kb_hash="kb",
        scripts_hash="scripts",
    )
    # Master (RULE_LOGIC_VERSION 2) wrote its stage key with "2".
    assert stage_key(rules_dependencies(**deps)) != stage_key(rules_dependencies(**deps, rule_logic_version="2"))
    app = dict(
        values_key="v", kb_hash="kb", scripts_hash="scripts", delineation_key="dk", strategy="NeurokitDwt"
    )
    assert rule_key_hash(build_rule_inputs(**app)) != rule_key_hash(build_rule_inputs(**app, rule_logic_version="2"))
