import networkx as nx
import numpy as np

from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.beat_ir import (
    BeatBoundary,
    HeartbeatRecord,
    build_delineation_ir,
    build_ir_from_heartbeat_records,
)
from symptom_detection.provenance import SymptomEvaluation


def test_join_components_on_beat_id_intersection():
    detector = AnomalyDetector(graph=nx.DiGraph())
    a = SymptomEvaluation(
        node_name="a",
        value=np.array([1.0, 2.0, 3.0]),
        indexes=np.array([10, 20, 30]),
        trace={"lead": "II"},
        beat_ids=np.array([0, 1, 2]),
    )
    b = SymptomEvaluation(
        node_name="b",
        value=np.array([10.0, 30.0]),
        indexes=np.array([11, 31]),
        trace={"lead": "II"},
        beat_ids=np.array([0, 2]),
    )
    aligned, common = detector._join_components_on_beat_id({"a": a, "b": b})
    assert list(common) == [0, 2]
    np.testing.assert_array_equal(aligned["a"][0], [1.0, 3.0])
    np.testing.assert_array_equal(aligned["b"][0], [10.0, 30.0])


def test_join_includes_empty_array_and_forces_empty_intersection():
    """Regression: empty metric must not leave formulas with shapes (n,) vs (0,)."""
    detector = AnomalyDetector(graph=nx.DiGraph())
    a = SymptomEvaluation(
        node_name="a",
        value=np.array([1.0, 2.0, 3.0, 4.0]),
        indexes=np.array([10, 20, 30, 40]),
        trace={"lead": "II"},
        beat_ids=np.array([0, 1, 2, 3]),
    )
    b = SymptomEvaluation(
        node_name="b",
        value=np.array([], dtype=float),
        indexes=np.array([], dtype=int),
        trace={"lead": "V2"},
        beat_ids=np.array([], dtype=int),
    )
    aligned, common = detector._join_components_on_beat_id({"a": a, "b": b})
    assert list(common) == []
    assert aligned["a"][0].shape == (0,)
    assert aligned["b"][0].shape == (0,)

    values, _ = detector.evaluate_formula(
        "a > 0 and b > 0",
        {"a": aligned["a"], "b": aligned["b"]},
    )
    assert isinstance(values, np.ndarray)
    assert values.shape == (0,)


def test_formula_evaluation_uses_beat_intersection():
    g = nx.DiGraph()
    g.add_node(
        "amp_a",
        type="ECG",
        ecg_feature={"name": "p_amplitude", "lead": "II"},
    )
    g.add_node(
        "amp_b",
        type="ECG",
        ecg_feature={"name": "r_amplitude", "lead": "II"},
    )
    g.add_node(
        "both_high",
        type="ECG",
        formula="amp_a > 0.15 and amp_b > 0.5",
        lead_scope="II",
    )
    # Rule so evaluate_rules path is optional; test calculate_symptom_value
    detector = AnomalyDetector(g)

    fs = 500
    n = 4000
    ecg = {"II": np.zeros(n)}
    # P peaks amplitudes
    ecg["II"][120] = 0.2
    ecg["II"][2120] = 0.1  # below threshold
    # R peaks
    ecg["II"][200] = 1.0
    ecg["II"][2200] = 1.0

    delineations = {
        "II": {
            "P_onsets": np.array([100.0, 2100.0]),
            "P_offsets": np.array([140.0, 2140.0]),
            "P_peaks": np.array([120.0, 2120.0]),
            "R_onsets": np.array([180.0, 2180.0]),
            "R_peaks": np.array([200.0, 2200.0]),
            "R_offsets": np.array([230.0, 2230.0]),
            "T_offsets": np.array([400.0, 2400.0]),
            "mean_RR": 2000.0,
        }
    }
    ir = build_delineation_ir(delineations, fs=fs, signal_length=n)
    result = detector.calculate_symptom_value(
        "both_high",
        ecg,
        fs,
        ir,
        include_trace=True,
    )
    values = result["value"]
    assert isinstance(values, list)
    # Beat0: P=0.2>0.15 and R=1>0.5 -> True; Beat1: P=0.1 -> False
    assert True in values
    assert False in values
    assert result.get("beat_ids") == [0, 1]


def _ii_delineations(n: int = 4000):
    return {
        "II": {
            "P_onsets": np.array([100.0, 2100.0]),
            "P_offsets": np.array([140.0, 2140.0]),
            "P_peaks": np.array([120.0, 2120.0]),
            "R_onsets": np.array([180.0, 2180.0]),
            "R_peaks": np.array([200.0, 2200.0]),
            "R_offsets": np.array([230.0, 2230.0]),
            "T_offsets": np.array([400.0, 2400.0]),
            "mean_RR": 2000.0,
        }
    }, n


def test_metric_trace_includes_delineation_features_for_st_deviation_j_point():
    g = nx.DiGraph()
    g.add_node(
        "ste_j_ii",
        type="ECG",
        ecg_feature={"name": "st_deviation_j_point", "lead": "II"},
    )
    detector = AnomalyDetector(g)
    fs = 500
    delineations, n = _ii_delineations()
    ecg = {"II": np.zeros(n)}
    ir = build_delineation_ir(delineations, fs=fs, signal_length=n)
    result = detector.calculate_symptom_value(
        "ste_j_ii",
        ecg,
        fs,
        ir,
        include_trace=True,
    )
    assert result["lead"] == "II"
    assert result["delineation_features"] == ["P_offsets", "R_onsets", "R_offsets"]


def test_amplitude_metric_trace_includes_peak_feature():
    g = nx.DiGraph()
    g.add_node(
        "amp_a",
        type="ECG",
        ecg_feature={"name": "p_amplitude", "lead": "II"},
    )
    detector = AnomalyDetector(g)
    fs = 500
    delineations, n = _ii_delineations()
    ecg = {"II": np.zeros(n)}
    ecg["II"][120] = 0.2
    ecg["II"][2120] = 0.1
    ir = build_delineation_ir(delineations, fs=fs, signal_length=n)
    result = detector.calculate_symptom_value(
        "amp_a",
        ecg,
        fs,
        ir,
        include_trace=True,
    )
    assert result["delineation_features"] == ["P_peaks"]


def test_formula_with_one_empty_metric_does_not_broadcast_error():
    g = nx.DiGraph()
    g.add_node(
        "amp_a",
        type="ECG",
        ecg_feature={"name": "p_amplitude", "lead": "II"},
    )
    g.add_node(
        "amp_b",
        type="ECG",
        ecg_feature={"name": "p_amplitude", "lead": "V2"},
    )
    g.add_node(
        "both",
        type="ECG",
        formula="amp_a > 0.1 and amp_b > 0.1",
        lead_scope="derived",
    )
    detector = AnomalyDetector(g)
    fs = 500
    n = 4000
    ecg = {"II": np.zeros(n), "V2": np.zeros(n)}
    ecg["II"][120] = 0.2
    ecg["II"][2120] = 0.2
    # V2 has no P peaks → empty amp_b
    delineations = {
        "II": {
            "P_onsets": np.array([100.0, 2100.0]),
            "P_offsets": np.array([140.0, 2140.0]),
            "P_peaks": np.array([120.0, 2120.0]),
            "R_onsets": np.array([180.0, 2180.0]),
            "R_peaks": np.array([200.0, 2200.0]),
            "R_offsets": np.array([230.0, 2230.0]),
            "T_offsets": np.array([400.0, 2400.0]),
            "mean_RR": 2000.0,
        },
        "V2": {
            "R_peaks": np.array([200.0, 2200.0]),
            "T_offsets": np.array([400.0, 2400.0]),
            "P_onsets": np.array([100.0, 2100.0]),
            "mean_RR": 2000.0,
        },
    }
    ir = build_delineation_ir(delineations, fs=fs, signal_length=n)
    result = detector.calculate_symptom_value("both", ecg, fs, ir, include_trace=True)
    values = result["value"]
    assert values == [] or values is False or (
        isinstance(values, list) and all(v is False or v is None for v in values)
    )


def test_formula_needing_p_wave_skips_beat_without_p():
    g = nx.DiGraph()
    g.add_node(
        "amp_p",
        type="ECG",
        ecg_feature={"name": "p_amplitude", "lead": "II"},
    )
    g.add_node(
        "amp_r",
        type="ECG",
        ecg_feature={"name": "r_amplitude", "lead": "II"},
    )
    g.add_node(
        "both",
        type="ECG",
        formula="amp_p > 0.15 and amp_r > 0.5",
        lead_scope="II",
    )
    detector = AnomalyDetector(g)
    fs = 500
    n = 4000
    ecg = {"II": np.zeros(n)}
    ecg["II"][120] = 0.2
    ecg["II"][200] = 1.0
    ecg["II"][1200] = 1.1
    ecg["II"][2120] = 0.2
    ecg["II"][2200] = 1.0
    beats = [
        HeartbeatRecord(
            beat_id=0,
            boundary=BeatBoundary(0, 800),
            leads={
                "II": {
                    "P_peaks": 120,
                    "R_peaks": 200,
                    "T_offsets": 400,
                }
            },
        ),
        HeartbeatRecord(
            beat_id=1,
            boundary=BeatBoundary(800, 1800),
            leads={
                "II": {
                    "R_peaks": 1200,
                    "T_offsets": 1400,
                }
            },
        ),
        HeartbeatRecord(
            beat_id=2,
            boundary=BeatBoundary(1800, 4000),
            leads={
                "II": {
                    "P_peaks": 2120,
                    "R_peaks": 2200,
                    "T_offsets": 2400,
                }
            },
        ),
    ]
    ir = build_ir_from_heartbeat_records(beats, fs=fs, lead_names=["II"], signal_length=n)
    result = detector.calculate_symptom_value("both", ecg, fs, ir, include_trace=True)
    assert result.get("beat_ids") == [0, 2]
    values = np.asarray(result["value"])
    assert values.shape == (2,)
    assert not np.isnan(values.astype(float)).any()
    np.testing.assert_array_equal(values, [True, True])


def test_evaluate_rules_traces_unsatisfied_rules_with_symptom_values():
    g = nx.DiGraph()
    g.add_node("always", type="ECG", formula="1 > 0")
    g.add_node("never", type="ECG", formula="1 < 0")
    g.add_node("active_rule", type="Rule", formula="always")
    g.add_node("inactive_rule", type="Rule", formula="never")
    g.add_node("Dx", type="Diagnosis")
    g.add_edge("always", "active_rule", relationship="triggers")
    g.add_edge("never", "inactive_rule", relationship="triggers")
    g.add_edge("active_rule", "Dx", relationship="results_in")
    g.add_edge("inactive_rule", "Dx", relationship="results_in")

    detector = AnomalyDetector(g)
    ir = build_ir_from_heartbeat_records([], fs=500, signal_length=10, lead_names=["II"])
    result = detector.evaluate_rules(
        {"II": np.zeros(10)},
        500,
        ir,
        include_trace=True,
    )

    assert result["satisfied_rules"] == ["active_rule"]
    assert result["trace"]["scope"] == "all_rules"
    by_name = {item["rule_name"]: item for item in result["trace"]["rules"]}
    assert set(by_name) == {"active_rule", "inactive_rule"}
    assert by_name["active_rule"]["satisfied"] is True
    assert by_name["active_rule"]["formula"] == "always"
    assert "indexes" in by_name["active_rule"]
    assert by_name["inactive_rule"]["satisfied"] is False
    assert by_name["inactive_rule"]["formula"] == "never"
    assert by_name["inactive_rule"]["triggered_symptoms"][0]["node_name"] == "never"
    assert by_name["inactive_rule"]["triggered_symptoms"][0]["value"] is False


def test_join_keeps_bounding_range_indexes_when_not_per_beat():
    """Regression: same-lead formulas store one [lo, hi] range, not one row per beat."""
    detector = AnomalyDetector(graph=nx.DiGraph())
    combo = SymptomEvaluation(
        node_name="combo",
        value=np.array([True, False, True]),
        indexes=np.array([[10, 40]]),
        trace={"lead": "II"},
        beat_ids=np.array([0, 1, 2]),
    )
    extra = SymptomEvaluation(
        node_name="extra",
        value=np.array([True, True]),
        indexes=np.array([11, 31]),
        trace={"lead": "II"},
        beat_ids=np.array([0, 2]),
    )
    aligned, common = detector._join_components_on_beat_id({"combo": combo, "extra": extra})
    assert list(common) == [0, 2]
    np.testing.assert_array_equal(aligned["combo"][0], [True, True])
    np.testing.assert_array_equal(aligned["combo"][1], [[10, 40]])
    np.testing.assert_array_equal(aligned["extra"][0], [True, True])
    np.testing.assert_array_equal(aligned["extra"][1], [11, 31])


def test_nested_same_lead_formula_does_not_crash_on_bounding_indexes():
    g = nx.DiGraph()
    g.add_node("amp_a", type="ECG", ecg_feature={"name": "p_amplitude", "lead": "II"})
    g.add_node("amp_b", type="ECG", ecg_feature={"name": "r_amplitude", "lead": "II"})
    g.add_node(
        "both_high",
        type="ECG",
        formula="amp_a > 0.05 and amp_b > 0.5",
        lead_scope="derived",
    )
    g.add_node(
        "confirmed",
        type="ECG",
        formula="both_high and amp_b > 0.5",
        lead_scope="derived",
    )
    detector = AnomalyDetector(g)
    fs = 500
    delineations, n = _ii_delineations()
    ecg = {"II": np.zeros(n)}
    ecg["II"][120] = 0.2
    ecg["II"][200] = 1.0
    ecg["II"][2120] = 0.2
    ecg["II"][2200] = 1.0
    ir = build_delineation_ir(delineations, fs=fs, signal_length=n)
    result = detector.calculate_symptom_value("confirmed", ecg, fs, ir, include_trace=True)
    values = np.asarray(result["value"])
    assert values.size == 2
    assert result.get("beat_ids") == [0, 1]


def test_single_child_formula_inherits_child_lead_and_indexes():
    g = nx.DiGraph()
    g.add_node(
        "ste_j_ii",
        type="ECG",
        ecg_feature={"name": "st_deviation_j_point", "lead": "II"},
    )
    g.add_node(
        "ste_ii_ok",
        type="ECG",
        formula="ste_j_ii >= -0.05",
        lead_scope="derived",
    )
    detector = AnomalyDetector(g)
    fs = 500
    delineations, n = _ii_delineations()
    ecg = {"II": np.zeros(n)}
    ir = build_delineation_ir(delineations, fs=fs, signal_length=n)
    child = detector.calculate_symptom_value("ste_j_ii", ecg, fs, ir, include_trace=True)
    parent = detector.calculate_symptom_value("ste_ii_ok", ecg, fs, ir, include_trace=True)
    assert parent["lead"] == "II"
    assert parent["indexes"] == child["indexes"]
