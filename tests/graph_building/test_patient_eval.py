import networkx as nx
import numpy as np

from graph_building.GraphBuilder import GraphBuilder
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.patient_values import UNAVAILABLE, coerce_patient_value
from tests.graph_building.span_factory import quotes


def test_normalize_patient_datatype_accepts_graphml_bool_type():
    from symptom_detection.patient_values import normalize_patient_datatype

    assert normalize_patient_datatype(bool) == "bool"
    assert normalize_patient_datatype(float) == "number"
    assert normalize_patient_datatype("bool") == "bool"


def test_patient_traces_are_json_serializable():
    from fastapi.encoders import jsonable_encoder
    from pathlib import Path
    import tempfile

    from symptom_detection.graph_loading import load_graphml

    gb = GraphBuilder()
    gb.define_patient_node(
        "chest_pain",
        "bool",
        "pain",
        ["ECG_Emergency_Decision_Making/V1/1"],
        quote=quotes(gb, {"ECG_Emergency_Decision_Making/V1/1": "chest pain"}),
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "g.graphml"
        gb.save_graph(path)
        loaded = load_graphml(path)
    detector = AnomalyDetector(loaded)
    ev = detector._evaluate_patient("chest_pain", {"chest_pain": True}, {})
    jsonable_encoder(ev.as_trace_dict())
    assert ev.trace["datatype"] == "bool"
    assert coerce_patient_value(True, loaded.nodes["chest_pain"].get("datatype")) is True


def test_coerce_patient_value_casts_where_possible():
    assert coerce_patient_value(78, "number") == 78
    assert coerce_patient_value("78", "number") == 78
    assert coerce_patient_value("78.5", "number") == 78.5
    assert coerce_patient_value("true", "bool") is True
    assert coerce_patient_value("F", "string") == "F"
    assert coerce_patient_value("nope", "number") is UNAVAILABLE
    assert coerce_patient_value(None, "number") is UNAVAILABLE


def test_rule_formula_uses_subject_age():
    gb = GraphBuilder()
    gb.G.add_node("always_ecg", type="ECG", formula="1 > 0")
    gb.G.add_node("age", type="Patient", datatype="number", subject_key="age")
    gb.G.add_node("older", type="Diagnosis")
    gb.G.add_node(
        "age_rule",
        type="Rule",
        formula="always_ecg and age > 65",
    )
    gb.G.add_edge("always_ecg", "age_rule", relationship="triggers")
    gb.G.add_edge("age", "age_rule", relationship="triggers")
    gb.G.add_edge("age_rule", "older", relationship="results_in")
    detector = AnomalyDetector(gb.G)
    ir = type("IR", (), {"beats": []})()
    hit = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        subject={"age": 78},
    )
    assert "age_rule" in hit["satisfied_rules"]
    assert "older" in hit["resulting_diagnoses"]
    miss = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        subject={"age": 40},
    )
    assert "age_rule" not in miss["satisfied_rules"]
    missing = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        subject={},
    )
    assert "age_rule" not in missing["satisfied_rules"]


def test_patient_only_rule_stays_a_scalar_without_beat_ids():
    gb = GraphBuilder()
    gb.G.add_node(
        "acute_mi_biomarkers",
        type="Patient",
        datatype="bool",
        formula="troponin_rise and troponin_above",
    )
    gb.G.add_node("troponin_rise", type="Patient", datatype="bool", subject_key="troponin_rise")
    gb.G.add_node("troponin_above", type="Patient", datatype="bool", subject_key="troponin_above")
    gb.G.add_node("injury", type="Diagnosis")
    gb.G.add_node("rule_acute_myocardial_injury", type="Rule", formula="acute_mi_biomarkers")
    gb.G.add_edge("acute_mi_biomarkers", "rule_acute_myocardial_injury", relationship="triggers")
    gb.G.add_edge("rule_acute_myocardial_injury", "injury", relationship="results_in")
    detector = AnomalyDetector(gb.G)
    ir = type("IR", (), {"beats": []})()
    result = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        include_trace=True,
        subject={"troponin_rise": True, "troponin_above": True},
    )
    assert "rule_acute_myocardial_injury" in result["satisfied_rules"]
    traced = result["trace"]["rules"][0]
    assert traced["value"] is True
    assert traced["beat_ids"] == []
    assert traced["indexes"]["points"] == []
    assert traced["indexes"]["ranges"] == []


def test_patient_flag_gates_ecg_beats_and_child_rule_keeps_them():
    from symptom_detection.provenance import SymptomEvaluation

    g = nx.DiGraph()
    g.add_node("flag", type="Patient", datatype="bool", subject_key="flag")
    g.add_node("pattern", type="ECG", formula="1 > 0")
    g.add_node("beat_rule", type="Rule", formula="flag and pattern")
    g.add_node("parent_rule", type="Rule", formula="beat_rule")
    g.add_node("Dx", type="Diagnosis")
    g.add_edge("pattern", "beat_rule", relationship="triggers")
    g.add_edge("flag", "beat_rule", relationship="triggers")
    g.add_edge("beat_rule", "parent_rule", relationship="triggers")
    g.add_edge("parent_rule", "Dx", relationship="results_in")
    detector = AnomalyDetector(g)
    pattern = SymptomEvaluation(
        node_name="pattern",
        value=np.array([True, False, True]),
        indexes=np.array([], dtype=int),
        trace={"node_name": "pattern", "value": [True, False, True], "beat_ids": [0, 1, 2]},
        beat_ids=np.array([0, 1, 2]),
    )

    def fake_symptom(name, *args, **kwargs):
        if name == "pattern":
            return pattern
        raise AssertionError(name)

    detector._evaluate_symptom = fake_symptom  # type: ignore[method-assign]
    ir = type("IR", (), {"beats": []})()
    on = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        include_trace=True,
        subject={"flag": True},
    )
    by_name = {item["rule_name"]: item for item in on["trace"]["rules"]}
    assert by_name["beat_rule"]["beat_ids"] == [0, 1, 2]
    assert by_name["beat_rule"]["value"] == [True, False, True]
    assert by_name["parent_rule"]["beat_ids"] == [0, 1, 2]
    assert by_name["parent_rule"]["value"] == [True, False, True]

    off = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        include_trace=True,
        subject={"flag": False},
    )
    gated = {item["rule_name"]: item for item in off["trace"]["rules"]}
    assert gated["beat_rule"]["value"] == [False, False, False]
    assert gated["beat_rule"]["beat_ids"] == [0, 1, 2]
    assert "beat_rule" not in off["satisfied_rules"]


def test_subtype_of_does_not_make_a_diagnosis_fire():
    gb = GraphBuilder()
    gb.G.add_node("always_ecg", type="ECG", formula="1 > 0")
    gb.G.add_node("parent_dx", type="Diagnosis")
    gb.G.add_node("child_dx", type="Diagnosis")
    gb.G.add_node("other_dx", type="Diagnosis")
    gb.G.add_node("age_rule", type="Rule", formula="always_ecg")
    gb.G.add_edge("always_ecg", "age_rule", relationship="triggers", relation="triggers")
    gb.G.add_edge("age_rule", "parent_dx", relationship="results_in", relation="results_in")
    gb.G.add_edge("age_rule", "other_dx", relationship="subtype_of", relation="subtype_of")
    gb.G.add_edge("child_dx", "parent_dx", relationship="subtype_of", relation="subtype_of")
    detector = AnomalyDetector(gb.G)
    ir = type("IR", (), {"beats": []})()
    hit = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        include_trace=True,
    )
    assert hit["resulting_diagnoses"] == ["parent_dx"]
    traced = {item["rule_name"]: item for item in hit["trace"]["rules"]}
    assert traced["age_rule"]["resulting_diagnoses"] == ["parent_dx"]
