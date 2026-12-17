"""Case builder evaluability and fingerprints (STA-114 / R4)."""

from __future__ import annotations

import networkx as nx

from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS, DELINEATION_OK_STATUS
from reasoning.case_builder import (
    MATH_STATUS_ABSENT,
    MATH_STATUS_PENDING,
    MATH_STATUS_PRESENT,
    RULE_STATUS_NOT_EVALUABLE,
    RULE_STATUS_NOT_FIRED,
    RULE_STATUS_FIRED,
    build_case_store,
    candidate_math_status,
    missing_patient_for_math,
)


def _beats(n: int, *, fs: int = 500) -> list[dict]:
    return [
        {"ordinal": i, "r_peak_sample": 100 * (i + 1), "time_s": (i + 1) * 0.2}
        for i in range(n)
    ]


def _ecg_rule(
    rule_name: str,
    diagnosis: str,
    *,
    feature: str = "ST_deviation_J_point_lead_V3",
    satisfied: bool = False,
    values: list[float] | None = None,
    flags: list[bool] | None = None,
) -> dict:
    n = 3
    values = values if values is not None else [0.1, 0.2, 0.3]
    flags = flags if flags is not None else [False, False, False]
    return {
        "rule_name": rule_name,
        "satisfied": satisfied,
        "resulting_diagnoses": [diagnosis],
        "value": flags,
        "beat_ids": list(range(n)),
        "triggered_symptoms": [
            {
                "node_name": feature,
                "value": values,
                "beat_ids": list(range(n)),
                "components": [],
            }
        ],
    }


def _three_dx_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    for dx in ("STEMI", "Long_QT", "Right_Bundle_Branch_Block"):
        graph.add_node(dx, type="Diagnosis")
    graph.add_node("ST_deviation_J_point_lead_V3", type="ECG")
    graph.add_node("qrs_duration_lead_V1", type="ECG")
    graph.add_node("qt_interval_lead_V2", type="ECG")
    graph.add_node("stemi_rule", type="Rule")
    graph.add_node("long_qt_rule", type="Rule")
    graph.add_node("rbbb_rule", type="Rule")
    graph.add_edge("ST_deviation_J_point_lead_V3", "stemi_rule", relationship="triggers")
    graph.add_edge("stemi_rule", "STEMI", relationship="results_in")
    graph.add_edge("qt_interval_lead_V2", "long_qt_rule", relationship="triggers")
    graph.add_edge("long_qt_rule", "Long_QT", relationship="results_in")
    graph.add_edge("qrs_duration_lead_V1", "rbbb_rule", relationship="triggers")
    graph.add_edge("rbbb_rule", "Right_Bundle_Branch_Block", relationship="results_in")
    return graph


def test_zero_beat_window_marks_ecg_rules_not_evaluable():
    graph = _three_dx_graph()
    visualization = [
        _ecg_rule("stemi_rule", "STEMI", feature="ST_deviation_J_point_lead_V3"),
        _ecg_rule("long_qt_rule", "Long_QT", feature="qt_interval_lead_V2"),
        _ecg_rule("rbbb_rule", "Right_Bundle_Branch_Block", feature="qrs_duration_lead_V1"),
    ]
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=[],
        signal_id="uploaded:staff_iii/039c",
    )
    assert case["evaluability"]["analysable_beats"] == 0
    assert any("0 analysable beats" in fact for fact in case["evaluability"]["case_facts"])
    rules = case["evaluability"]["rules"]
    assert set(rules) == {"stemi_rule", "long_qt_rule", "rbbb_rule"}
    for meta in rules.values():
        assert meta["ecg_dependent"] is True
        assert meta["status"] == RULE_STATUS_NOT_EVALUABLE
        assert meta["analysable_beats"] == 0


def test_missing_stored_quotes_not_in_case_facts():
    graph = _three_dx_graph()
    visualization = [_ecg_rule("stemi_rule", "STEMI")]
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=_beats(3),
        node_history=None,
    )
    facts = case["evaluability"]["case_facts"]
    assert not any("quote" in str(fact).lower() for fact in facts)


def test_case_facts_list_uploaded_documents():
    graph = _three_dx_graph()
    empty = build_case_store(graph, visualization=[], beats=_beats(1), documents=[])
    assert "no uploaded documents for this case" in empty["evaluability"]["case_facts"]
    assert empty["evaluability"]["documents"] == []

    docs = [
        {"name": "note-01", "link": "documents/note-01.txt"},
        {"name": "note-02", "link": "documents/note-02.txt"},
    ]
    filled = build_case_store(graph, visualization=[], beats=_beats(1), documents=docs)
    facts = filled["evaluability"]["case_facts"]
    assert "no uploaded documents for this case" not in facts
    assert [item["name"] for item in filled["evaluability"]["documents"]] == ["note-01", "note-02"]


def test_per_diagnosis_fingerprints_are_stored():
    graph = _three_dx_graph()
    visualization = [
        _ecg_rule("stemi_rule", "STEMI", satisfied=False),
        _ecg_rule("long_qt_rule", "Long_QT", satisfied=False),
    ]
    case = build_case_store(graph, visualization=visualization, beats=_beats(3))
    fps = case["fingerprints"]
    assert set(fps) == {"STEMI", "Long_QT", "Right_Bundle_Branch_Block"}
    assert all(isinstance(value, str) and len(value) == 64 for value in fps.values())
    assert len(set(fps.values())) == len(fps)


def test_evaluable_rule_distinguishes_not_fired_from_not_evaluable():
    graph = _three_dx_graph()
    visualization = [_ecg_rule("stemi_rule", "STEMI", satisfied=False)]
    case = build_case_store(graph, visualization=visualization, beats=_beats(3))
    stemi = case["evaluability"]["rules"]["stemi_rule"]
    assert stemi["analysable_beats"] == 3
    assert stemi["status"] == RULE_STATUS_NOT_FIRED

    broken = dict(visualization[0])
    broken["missing_inputs"] = ["ST_deviation_J_point_lead_V3"]
    case_broken = build_case_store(graph, visualization=[broken], beats=_beats(3))
    assert case_broken["evaluability"]["rules"]["stemi_rule"]["status"] == RULE_STATUS_NOT_EVALUABLE


def test_noisy_leads_from_trace_flags_and_missing_values():
    graph = _three_dx_graph()
    noisy = _ecg_rule("stemi_rule", "STEMI", feature="ST_deviation_J_point_lead_V3")
    noisy["triggered_symptoms"][0]["noisy"] = True
    missing = _ecg_rule("rbbb_rule", "Right_Bundle_Branch_Block", feature="qrs_duration_lead_V1")
    missing["triggered_symptoms"][0]["value"] = [None, None, None]
    case = build_case_store(
        graph,
        visualization=[noisy, missing],
        beats=_beats(3),
        labels={"channels": ["I", "II", "V1", "V3"]},
    )
    leads = case["evaluability"]["noisy_leads"]
    assert "V3 noisy" in leads
    assert "V1 missing" in leads
    facts = case["evaluability"]["case_facts"]
    assert any("noisy or unusable leads" in fact and "V3" in fact for fact in facts)


def test_recording_scoped_fired_rule_is_present_without_active_beats():
    graph = nx.DiGraph()
    graph.add_node("acute_myocardial_infarction", type="Diagnosis")
    graph.add_node("troponin", type="Patient")
    graph.add_node("ami_troponin_rule", type="Rule", formula="troponin > 0.04")
    graph.add_edge("troponin", "ami_troponin_rule", relationship="triggers")
    graph.add_edge("ami_troponin_rule", "acute_myocardial_infarction", relationship="results_in")
    visualization = [
        {
            "rule_name": "ami_troponin_rule",
            "satisfied": True,
            "resulting_diagnoses": ["acute_myocardial_infarction"],
            "value": True,
            "beat_ids": [],
            "formula": "troponin > 0.04",
            "triggered_symptoms": [
                {"node_name": "troponin", "value": 1.2, "beat_ids": [], "components": []}
            ],
        }
    ]
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels={"patient_values": {"troponin": 1.2}},
    )
    cand = next(item for item in case["candidates"] if item["id"] == "acute_myocardial_infarction")
    assert cand["active_ordinals"] == []
    assert cand["math_status"] == "present"
    assert candidate_math_status(case, "acute_myocardial_infarction") == "present"

    unfired = dict(visualization[0])
    unfired["satisfied"] = False
    unfired["value"] = False
    unfired["triggered_symptoms"] = [
        {"node_name": "troponin", "value": 0.01, "beat_ids": [], "components": []}
    ]
    absent = build_case_store(
        graph,
        visualization=[unfired],
        beats=_beats(3),
        labels={"patient_values": {"troponin": 0.01}},
    )
    absent_cand = next(
        item for item in absent["candidates"] if item["id"] == "acute_myocardial_infarction"
    )
    assert absent_cand["active_ordinals"] == []
    assert absent_cand["math_status"] == "absent"


def _ami_patient_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("acute_myocardial_infarction", type="Diagnosis")
    graph.add_node("troponin", type="Patient")
    graph.add_node("ami_troponin_rule", type="Rule", formula="troponin > 0.04")
    graph.add_edge("troponin", "ami_troponin_rule", relationship="triggers")
    graph.add_edge("ami_troponin_rule", "acute_myocardial_infarction", relationship="results_in")
    return graph


def _ami_patient_rule(*, satisfied: bool | None, missing: bool) -> dict:
    if missing:
        return {
            "rule_name": "ami_troponin_rule",
            "satisfied": False,
            "unavailable": True,
            "resulting_diagnoses": ["acute_myocardial_infarction"],
            "value": None,
            "beat_ids": [],
            "formula": "troponin > 0.04",
            "missing_inputs": ["troponin"],
            "triggered_symptoms": [
                {
                    "node_name": "troponin",
                    "value": None,
                    "available": False,
                    "missing_patient": True,
                    "beat_ids": [],
                    "components": [],
                }
            ],
        }
    return {
        "rule_name": "ami_troponin_rule",
        "satisfied": bool(satisfied),
        "unavailable": False,
        "resulting_diagnoses": ["acute_myocardial_infarction"],
        "value": bool(satisfied),
        "beat_ids": [],
        "formula": "troponin > 0.04",
        "triggered_symptoms": [
            {
                "node_name": "troponin",
                "value": 1.2 if satisfied else 0.01,
                "beat_ids": [],
                "components": [],
            }
        ],
    }


def pending_ami_case():
    graph = _ami_patient_graph()
    visualization = [_ami_patient_rule(satisfied=None, missing=True)]
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels={"patient_values": {}},
    )
    return graph, visualization, case


def test_missing_patient_only_is_pending_then_resolves():
    graph, visualization, case = pending_ami_case()
    cand = next(item for item in case["candidates"] if item["id"] == "acute_myocardial_infarction")
    assert cand["math_status"] == MATH_STATUS_PENDING
    assert candidate_math_status(case, "acute_myocardial_infarction") == MATH_STATUS_PENDING
    assert "troponin" in cand["missing_patient"]
    assert missing_patient_for_math(case, "acute_myocardial_infarction") == ["troponin"]
    assert "troponin" in case["evaluability"]["patient_fields"]["missing"]

    present = build_case_store(
        graph,
        visualization=[_ami_patient_rule(satisfied=True, missing=False)],
        beats=_beats(3),
        labels={"patient_values": {"troponin": 1.2}},
    )
    present_cand = next(
        item for item in present["candidates"] if item["id"] == "acute_myocardial_infarction"
    )
    assert present_cand["math_status"] == MATH_STATUS_PRESENT
    assert candidate_math_status(present, "acute_myocardial_infarction") == MATH_STATUS_PRESENT

    absent = build_case_store(
        graph,
        visualization=[_ami_patient_rule(satisfied=False, missing=False)],
        beats=_beats(3),
        labels={"patient_values": {"troponin": 0.01}},
    )
    absent_cand = next(
        item for item in absent["candidates"] if item["id"] == "acute_myocardial_infarction"
    )
    assert absent_cand["math_status"] == MATH_STATUS_ABSENT
    assert candidate_math_status(absent, "acute_myocardial_infarction") == MATH_STATUS_ABSENT


def test_fired_rule_status():
    graph = _three_dx_graph()
    rule = _ecg_rule(
        "stemi_rule",
        "STEMI",
        satisfied=True,
        flags=[True, True, True],
    )
    case = build_case_store(graph, visualization=[rule], beats=_beats(3))
    assert case["evaluability"]["rules"]["stemi_rule"]["status"] == RULE_STATUS_FIRED


def test_delineation_missing_note_replaces_zero_beats_fact():
    graph = _three_dx_graph()
    visualization = [_ecg_rule("stemi_rule", "STEMI")]
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=[],
        delineation_status=DELINEATION_MISSING_STATUS,
    )
    facts = case["evaluability"]["case_facts"]
    assert DELINEATION_MISSING_STATUS in facts
    assert not any("0 analysable beats" in fact for fact in facts)
    assert case["evaluability"]["delineation_status"] == DELINEATION_MISSING_STATUS
    assert case["evaluability"]["analysable_beats"] == 0

    flat = build_case_store(graph, visualization=visualization, beats=[])
    assert any("0 analysable beats" in fact for fact in flat["evaluability"]["case_facts"])
    assert DELINEATION_MISSING_STATUS not in flat["evaluability"]["case_facts"]
    assert flat["evaluability"]["delineation_status"] == DELINEATION_OK_STATUS
