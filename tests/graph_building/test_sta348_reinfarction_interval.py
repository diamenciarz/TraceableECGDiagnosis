"""STA-348: clinician pick of 33 vs 24 days decides reinfarction vs recurrent MI."""

from __future__ import annotations

import numpy as np

from graph_building.GraphBuilder import GraphBuilder
from symptom_detection.AnomalyDetector import AnomalyDetector


REINFARCTION_FORMULA = (
    "acute_mi_after_prior_mi and prior_incident_or_recurrent_mi "
    "and days_since_prior_mi <= 28 and "
    "(not stable_or_falling_troponin_after_prior_mi or troponin_rise_gt_20_after_prior_mi)"
)
RECURRENT_FORMULA = "prior_incident_or_recurrent_mi and days_since_prior_mi > 28"

DEMO_PRESENT = {
    "acute_mi_after_prior_mi": True,
    "prior_incident_or_recurrent_mi": True,
    "troponin_elevated_stable_or_falling_after_prior_mi": False,
    "troponin_rise_gt_20_after_prior_mi": True,
}


def _graph() -> GraphBuilder:
    gb = GraphBuilder()
    gb.G.add_node(
        "acute_mi_after_prior_mi",
        type="Patient",
        datatype="bool",
        subject_key="acute_mi_after_prior_mi",
    )
    gb.G.add_node(
        "prior_incident_or_recurrent_mi",
        type="Patient",
        datatype="bool",
        subject_key="prior_incident_or_recurrent_mi",
    )
    gb.G.add_node(
        "days_since_prior_mi",
        type="Patient",
        datatype="number",
        subject_key="days_since_prior_mi",
    )
    gb.G.add_node(
        "stable_or_falling_troponin_after_prior_mi",
        type="Patient",
        datatype="bool",
        subject_key="troponin_elevated_stable_or_falling_after_prior_mi",
    )
    gb.G.add_node(
        "troponin_rise_gt_20_after_prior_mi",
        type="Patient",
        datatype="bool",
        subject_key="troponin_rise_gt_20_after_prior_mi",
    )
    gb.G.add_node("reinfarction", type="Diagnosis")
    gb.G.add_node("recurrent_mi", type="Diagnosis")
    gb.G.add_node("rule_reinfarction", type="Rule", formula=REINFARCTION_FORMULA)
    gb.G.add_node(
        "rule_recurrent_mi_epidemiological",
        type="Rule",
        formula=RECURRENT_FORMULA,
    )
    for src in (
        "acute_mi_after_prior_mi",
        "prior_incident_or_recurrent_mi",
        "days_since_prior_mi",
        "stable_or_falling_troponin_after_prior_mi",
        "troponin_rise_gt_20_after_prior_mi",
    ):
        gb.G.add_edge(src, "rule_reinfarction", relationship="triggers")
    gb.G.add_edge("rule_reinfarction", "reinfarction", relationship="results_in")
    gb.G.add_edge(
        "prior_incident_or_recurrent_mi",
        "rule_recurrent_mi_epidemiological",
        relationship="triggers",
    )
    gb.G.add_edge(
        "days_since_prior_mi",
        "rule_recurrent_mi_epidemiological",
        relationship="triggers",
    )
    gb.G.add_edge(
        "rule_recurrent_mi_epidemiological",
        "recurrent_mi",
        relationship="results_in",
    )
    return gb


def _evaluate(subject: dict) -> dict:
    detector = AnomalyDetector(_graph().G)
    ir = type("IR", (), {"beats": []})()
    return detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        include_trace=True,
        subject=subject,
    )


def test_missing_days_fires_neither_rule() -> None:
    result = _evaluate(DEMO_PRESENT)
    assert "rule_reinfarction" not in result["satisfied_rules"]
    assert "rule_recurrent_mi_epidemiological" not in result["satisfied_rules"]
    assert "reinfarction" not in result["resulting_diagnoses"]
    assert "recurrent_mi" not in result["resulting_diagnoses"]


def test_pick_24_days_is_reinfarction() -> None:
    result = _evaluate({**DEMO_PRESENT, "days_since_prior_mi": 24})
    assert "rule_reinfarction" in result["satisfied_rules"]
    assert "rule_recurrent_mi_epidemiological" not in result["satisfied_rules"]
    assert "reinfarction" in result["resulting_diagnoses"]
    assert "recurrent_mi" not in result["resulting_diagnoses"]


def test_pick_33_days_is_recurrent_mi() -> None:
    result = _evaluate({**DEMO_PRESENT, "days_since_prior_mi": 33})
    assert "rule_reinfarction" not in result["satisfied_rules"]
    assert "rule_recurrent_mi_epidemiological" in result["satisfied_rules"]
    assert "reinfarction" not in result["resulting_diagnoses"]
    assert "recurrent_mi" in result["resulting_diagnoses"]
