"""STA-348: Not assessed names an unresolved mapping conflict instead of 'not evaluable'."""

from __future__ import annotations

import networkx as nx

from reasoning.case_builder import build_case_store
from reasoning.preclose import NOTE_NOT_EVALUABLE, STATUS_UNDETERMINED
from reasoning.report_render import not_assessed_reason, render_code_sections


def _reinfarction_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node(
        "days_since_prior_mi",
        type="Patient",
        datatype="number",
        subject_key="days_since_prior_mi",
        Name="Days Since Prior MI",
    )
    graph.add_node("reinfarction", type="Diagnosis", Name="Reinfarction")
    graph.add_node("recurrent_mi", type="Diagnosis", Name="Recurrent Myocardial Infarction")
    graph.add_node(
        "rule_reinfarction",
        type="Rule",
        formula="days_since_prior_mi <= 28",
    )
    graph.add_node(
        "rule_recurrent_mi_epidemiological",
        type="Rule",
        formula="days_since_prior_mi > 28",
    )
    graph.add_edge("days_since_prior_mi", "rule_reinfarction", relationship="triggers")
    graph.add_edge("rule_reinfarction", "reinfarction", relationship="results_in")
    graph.add_edge(
        "days_since_prior_mi", "rule_recurrent_mi_epidemiological", relationship="triggers"
    )
    graph.add_edge(
        "rule_recurrent_mi_epidemiological", "recurrent_mi", relationship="results_in"
    )
    return graph


def _missing_days_rule(rule_name: str, diagnosis: str) -> dict:
    return {
        "rule_name": rule_name,
        "satisfied": False,
        "unavailable": True,
        "missing_patient": True,
        "resulting_diagnoses": [diagnosis],
        "triggered_symptoms": [
            {
                "node_name": "days_since_prior_mi",
                "available": False,
                "missing_patient": True,
                "value": None,
            }
        ],
    }


CONFLICT = {
    "node_name": "days_since_prior_mi",
    "label": "Days Since Prior MI",
    "values": [33, 24],
    "unit": "days",
}

CONFLICT_REASON = (
    "depends on unresolved conflict Days Since Prior MI (33 vs 24 days)"
)


def test_case_store_copies_unresolved_conflicts_from_labels() -> None:
    graph = _reinfarction_graph()
    case = build_case_store(
        graph,
        visualization=[
            _missing_days_rule("rule_reinfarction", "reinfarction"),
            _missing_days_rule("rule_recurrent_mi_epidemiological", "recurrent_mi"),
        ],
        beats=[],
        labels={
            "patient_values": {},
            "unresolved_patient_conflicts": [CONFLICT],
        },
    )
    assert case["evaluability"]["unresolved_patient_conflicts"] == [CONFLICT]
    reinfarction = next(item for item in case["candidates"] if item["id"] == "reinfarction")
    assert reinfarction["math_status"] == "pending"
    assert "days_since_prior_mi" in reinfarction["missing_patient"]


def test_not_assessed_names_unresolved_days_conflict() -> None:
    graph = _reinfarction_graph()
    case = build_case_store(
        graph,
        visualization=[
            _missing_days_rule("rule_reinfarction", "reinfarction"),
            _missing_days_rule("rule_recurrent_mi_epidemiological", "recurrent_mi"),
        ],
        beats=[{"ordinal": 0, "r_peak_sample": 100, "time_s": 0.2}],
        labels={
            "patient_values": {},
            "unresolved_patient_conflicts": [CONFLICT],
        },
    )
    ledger = {
        "rows": {
            "reinfarction": {
                "status": STATUS_UNDETERMINED,
                "note": "",
                "missing_fields": [],
            },
            "recurrent_mi": {
                "status": STATUS_UNDETERMINED,
                "note": NOTE_NOT_EVALUABLE,
                "missing_fields": [],
            },
        }
    }
    sections = render_code_sections(case=case, ledger=ledger, graph=graph)
    body = str(sections["not_assessed"]["body"])
    assert CONFLICT_REASON in body
    assert "not evaluable" not in body
    reasons = {item["diagnosis"]: item["reason"] for item in sections["not_assessed"]["items"]}
    assert reasons["reinfarction"] == CONFLICT_REASON
    assert reasons["recurrent_mi"] == CONFLICT_REASON
    fold_bodies = {fold["id"]: fold["body"] for fold in sections["not_assessed"]["folds"]}
    assert fold_bodies["not_assessed_reinfarction"] == CONFLICT_REASON
    assert (
        not_assessed_reason("reinfarction", ledger["rows"]["reinfarction"], case)
        == CONFLICT_REASON
    )
