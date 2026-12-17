import json
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

from graph_building.GraphBuilder import FORMULA_SHAPE, GraphBuilder
from tests.graph_building.span_factory import quotes
from graph_building.continuation import copy_continuation_artifacts, write_continuation
from graph_building.diagnosis_concepts import (
    format_coverage,
    load_ledger,
    mark_sections_reviewed,
    record_concepts,
)
from graph_building.paths import DIAGNOSIS_CONCEPTS_FILENAME
from graph_building.run_state import (
    DIAGNOSIS_CONCEPTS_STORE,
    RunState,
    discard_run_state,
    persist_run,
    replace_store,
    store_payload,
)
from graph_building.tools import define_ecg_node_tool, define_patient_node_tool
from symptom_detection.AnomalyDetector import AnomalyDetector

S1 = "Book/V1/1"


def _quote(gb):
    return quotes(gb, {S1: "age"})


def test_ecg_formula_may_not_name_a_patient_node():
    gb = GraphBuilder()
    assert "successfully" in gb.define_patient_node(
        "age", "number", "age", [S1], quote=_quote(gb), Name="Age"
    )
    message = gb.define_ecg_node(
        "older_and_ste",
        bool,
        "age > 65 and ST_deviation_J_point_lead_II > 0",
        "mixed",
        [S1],
        quote=_quote(gb),
        Name="Older and STE",
    )
    assert "successfully" not in message
    assert "Patient" in message or "ECG formula" in message or "type" in message.lower()


def test_v11_formula_policy_groups_by_node_type():
    gb = GraphBuilder()
    gb.set_formula_policy("v11")
    gb.define_patient_node("age", "number", "age", [S1], quote=_quote(gb), Name="Age")
    gb.define_patient_node("sex", "string", "sex", [S1], quote=_quote(gb), Name="Sex")
    mixed = gb.define_ecg_node(
        "older_and_ste",
        bool,
        "age > 65 and ST_deviation_J_point_lead_II > 0",
        "mixed",
        [S1],
        quote=_quote(gb),
        Name="Older and STE",
    )
    assert mixed.startswith("ArithmeticError")
    assert "An ECG formula combines ECG nodes" in mixed
    assert FORMULA_SHAPE in mixed

    parent = gb.define_patient_node(
        "older_female",
        "bool",
        "age and sex",
        [S1],
        quote=_quote(gb),
        Name="Older Female",
        formula='age >= 65 and sex == "F"',
    )
    assert "successfully" in parent
    assert gb.G.nodes["older_female"]["formula"] == 'age >= 65 and sex == "F"'
    assert gb.G.edges["age", "older_female"]["relationship"] == "derived_from"
    assert "subject_key" not in gb.G.nodes["older_female"]

    ecg_in_patient = gb.define_patient_node(
        "bad_parent",
        "bool",
        "nope",
        [S1],
        quote=_quote(gb),
        Name="Bad Parent",
        formula="age > 65 and ST_deviation_J_point_lead_II > 0",
    )
    assert ecg_in_patient.startswith("ArithmeticError")
    assert "A Patient formula combines Patient nodes" in ecg_in_patient

    tracing = gb.define_ecg_node(
        "inferior_st",
        bool,
        "ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II",
        "III greater than II",
        [S1],
        quote=_quote(gb),
        Name="Inferior ST",
    )
    assert "successfully" in tracing
    rule = gb.define_rule_node(
        "inferior_and_older",
        "inferior_st and older_female",
        "mix",
        [S1],
        quote=_quote(gb),
        Name="Rule Inferior ST and Older Female",
    )
    assert "successfully" in rule
    several_ecg = gb.define_rule_node(
        "two_leads",
        "ST_deviation_J_point_lead_I > 0 and ST_deviation_J_point_lead_II > 0",
        "still legal",
        [S1],
        quote=_quote(gb),
        Name="Rule Two Leads",
    )
    assert "successfully" in several_ecg

    patient_tool = define_patient_node_tool(gb)
    assert set(patient_tool.args_schema.model_fields) == {"nodes"}
    assert "formula" in patient_tool.description
    ecg_tool = define_ecg_node_tool(gb)
    assert set(ecg_tool.args_schema.model_fields) == {"nodes"}
    assert "combines ECG nodes" in ecg_tool.description


def test_patient_formula_evaluates_and_fails_closed():
    gb = GraphBuilder()
    gb.G.add_node("always_ecg", type="ECG", formula="1 > 0")
    gb.G.add_node("age", type="Patient", datatype="number", subject_key="age")
    gb.G.add_node(
        "older",
        type="Patient",
        datatype="bool",
        formula="age > 65",
    )
    gb.G.add_node("older_dx", type="Diagnosis")
    gb.G.add_node("age_rule", type="Rule", formula="always_ecg and older")
    gb.G.add_edge("age", "older", relationship="derived_from")
    gb.G.add_edge("always_ecg", "age_rule", relationship="triggers")
    gb.G.add_edge("older", "age_rule", relationship="triggers")
    gb.G.add_edge("age_rule", "older_dx", relationship="results_in")
    detector = AnomalyDetector(gb.G)
    ir = type("IR", (), {"beats": []})()

    hit = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        subject={"age": 78},
        include_trace=True,
    )
    assert "age_rule" in hit["satisfied_rules"]
    assert "older_dx" in hit["resulting_diagnoses"]
    older_trace = hit["trace"]["rules"][0]["triggered_symptoms"]
    older = next(item for item in older_trace if item["node_name"] == "older")
    assert older["source"] == "patient_formula"
    assert older["available"] is True
    assert older["components"][0]["node_name"] == "age"

    young = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        subject={"age": 40},
    )
    assert "age_rule" not in young["satisfied_rules"]

    missing = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        subject={},
    )
    assert "age_rule" not in missing["satisfied_rules"]


def test_ledger_keeps_the_agents_name_and_shrinks_coverage(tmp_path: Path):
    docs = [
        Document(
            page_content="Criteria for type 1 MI are listed here.",
            metadata={"source_id": "Book/V1/1", "file_name": "Book", "title": "Type 1"},
        ),
        Document(
            page_content="This introduction names no condition.",
            metadata={"source_id": "Book/V1/0", "file_name": "Book", "title": "Introduction"},
        ),
    ]
    stored_name = "Criteria for Type 1 MI"
    message = record_concepts(
        tmp_path,
        [
            {
                "label": "type_1_mi",
                "name": stored_name,
                "source_ids": ["Book/V1/1"],
                "claim": "The book names type 1 myocardial infarction.",
            }
        ],
    )
    assert "Recorded type_1_mi" in message
    payload = load_ledger(tmp_path)
    assert payload["concepts"][0]["name"] == stored_name
    coverage = format_coverage(payload, docs)
    assert coverage == "Book: 1/2"
    titles = format_coverage(payload, docs, file="Book")
    assert titles == "V1/0: Introduction"
    assert "Book/" not in titles
    missing = format_coverage(payload, docs, file="Other")
    assert missing == "Error: no selected edition 'Other'. Editions: Book."

    mark_sections_reviewed(tmp_path, ["Book/V1/0"], note="Introduction names no condition.")
    done = format_coverage(load_ledger(tmp_path), docs)
    assert done == "Book: 0/2"
    assert format_coverage(load_ledger(tmp_path), docs, file="Book") == "0 uncovered."

    gb = GraphBuilder()
    created = gb.define_diagnosis_node(
        "something_else",
        "not on the ledger",
        [S1],
        quote=_quote(gb),
        Name="Something Else",
    )
    assert "successfully" in created
    assert gb.G.nodes["something_else"]["Name"] == "Something Else"


def test_continuation_copies_the_concept_ledger(tmp_path: Path):
    parent = tmp_path / "run_parent"
    parent.mkdir()
    RunState.load(parent)
    replace_store(
        parent,
        DIAGNOSIS_CONCEPTS_STORE,
        {"schema_version": 1, "concepts": [], "reviewed": []},
    )
    persist_run(parent, label="seed")
    discard_run_state(parent)
    write_continuation(parent, status="stopped", agent_name="V11")
    dest = tmp_path / "run_child"
    copied = copy_continuation_artifacts(parent, dest)
    assert any(item.endswith("state") or item == "state" for item in copied)
    assert not (dest / DIAGNOSIS_CONCEPTS_FILENAME).exists()
    assert store_payload(dest, DIAGNOSIS_CONCEPTS_STORE)["schema_version"] == 1
    discard_run_state(dest)
