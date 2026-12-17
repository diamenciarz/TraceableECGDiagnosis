"""Shared qualifier classification for inspect and pre-close (STA-142)."""

from __future__ import annotations

import json

import networkx as nx

from kb.qualifier_context import collect_active_qualifiers, incoming_math_tree
from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads
from reasoning.preclose import preclose_uncontested_rows
from reasoning.qualifiers import active_qualifiers_for, classify_case_qualifiers
from reasoning.read_tools import inspect_diagnosis


def _beats(n: int = 3) -> list[dict]:
    return [
        {"ordinal": i, "r_peak_sample": 100 * (i + 1), "time_s": (i + 1) * 0.2}
        for i in range(n)
    ]


def _rule(
    name: str,
    diagnosis: str,
    *,
    feature: str,
    satisfied: bool,
    values: list[float] | None = None,
    flags: list[bool] | None = None,
    missing_inputs: list[str] | None = None,
    n: int = 3,
) -> dict:
    values = values if values is not None else [140.0] * n
    flags = flags if flags is not None else [satisfied] * n
    row = {
        "rule_name": name,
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
    if missing_inputs:
        row["missing_inputs"] = list(missing_inputs)
        row["value"] = []
        row["beat_ids"] = []
        row["triggered_symptoms"] = []
    return row


def _activation_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("PresentDx", type="Diagnosis")
    graph.add_node("AbsentDx", type="Diagnosis")
    graph.add_node("present_ecg", type="ECG")
    graph.add_node("absent_ecg", type="ECG")
    graph.add_node("age", type="Patient", subject_key="age")
    graph.add_node("present_rule", type="Rule", formula="present_ecg >= 1")
    graph.add_node("absent_rule", type="Rule", formula="absent_ecg >= 1")
    graph.add_node("age_rule", type="Rule", formula="age >= 40")
    graph.add_node(
        "q_present",
        type="Qualifier",
        activation="always",
        text="comment on the present diagnosis",
    )
    graph.add_node(
        "q_absent",
        type="Qualifier",
        activation="always",
        text="comment on the absent diagnosis",
    )
    graph.add_node(
        "q_age",
        type="Qualifier",
        activation="triggered",
        text="age changes the cutoff",
    )
    graph.add_edge("present_ecg", "present_rule", relationship="triggers")
    graph.add_edge("present_rule", "PresentDx", relationship="results_in")
    graph.add_edge("absent_ecg", "absent_rule", relationship="triggers")
    graph.add_edge("absent_rule", "AbsentDx", relationship="results_in")
    graph.add_edge("age", "age_rule", relationship="triggers")
    graph.add_edge("age_rule", "PresentDx", relationship="results_in")
    graph.add_edge("q_present", "PresentDx", relationship="qualifies")
    graph.add_edge("q_absent", "AbsentDx", relationship="qualifies")
    graph.add_edge("age_rule", "q_age", relationship="triggers")
    graph.add_edge("q_age", "PresentDx", relationship="qualifies")
    return graph


def _activation_visualization() -> list[dict]:
    return [
        _rule("present_rule", "PresentDx", feature="present_ecg", satisfied=True),
        _rule("absent_rule", "AbsentDx", feature="absent_ecg", satisfied=False, values=[0.1] * 3),
        _rule(
            "age_rule",
            "PresentDx",
            feature="age",
            satisfied=False,
            missing_inputs=["age"],
        ),
    ]


def _activation_case():
    graph = _activation_graph()
    visualization = _activation_visualization()
    beats = _beats(3)
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=beats,
        labels={"patient_values": {}},
        signal_id="uploaded:demo/qualifiers",
    )
    case = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=beats,
        labels={"patient_values": {}},
    )
    return graph, visualization, case


def _activated_ids(classified: dict) -> set[str]:
    return {qid for qid, row in classified.items() if row.get("active") is True}


def _legacy_seed_classify(graph: nx.DiGraph, case: dict, visualization: list[dict]) -> dict:
    """Old walk: every candidate id plus each candidate's math tree."""
    from kb.qualifier_context import classify_qualifiers

    dx_ids = [
        str(row.get("id") or "")
        for row in (case.get("candidates") or [])
        if isinstance(row, dict) and row.get("id")
    ]
    fired = [
        str(rule.get("rule_name") or "")
        for rule in visualization
        if rule.get("satisfied") and rule.get("rule_name")
    ]
    tree: set[str] = set()
    for dx_id in dx_ids:
        tree.update(incoming_math_tree(graph, dx_id))
    return classify_qualifiers(
        graph,
        active_diagnoses=dx_ids,
        fired_rules=fired,
        seed_nodes=tree,
    )


def _ids_for(case, diagnosis_id, *, graph=None, visualization=None) -> list[str]:
    return [
        str(item["id"])
        for item in active_qualifiers_for(
            case, diagnosis_id, graph=graph, visualization=visualization
        )
        if item.get("id")
    ]


def test_always_qualifier_on_inspected_diagnosis_is_active_even_when_absent():
    graph, visualization, case = _activation_case()
    assert _ids_for(case, "AbsentDx", graph=graph, visualization=visualization) == ["q_absent"]
    payload = json.loads(inspect_diagnosis(case, ["AbsentDx"]))
    row = payload["diagnoses"][0]
    assert [item["id"] for item in row["qualifiers"]] == ["q_absent"]
    assert row["qualifiers"][0]["text"] == "comment on the absent diagnosis"
    assert "active" not in row["qualifiers"][0]
    assert row["qualifiers"][0]["targets"] == ["AbsentDx"]
    assert row["qualifiers"][0]["condition"]["type"] == "text"


def test_always_qualifier_on_present_diagnosis_is_active():
    graph, visualization, case = _activation_case()
    payload = json.loads(inspect_diagnosis(case, ["PresentDx"]))
    row = payload["diagnoses"][0]
    ids = [item["id"] for item in row["qualifiers"]]
    assert ids == ["q_present"]
    present = row["qualifiers"][0]
    assert present["text"] == "comment on the present diagnosis"
    assert "active" not in present


def test_triggered_qualifier_with_missing_patient_is_not_activated():
    graph, visualization, case = _activation_case()
    classified = classify_case_qualifiers(graph, case, visualization)
    assert classified["q_age"]["active"] is False
    payload = json.loads(inspect_diagnosis(case, ["PresentDx"]))
    row = payload["diagnoses"][0]
    ids = [item["id"] for item in row.get("qualifiers") or []]
    assert "q_age" not in ids
    assert "qualifiers_inactive" not in row
    blob = json.dumps(payload)
    assert "unknown" not in blob
    assert "q_age" not in blob


def test_no_leakage_from_other_candidates():
    graph, visualization, case = _activation_case()
    present = json.loads(inspect_diagnosis(case, ["PresentDx"]))
    absent = json.loads(inspect_diagnosis(case, ["AbsentDx"]))
    assert [item["id"] for item in present["diagnoses"][0]["qualifiers"]] == ["q_present"]
    assert [item["id"] for item in absent["diagnoses"][0]["qualifiers"]] == ["q_absent"]
    assert "q_absent" not in json.dumps(present)
    assert "q_present" not in json.dumps(absent)


def test_absent_diagnosis_qualifier_activated_by_patient_data():
    graph = _activation_graph()
    graph.add_node(
        "q_absent_age",
        type="Qualifier",
        activation="triggered",
        text="age is known for the absent diagnosis",
    )
    graph.add_edge("age", "q_absent_age", relationship="triggers")
    graph.add_edge("q_absent_age", "AbsentDx", relationship="qualifies")
    visualization = _activation_visualization()
    beats = _beats(3)
    labels = {"patient_values": {"age": 72}}
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=beats,
        labels=labels,
        signal_id="uploaded:demo/qualifiers-age",
    )
    case = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=beats,
        labels=labels,
    )
    ids = _ids_for(case, "AbsentDx", graph=graph, visualization=visualization)
    assert ids == ["q_absent", "q_absent_age"]
    payload = json.loads(inspect_diagnosis(case, ["AbsentDx"]))
    assert [item["id"] for item in payload["diagnoses"][0]["qualifiers"]] == [
        "q_absent",
        "q_absent_age",
    ]
    present = json.loads(inspect_diagnosis(case, ["PresentDx"]))
    assert "q_absent_age" not in json.dumps(present)
    result = preclose_uncontested_rows(case, graph=graph, visualization=visualization)
    assert result["rows"]["AbsentDx"]["status"] == "open"


def test_inspect_and_preclose_share_the_same_active_set():
    graph, visualization, case = _activation_case()
    present_ids = set(_ids_for(case, "PresentDx", graph=graph, visualization=visualization))
    absent_ids = set(_ids_for(case, "AbsentDx", graph=graph, visualization=visualization))
    inspect_present = json.loads(inspect_diagnosis(case, ["PresentDx"]))
    inspect_absent = json.loads(inspect_diagnosis(case, ["AbsentDx"]))
    assert {item["id"] for item in inspect_present["diagnoses"][0]["qualifiers"]} == present_ids
    assert {item["id"] for item in inspect_absent["diagnoses"][0]["qualifiers"]} == absent_ids
    result = preclose_uncontested_rows(case, graph=graph, visualization=visualization)
    assert result["rows"]["PresentDx"]["status"] == "open"
    assert result["rows"]["AbsentDx"]["status"] == "open"


def test_per_diagnosis_seeds_do_not_use_other_candidate_math_trees():
    graph, visualization, case = _activation_case()
    before = _legacy_seed_classify(graph, case, visualization)
    after = classify_case_qualifiers(graph, case, visualization)
    assert _activated_ids(before) == {"q_present", "q_absent"}
    assert _activated_ids(after) == {"q_present", "q_absent"}
    assert _ids_for(case, "PresentDx", graph=graph, visualization=visualization) == ["q_present"]
    assert _ids_for(case, "AbsentDx", graph=graph, visualization=visualization) == ["q_absent"]
    assert collect_active_qualifiers(
        graph,
        active_diagnoses=[
            str(row["id"]) for row in case["candidates"] if row.get("id")
        ],
        seed_nodes={
            node
            for row in case["candidates"]
            if row.get("id")
            for node in incoming_math_tree(graph, str(row["id"]))
        },
        fired_rules=["present_rule"],
    ) == {"q_present", "q_absent"}


def test_inspect_fixture_has_activated_and_non_activated_qualifiers():
    """The inspect _case fixture is mixed: some qualifiers activate, some do not."""
    from tests.reasoning.test_read_tools import _case, _graph, _visualization

    graph = _graph()
    visualization = _visualization()
    case = _case()
    classified = case["reads"]["qualifiers"]
    after = classify_case_qualifiers(graph, case, visualization)
    assert classified["rbbb_caveat"]["active"] is True
    assert classified["rbbb_paced"]["active"] is False
    assert classified["lqt_note"]["active"] is True
    assert classified["lqt_age"]["active"] is True
    assert after["rbbb_caveat"]["active"] is True
    assert after["rbbb_paced"]["active"] is False
    assert after["lqt_note"]["active"] is True
    assert after["lqt_age"]["active"] is True
    assert _activated_ids(after) == {"rbbb_caveat", "lqt_age", "lqt_note"}
    assert "rbbb_paced" in set(after) - _activated_ids(after)
    rbbb = json.loads(inspect_diagnosis(case, ["Right_Bundle_Branch_Block"]))
    long_qt = json.loads(inspect_diagnosis(case, ["Long_QT"]))
    assert [item["id"] for item in rbbb["diagnoses"][0]["qualifiers"]] == ["rbbb_caveat"]
    assert rbbb["diagnoses"][0]["qualifiers"][0]["text"] == "Right precordial QRS delay."
    assert "qualifiers_inactive" not in rbbb["diagnoses"][0]
    assert "rbbb_paced" not in json.dumps(rbbb)
    assert "lqt_note" not in json.dumps(rbbb)
    assert "lqt_age" not in json.dumps(rbbb)
    assert [item["id"] for item in long_qt["diagnoses"][0]["qualifiers"]] == [
        "lqt_age",
        "lqt_note",
    ]
    assert "qualifiers_inactive" not in long_qt["diagnoses"][0]
    assert "rbbb_caveat" not in json.dumps(long_qt)
    hidden = json.loads(inspect_diagnosis(case, ["Right_Bundle_Branch_Block"], detail="qualifiers"))
    assert "rbbb_paced" not in json.dumps(hidden)
    named = json.loads(
        inspect_diagnosis(case, ["Right_Bundle_Branch_Block"], detail=["rbbb_paced"])
    )
    assert "rbbb_paced" not in json.dumps(named)
    assert "qualifiers" in named["diagnoses"][0]
    assert [item["id"] for item in named["diagnoses"][0]["qualifiers"]] == ["rbbb_caveat"]
