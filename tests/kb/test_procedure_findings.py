"""Procedure-conditioned Patient leaves from graph metadata (STA-345)."""

from __future__ import annotations

import networkx as nx

from kb.procedure_findings import (
    DEPENDS_ON_PROCEDURE_ATTR,
    annotate_procedure_dependence,
    diagnosis_depends_on_procedure,
    procedure_dependent_patient_keys,
    quotes_state_procedure_finding,
    requirement_cues,
)


def _procedure_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node(
        "cardiac_procedural_myocardial_injury",
        type="Diagnosis",
        Name="Cardiac Procedural Myocardial Injury",
        description="Post-procedure cTn exceeds the 99th-percentile URL.",
    )
    graph.add_node(
        "type_4b_mi",
        type="Diagnosis",
        Name="Type 4b Myocardial Infarction",
        description="PCI-related MI caused by stent thrombosis, documented by angiography or autopsy.",
    )
    graph.add_node(
        "minoca",
        type="Diagnosis",
        Name="MINOCA",
        description="Myocardial infarction with an ischaemic mechanism and no angiographic obstructive CAD.",
    )
    graph.add_node(
        "type_1_myocardial_infarction",
        type="Diagnosis",
        Name="Type 1 Myocardial Infarction",
        description="Acute myocardial infarction caused by atherothrombotic coronary artery disease.",
    )
    graph.add_node(
        "chest_pain_dx",
        type="Diagnosis",
        Name="Ischaemic Symptoms",
        description="Acute chest pain from myocardial ischaemia.",
    )
    graph.add_node("rule_proc", type="Rule", Name="Rule Procedural Injury", formula="procedural_troponin_above_url")
    graph.add_node("rule_4b", type="Rule", Name="Rule Type 4b", formula="type4b and type_1")
    graph.add_node("rule_minoca", type="Rule", Name="Rule MINOCA", formula="ischaemic_mechanism")
    graph.add_node("rule_type_1", type="Rule", Name="Rule Type 1", formula="type_1")
    graph.add_node("rule_pain", type="Rule", Name="Rule Chest Pain", formula="chest_pain")
    patients = {
        "procedural_troponin_above_url": (
            "Post-Procedure Troponin Above URL",
            "procedural_troponin_above_url",
            "Post-procedure cardiac troponin exceeds its assay-specific 99th-percentile URL.",
        ),
        "procedural_troponin_rise_gt_20_percent": (
            "Post-Procedure Troponin Rise Greater Than 20 Percent",
            "procedural_troponin_rise_gt_20_percent",
            "Post-procedure cTn rises by more than 20% from an elevated baseline that is stable or falling.",
        ),
        "type4b_stent_thrombosis_evidence": (
            "Stent or Scaffold Thrombosis Evidence",
            "type4b_stent_thrombosis_evidence",
            "Angiographic or autopsy documentation of stent/scaffold thrombosis.",
        ),
        "type_1_mi_causal_evidence": (
            "Type 1 MI Atherothrombotic Evidence",
            "type_1_mi_atherothrombotic_evidence",
            "Clinical evidence that an acute MI is due to atherothrombotic coronary disease, usually plaque rupture or erosion.",
        ),
        "ischaemic_mechanism_for_myocardial_injury": (
            "Ischaemic Mechanism for Myocardial Injury",
            "ischaemic_mechanism_for_myocardial_injury",
            "Myocardial injury is attributed to an ischaemic mechanism rather than a non-ischaemic cause.",
        ),
        "chest_pain": (
            "Chest Pain",
            "chest_pain",
            "Whether acute chest pain is present.",
        ),
    }
    for node_id, (name, subject, description) in patients.items():
        graph.add_node(
            node_id,
            type="Patient",
            Name=name,
            datatype="bool",
            subject_key=subject,
            description=description,
        )
    for src, dst in (
        ("procedural_troponin_above_url", "rule_proc"),
        ("procedural_troponin_rise_gt_20_percent", "rule_proc"),
        ("type4b_stent_thrombosis_evidence", "rule_4b"),
        ("type_1_mi_causal_evidence", "rule_4b"),
        ("type_1_mi_causal_evidence", "rule_type_1"),
        ("ischaemic_mechanism_for_myocardial_injury", "rule_minoca"),
        ("chest_pain", "rule_pain"),
    ):
        graph.add_edge(src, dst, relationship="triggers")
    for src, dst in (
        ("rule_proc", "cardiac_procedural_myocardial_injury"),
        ("rule_4b", "type_4b_mi"),
        ("rule_minoca", "minoca"),
        ("rule_type_1", "type_1_myocardial_infarction"),
        ("rule_pain", "chest_pain_dx"),
    ):
        graph.add_edge(src, dst, relationship="results_in")
    return graph


def test_diagnosis_markers_come_from_name_and_description() -> None:
    assert diagnosis_depends_on_procedure(
        {"Name": "Type 4b Myocardial Infarction", "description": "PCI-related MI documented by angiography."}
    )
    assert diagnosis_depends_on_procedure(
        {"Name": "MINOCA", "description": "no angiographic obstructive CAD"}
    )
    assert not diagnosis_depends_on_procedure(
        {
            "Name": "Type 1 Myocardial Infarction",
            "description": "Acute myocardial infarction caused by atherothrombotic coronary artery disease.",
        }
    )
    assert not diagnosis_depends_on_procedure(
        {"Name": "Ischaemic Symptoms", "description": "Acute chest pain from myocardial ischaemia."}
    )


def test_patient_keys_follow_procedure_diagnoses_not_a_subject_list() -> None:
    keys = procedure_dependent_patient_keys(_procedure_graph())
    assert "procedural_troponin_above_url" in keys
    assert "procedural_troponin_rise_gt_20_percent" in keys
    assert "type4b_stent_thrombosis_evidence" in keys
    assert "type_1_mi_atherothrombotic_evidence" in keys
    assert "ischaemic_mechanism_for_myocardial_injury" in keys
    assert "chest_pain" not in keys
    assert "type_1_myocardial_infarction" not in keys


def test_annotate_marks_subject_keys_from_the_graph() -> None:
    graph = _procedure_graph()
    nodes = [
        {
            "node_name": "type_1_mi_causal_evidence",
            "subject_key": "type_1_mi_atherothrombotic_evidence",
            "label": "Type 1 MI Atherothrombotic Evidence",
            "description": "Clinical evidence that an acute MI is due to atherothrombotic coronary disease, usually plaque rupture or erosion.",
        },
        {
            "node_name": "chest_pain",
            "subject_key": "chest_pain",
            "label": "Chest Pain",
            "description": "Whether acute chest pain is present.",
        },
    ]
    rows = annotate_procedure_dependence(nodes, graph)
    by_name = {row["node_name"]: row for row in rows}
    assert by_name["type_1_mi_causal_evidence"][DEPENDS_ON_PROCEDURE_ATTR] is True
    assert DEPENDS_ON_PROCEDURE_ATTR not in by_name["chest_pain"]


def test_requirement_cues_are_phrases_from_the_node_text() -> None:
    cues = requirement_cues(
        {
            "label": "Post-Procedure Troponin Above URL",
            "description": "Post-procedure cardiac troponin exceeds its assay-specific 99th-percentile URL.",
        }
    )
    assert "post-procedure" in cues
    assert "angiograph" not in cues


def test_hedged_or_pre_procedure_quotes_do_not_state_a_post_procedure_finding() -> None:
    node = {
        DEPENDS_ON_PROCEDURE_ATTR: True,
        "label": "Post-Procedure Troponin Above URL",
        "description": "Post-procedure cardiac troponin exceeds its assay-specific 99th-percentile URL.",
    }
    assert quotes_state_procedure_finding(
        node,
        ["12:50 (on arrival in the cath lab, before the procedure): 131 ng/L"],
    ) is False
    assert quotes_state_procedure_finding(node, ["Suspected post-procedure rise."]) is False
    assert quotes_state_procedure_finding(
        node,
        ["Post-procedure troponin was 400 ng/L, above the URL."],
    ) is True


def test_suspected_stent_thrombosis_is_not_angiographic_documentation() -> None:
    node = {
        DEPENDS_ON_PROCEDURE_ATTR: True,
        "label": "Stent or Scaffold Thrombosis Evidence",
        "description": "Angiographic or autopsy documentation of stent/scaffold thrombosis.",
    }
    assert quotes_state_procedure_finding(node, ["Suspected stent thrombosis."]) is False
    assert quotes_state_procedure_finding(
        node,
        ["Angiography documented stent thrombosis in the LAD scaffold."],
    ) is True
