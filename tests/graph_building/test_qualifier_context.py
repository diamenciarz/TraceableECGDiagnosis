from graph_building.GraphBuilder import GraphBuilder
from tests.graph_building.span_factory import quotes
from kb.qualifier_context import (
    build_reasoning_context_pack,
    classify_qualifiers,
    collect_active_qualifiers,
    diagnoses_with_qualifier_nodes,
    patient_context_from_subject,
)


S8 = "ECG_Emergency_Decision_Making/V1/8"
S12 = "ECG_Emergency_Decision_Making/V1/12"
S49 = "ECG_Emergency_Decision_Making/V1/49"


def _graph():
    gb = GraphBuilder()
    gb.define_diagnosis_node("RCA_occlusion", "RCA", [S8], quote=quotes(gb, {S8: "RCA occlusion"}))
    gb.define_ecg_node(
        "STE_III_gt_II",
        bool,
        "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
        "STE III>II",
        [S8],
        quote=quotes(gb, {S8: "STE III > II"}),
    )
    gb.define_rule_node(
        "RCA_rule",
        "STE_III_gt_II",
        "rule",
        [S8],
        quote=quotes(gb, {S8: "STE III > II"}),
        diagnosis="RCA_occlusion",
    )
    gb.define_qualifier_node(
        "anatomy",
        "RCA supplies AV node; consider AV block when RCA is the candidate.",
        [S8],
        "always",
        quote=quotes(gb, {S8: "RCA supplies AV node"}),
        description="RCA supplies AV node",
    )
    gb.link_qualifier("anatomy", "RCA_occlusion", [S8])
    gb.define_qualifier_node(
        "av_risk",
        "risk of AV block after proximal RCA occlusion",
        [S12],
        "triggered",
        quote=quotes(gb, {S12: "risk of AV block"}),
        description="AV-block risk",
    )
    gb.trigger_qualifier("RCA_rule", "av_risk", [S12])
    gb.define_qualifier_node(
        "pacing",
        "consider pacing when slow rate causes low output",
        [S49],
        "triggered",
        quote=quotes(gb, {S49: "consider pacing"}),
        description="consider pacing",
    )
    gb.link_qualifier("av_risk", "RCA_occlusion", [S12])
    gb.link_qualifier("pacing", "av_risk", [S49])
    return gb


def test_unlimited_hops_qualifier_to_qualifier():
    gb = _graph()
    active = collect_active_qualifiers(
        gb.G,
        active_diagnoses=["RCA_occlusion"],
        fired_rules=["RCA_rule"],
        true_symptoms=["STE_III_gt_II"],
    )
    assert "anatomy" in active
    assert "av_risk" in active
    assert "pacing" not in active


def test_context_pack_has_graph_structure_and_empty_patient():
    gb = _graph()
    pack = build_reasoning_context_pack(
        gb.G,
        candidate_diagnoses=["RCA_occlusion"],
        fired_rules=["RCA_rule"],
        true_symptoms=["STE_III_gt_II"],
        patient_context="",
    )
    assert pack["patient_context"] == ""
    assert "qualifier_graph" in pack
    assert "anatomy" in pack["qualifier_graph"]
    assert "av_risk" in pack["qualifier_graph"]
    assert "cite" in pack["citation_rule"].lower()
    anatomy = next(item for item in pack["qualifiers"] if item["id"] == "anatomy")
    assert anatomy["quote"][0]["text"] == "RCA supplies AV node"
    assert anatomy["description"] == "RCA supplies AV node"
    assert "AV block" in anatomy["text"]
    assert f'{S8}: "RCA supplies AV node"' in pack["qualifier_graph"]


def test_diagnoses_with_qualifier_nodes_does_not_require_a_fired_rule():
    gb = GraphBuilder()
    gb.define_diagnosis_node("MINOCA", "MINOCA", [S8], quote=quotes(gb, {S8: "MINOCA"}))
    gb.define_diagnosis_node("plain", "plain", [S8], quote=quotes(gb, {S8: "plain"}))
    gb.define_qualifier_node(
        "caveat",
        "consider MINOCA when obstruction is absent",
        [S8],
        "always",
        quote=quotes(gb, {S8: "consider MINOCA"}),
        description="MINOCA caveat",
    )
    gb.link_qualifier("caveat", "MINOCA", [S8])
    assert diagnoses_with_qualifier_nodes(gb.G) == ["MINOCA"]
    pack = build_reasoning_context_pack(
        gb.G,
        candidate_diagnoses=["MINOCA"],
        fired_rules=[],
        true_symptoms=[],
        patient_context="",
    )
    assert "caveat" in pack["qualifier_graph"]


def test_always_qualifier_on_absent_diagnosis_is_not_active():
    gb = GraphBuilder()
    gb.define_diagnosis_node("PresentDx", "present", [S8], quote=quotes(gb, {S8: "present"}))
    gb.define_diagnosis_node("AbsentDx", "absent", [S8], quote=quotes(gb, {S8: "absent"}))
    gb.define_qualifier_node(
        "q_present",
        "comment on the present diagnosis",
        [S8],
        "always",
        quote=quotes(gb, {S8: "present comment"}),
    )
    gb.link_qualifier("q_present", "PresentDx", [S8])
    gb.define_qualifier_node(
        "q_absent",
        "comment on the absent diagnosis",
        [S8],
        "always",
        quote=quotes(gb, {S8: "absent comment"}),
    )
    gb.link_qualifier("q_absent", "AbsentDx", [S8])
    classified = classify_qualifiers(gb.G, present_diagnoses=["PresentDx"])
    assert classified["q_present"]["active"] is True
    assert classified["q_absent"]["active"] is False
    active = collect_active_qualifiers(gb.G, present_diagnoses=["PresentDx"])
    assert "q_present" in active
    assert "q_absent" not in active


def test_triggered_qualifier_with_missing_patient_is_not_activated():
    gb = GraphBuilder()
    gb.define_diagnosis_node("Dx", "dx", [S8], quote=quotes(gb, {S8: "dx"}))
    gb.define_patient_node("age", "number", "age in years", [S8], quote=quotes(gb, {S8: "age"}))
    gb.define_rule_node(
        "age_rule",
        "age >= 40",
        "age criterion",
        [S8],
        quote=quotes(gb, {S8: "age criterion"}),
        diagnosis="Dx",
    )
    gb.define_qualifier_node(
        "age_note",
        "age changes the cutoff",
        [S8],
        "triggered",
        quote=quotes(gb, {S8: "age cutoff"}),
    )
    gb.trigger_qualifier("age_rule", "age_note", [S8])
    gb.link_qualifier("age_note", "Dx", [S8])
    classified = classify_qualifiers(
        gb.G,
        present_diagnoses=["Dx"],
        not_evaluable_rules=["age_rule"],
        missing_patients=["age"],
    )
    assert classified["age_note"]["active"] is False
    classified_present = classify_qualifiers(
        gb.G,
        present_diagnoses=["Dx"],
        fired_rules=["age_rule"],
        true_patients=["age"],
    )
    assert classified_present["age_note"]["active"] is True


def test_patient_context_strips_ground_truth_keys():
    text = patient_context_from_subject(
        {
            "age": 43,
            "sex": "male",
            "report": "sinus rhythm",
            "heart_axis": "left axis deviation",
            "human_validated": "yes",
            "infarct_stage": "acute (stadium I)",
            "infarct_stage_2": "unknown",
            "documents": [{"name": "giant-report.pdf", "link": "/tmp/giant-report.pdf"}],
        }
    )
    assert "age: 43" in text
    assert "sex: male" in text
    assert "report" not in text
    assert "sinus rhythm" not in text
    assert "heart_axis" not in text
    assert "left axis deviation" not in text
    assert "human_validated" not in text
    assert "infarct_stage" not in text
    assert "giant-report.pdf" not in text
