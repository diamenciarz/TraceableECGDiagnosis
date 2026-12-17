from pathlib import Path

from graph_building.GraphBuilder import GraphBuilder, formula_variable_names
from graph_building.graph_saving import load_graphml, save_graphml
from tests.graph_building.span_factory import quotes


def _quote_texts(quote):
    grouped: dict[str, list[str]] = {}
    for span in quote or []:
        grouped.setdefault(span["section_id"], []).append(span["text"])
    return {key: value[0] if len(value) == 1 else value for key, value in grouped.items()}

S1 = "ECG_Emergency_Decision_Making/V1/1"
S2 = "ECG_Emergency_Decision_Making/V1/2"
S8 = "ECG_Emergency_Decision_Making/V1/8"
S12 = "ECG_Emergency_Decision_Making/V1/12"
S46 = "ECG_Emergency_Decision_Making/V1/46"
S49 = "ECG_Emergency_Decision_Making/V1/49"


def test_merge_preserves_type_and_edge_attrs():
    gb = GraphBuilder()
    gb.define_diagnosis_node("A", "first", [S1], quote=quotes(gb, {S1: "first excerpt"}))
    gb.define_diagnosis_node("B", "second", [S2], quote=quotes(gb, {S2: "second excerpt"}))
    gb.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(gb, {S1: "STEMI excerpt"}))
    gb.add_or_update_edge("A", "STEMI", "qualifies", [S1])
    gb.add_or_update_edge("B", "STEMI", "qualifies", [S2])
    result = gb.merge_nodes("A", "B", "AB", "merged")
    assert result.startswith("Nodes")
    assert gb.G.nodes["AB"]["type"] == "Diagnosis"
    assert set(gb.G.nodes["AB"]["sources"]) == {S1, S2}
    assert _quote_texts(gb.G.nodes["AB"]["quote"]) == {S1: "first excerpt", S2: "second excerpt"}
    edge = gb.G.get_edge_data("AB", "STEMI")
    assert edge["relationship"] == "qualifies"
    assert edge["relation"] == "qualifies"
    assert set(edge["sources"]) == {S1, S2}
    assert "description" not in edge


def test_merge_refuses_type_mismatch():
    gb = GraphBuilder()
    gb.define_diagnosis_node("Dx", "d", [S1], quote=quotes(gb, {S1: "dx excerpt"}))
    gb.define_qualifier_node(
        "Q",
        "comment that helps rerank a diagnosis",
        [S1],
        "always",
        quote=quotes(gb, {S1: "comment excerpt"}),
        description="comment",
    )
    result = gb.merge_nodes("Dx", "Q", "X", "nope")
    assert result.startswith("Error")
    assert gb.G.has_node("Dx") and gb.G.has_node("Q")


def test_qualifier_always_and_triggered():
    gb = GraphBuilder()
    gb.define_diagnosis_node("RCA_occlusion", "RCA", [S8], quote=quotes(gb, {S8: "RCA occlusion"}))
    gb.define_ecg_node(
        "STE_III_gt_II",
        bool,
        "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
        "STE III>II",
        [S8],
        quote=quotes(gb, {S8: "STE in lead III > lead II"}),
    )
    gb.define_rule_node(
        "RCA_rule",
        "STE_III_gt_II",
        "RCA if III>II",
        [S8],
        quote=quotes(gb, {S8: "STE in lead III > lead II"}),
        diagnosis="RCA_occlusion",
    )
    always = gb.define_qualifier_node(
        "RCA_AV_supply",
        "The RCA usually perfuses the AV node, so proximal occlusion raises AV-block risk.",
        [S8, S46],
        "always",
        quote=quotes(gb, {S8: "The RCA usually perfuses", S46: "The RCA usually perfuses"}),
        description="RCA supplies the AV node",
    )
    assert "successfully" in always
    node = gb.G.nodes["RCA_AV_supply"]
    assert _quote_texts(node["quote"])[S8] == "The RCA usually perfuses"
    assert node["description"] == "RCA supplies the AV node"
    assert "AV-block" in node["text"]
    assert "qualifies" in gb.link_qualifier("RCA_AV_supply", "RCA_occlusion", [S8])

    triggered = gb.define_qualifier_node(
        "AV_block_risk",
        "Proximal RCA identifies patients at risk of advanced AV block.",
        [S12],
        "triggered",
        quote=quotes(gb, {S12: "risk of advanced AV block"}),
        description="proximal RCA, AV-block risk",
    )
    assert "successfully" in triggered
    assert "triggers" in gb.trigger_qualifier("RCA_rule", "AV_block_risk", [S12])
    nested = gb.define_qualifier_node(
        "Pacing_note",
        "Pacing is indicated when slow rate causes low output.",
        [S49],
        "triggered",
        quote=quotes(gb, {S49: "Pacing is indicated"}),
        description="pacing if low output",
    )
    nested_trigger = gb.trigger_qualifier("AV_block_risk", "Pacing_note", [S49])
    assert nested_trigger.startswith("Error")
    assert "merge" in nested_trigger.lower()

    bad = gb.trigger_qualifier("RCA_rule", "RCA_AV_supply", [S8])
    assert bad.startswith("Error")


def test_sources_coerced_from_citation():
    gb = GraphBuilder()
    gb.define_diagnosis_node("STEMI", "stemi", S1, quote=quotes(gb, {S1: "STEMI"}))
    assert gb.G.nodes["STEMI"]["sources"] == [S1]
    assert _quote_texts(gb.G.nodes["STEMI"]["quote"]) == {S1: "STEMI"}


def test_delete_returns_string():
    gb = GraphBuilder()
    gb.define_diagnosis_node("X", "x", [S1], quote=quotes(gb, {S1: "x excerpt"}))
    assert "deleted" in gb.delete_node("X")
    assert "Error" in gb.delete_node("X")


def test_delete_builtin_ecg_feature_is_rejected():
    gb = GraphBuilder()
    for name in ("heart_rate", "ST_deviation_J_point_lead_aVF"):
        result = gb.delete_node(name)
        assert result.startswith("Error")
        assert "builtin" in result.lower()
        assert gb.G.has_node(name)


def test_save_graphml_replaces_without_leaving_temp(tmp_path: Path):
    gb = GraphBuilder()
    path = tmp_path / "Graph.graphml"
    save_graphml(gb.G, path)
    assert path.is_file()
    assert not path.with_name("Graph.graphml.tmp").exists()
    loaded = load_graphml(path)
    assert loaded.number_of_nodes() == gb.G.number_of_nodes()


def test_graphml_roundtrip_save_load_save(tmp_path: Path):
    gb = GraphBuilder()
    gb.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(gb, {S1: "STEMI excerpt"}))
    first = tmp_path / "a.graphml"
    second = tmp_path / "b.graphml"
    save_graphml(gb.G, first)
    loaded = load_graphml(first)
    assert loaded.has_node("STEMI")
    assert loaded.nodes["STEMI"]["label"] == "STEMI"
    assert loaded.nodes["STEMI"]["Name"]
    save_graphml(loaded, second)
    again = load_graphml(second)
    assert again.has_node("STEMI")
    assert again.number_of_nodes() == loaded.number_of_nodes()


def test_load_graph_restores_quote_dict(tmp_path: Path):
    gb = GraphBuilder()
    gb.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(gb, {S1: "STEMI excerpt"}))
    path = tmp_path / "Graph.graphml"
    gb.save_graph(path)
    other = GraphBuilder()
    other.load_graph(path)
    assert _quote_texts(other.G.nodes["STEMI"]["quote"]) == {S1: "STEMI excerpt"}
    assert other.G.nodes["STEMI"]["sources"] == [S1]


def test_builtin_nodes_have_empty_quote():
    gb = GraphBuilder()
    assert gb.G.nodes["heart_rate"]["quote"] == []
    assert gb.G.nodes["ST_deviation_J_point_lead_II"]["quote"] == []


def test_persist_quotes_false_omits_quote_on_nodes(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    missing = gb.define_diagnosis_node("STEMI", "stemi", [S1])
    assert missing.startswith("Error")
    assert "quote" in missing.lower()
    ok = gb.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(gb, {S1: "STEMI excerpt"}))
    assert "successfully" in ok
    assert "quote" not in gb.G.nodes["STEMI"]
    gb.save_graph(tmp_path / "Graph.graphml")
    loaded = GraphBuilder()
    loaded.set_persist_quotes(False)
    loaded.load_graph(tmp_path / "Graph.graphml")
    assert "quote" not in loaded.G.nodes["STEMI"]


def test_missing_quote_is_rejected():
    gb = GraphBuilder()
    result = gb.define_diagnosis_node("STEMI", "stemi", [S1])
    assert result.startswith("Error")
    assert "quote" in result.lower()
    assert not gb.G.has_node("STEMI")


def _fixed_span(section_id: str, text: str, body: str) -> dict:
    start = body.find(text)
    return {
        "text": text,
        "source_id": section_id.split("/")[0],
        "source_version": "1",
        "section_id": section_id,
        "section": "Synthetic",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
    }


def test_quote_span_must_match_the_section():
    gb = GraphBuilder()
    body = "alpha criterion is stated in this synthetic section."
    gb.set_section_record_lookup(
        lambda source_id: {
            "text": body,
            "source_id": "ECG_Emergency_Decision_Making",
            "source_version": "1",
            "section": "Synthetic",
        }
        if source_id == S8
        else None
    )
    ok = gb.define_diagnosis_node(
        "RCA_occlusion",
        "RCA",
        [S8],
        quote=_fixed_span(S8, "alpha criterion", body),
    )
    assert "successfully" in ok
    bad = gb.define_diagnosis_node(
        "Wrong",
        "nope",
        [S8],
        quote={**_fixed_span(S8, "alpha criterion", body), "text": "not in the section"},
    )
    assert bad.startswith("Error")
    assert not gb.G.has_node("Wrong")
    tiny = gb.define_diagnosis_node(
        "Tiny",
        "nope",
        [S8],
        quote=_fixed_span(S8, "alpha", body),
    )
    assert "successfully" in tiny
    assert _quote_texts(gb.G.nodes["Tiny"]["quote"]) == {S8: "alpha"}


def test_string_and_excerpt_maps_are_rejected():
    gb = GraphBuilder()
    result = gb.define_diagnosis_node("STEMI", "stemi", [S1, S2], quote="STEMI excerpt")
    assert result.startswith("Error")
    assert "span" in result.lower()
    mapped = gb.define_diagnosis_node("STEMI", "stemi", [S1], quote={S1: "STEMI excerpt"})
    assert mapped.startswith("Error")
    assert not gb.G.has_node("STEMI")


def test_qualifier_description_is_not_truncated():
    gb = GraphBuilder()
    text = (
        "When V4R is not recorded, infer right-ventricular involvement from "
        "the ratio of anterior ST depression to inferior ST elevation rather "
        "than treating the tracing as a simple non-STEMI."
    )
    long_description = (
        "Use the anterior-depression to inferior-elevation ratio when V4R is missing, "
        "instead of calling the tracing a simple non-STEMI."
    )
    gb.define_qualifier_node(
        "missing_V4R",
        text,
        [S8],
        "always",
        quote=quotes(gb, {S8: "When V4R is not recorded"}),
        description=long_description,
    )
    node = gb.G.nodes["missing_V4R"]
    assert node["description"] == long_description
    omitted = gb.define_qualifier_node(
        "missing_V4R_fallback",
        text,
        [S8],
        "always",
        quote=quotes(gb, {S8: "When V4R is not recorded"}),
    )
    assert "successfully" in omitted
    assert gb.G.nodes["missing_V4R_fallback"]["description"] == text


def test_modify_builtin_node_is_rejected():
    gb = GraphBuilder()
    result = gb.modify_node("heart_rate", new_description="should not stick")
    assert result.startswith("Error")
    assert "builtin" in result.lower()
    assert gb.G.nodes["heart_rate"]["description"] != "should not stick"


def test_modify_ecg_formula_rebuilds_derived_from_edges():
    gb = GraphBuilder()
    gb.define_ecg_node(
        "pattern_a",
        bool,
        "(ST_deviation_J_point_lead_III > 0)",
        "pattern a",
        [S8],
        quote=quotes(gb, {S8: "STE in lead III"}),
    )
    gb.define_ecg_node(
        "pattern_b",
        bool,
        "(ST_deviation_J_point_lead_II > 0)",
        "pattern b",
        [S8],
        quote=quotes(gb, {S8: "STE in lead II"}),
    )
    gb.define_ecg_node(
        "ischemic_ecg_evidence",
        bool,
        "pattern_a",
        "old formula",
        [S8],
        quote=quotes(gb, {S8: "STE in lead III"}),
    )
    assert gb.G.has_edge("pattern_a", "ischemic_ecg_evidence")
    result = gb.modify_node(
        "ischemic_ecg_evidence",
        new_formula="pattern_a or pattern_b",
        new_description="either pattern",
    )
    assert "modified" in result
    node = gb.G.nodes["ischemic_ecg_evidence"]
    assert node["formula"] == "pattern_a or pattern_b"
    assert node["description"] == "either pattern"
    assert gb.G.has_edge("pattern_a", "ischemic_ecg_evidence")
    assert gb.G.has_edge("pattern_b", "ischemic_ecg_evidence")
    assert (gb.G.get_edge_data("pattern_a", "ischemic_ecg_evidence") or {}).get("relationship") == "derived_from"


def test_modify_qualifier_text():
    gb = GraphBuilder()
    gb.define_qualifier_node(
        "missing_V4R",
        "When V4R is not recorded",
        [S8],
        "always",
        quote=quotes(gb, {S8: "When V4R is not recorded"}),
    )
    result = gb.modify_node("missing_V4R", new_text="updated caveat")
    assert "modified" in result
    assert gb.G.nodes["missing_V4R"]["text"] == "updated caveat"


def test_modify_node_merges_quotes():
    gb = GraphBuilder()
    gb.define_diagnosis_node("STEMI", "stemi", [S1], quote=quotes(gb, {S1: "first excerpt"}))
    result = gb.modify_node(
        "STEMI",
        new_description="updated",
        new_sources=[S1, S2],
        new_quote=quotes(gb, {S2: "second excerpt"}),
    )
    assert "modified" in result
    assert gb.G.nodes["STEMI"]["description"] == "updated"
    assert set(gb.G.nodes["STEMI"]["sources"]) == {S1, S2}
    assert _quote_texts(gb.G.nodes["STEMI"]["quote"]) == {S1: "first excerpt", S2: "second excerpt"}


def test_edges_have_no_description():
    gb = GraphBuilder()
    gb.define_diagnosis_node("RCA_occlusion", "RCA", [S8], quote=quotes(gb, {S8: "RCA occlusion"}))
    gb.define_ecg_node(
        "STE_III_gt_II",
        bool,
        "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
        "STE III>II",
        [S8],
        quote=quotes(gb, {S8: "STE in lead III > lead II"}),
    )
    gb.define_rule_node(
        "RCA_rule",
        "STE_III_gt_II",
        "RCA if III>II",
        [S8],
        quote=quotes(gb, {S8: "STE in lead III > lead II"}),
        diagnosis="RCA_occlusion",
    )
    derived = gb.G.get_edge_data("ST_deviation_J_point_lead_III", "STE_III_gt_II")
    triggered = gb.G.get_edge_data("STE_III_gt_II", "RCA_rule")
    result = gb.G.get_edge_data("RCA_rule", "RCA_occlusion")
    assert "description" not in derived
    assert "description" not in triggered
    assert "description" not in result


def test_and_or_and_st_depression_formulas_are_accepted():
    gb = GraphBuilder()
    gb.define_diagnosis_node("rca_occlusion", "RCA", [S8], quote=quotes(gb, {S8: "RCA occlusion"}))
    ok = gb.define_rule_node(
        "rule_rca_occlusion",
        "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II) and (ST_deviation_J_point_lead_I < 0)",
        "III>II and depression in I",
        [S8],
        quote=quotes(gb, {S8: "more ST elevation in lead III than in lead II"}),
        diagnosis="rca_occlusion",
    )
    assert "successfully" in ok
    assert gb.G.has_edge("rule_rca_occlusion", "rca_occlusion")
    depression = gb.define_ecg_node(
        "std_lead_I",
        bool,
        "ST_deviation_J_point_lead_I < 0",
        "ST depression in I",
        [S8],
        quote=quotes(gb, {S8: "ST depression in that lead"}),
    )
    assert "successfully" in depression


def test_numeric_ecg_formula_is_accepted():
    gb = GraphBuilder()
    ok = gb.define_ecg_node(
        "tachycardia",
        bool,
        "heart_rate > 100",
        "sinus tachycardia",
        [S1],
        quote=quotes(gb, {S1: "heart rate above 100"}),
    )
    assert "successfully" in ok
    comparison = gb.define_ecg_node(
        "STE_III_gt_II",
        bool,
        "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
        "STE III>II",
        [S8],
        quote=quotes(gb, {S8: "STE in lead III > lead II"}),
    )
    assert "successfully" in comparison


def test_illegal_relationship_is_rejected():
    gb = GraphBuilder()
    gb.define_diagnosis_node("A", "first", [S1], quote=quotes(gb, {S1: "first excerpt"}))
    gb.define_diagnosis_node("B", "second", [S2], quote=quotes(gb, {S2: "second excerpt"}))
    result = gb.add_or_update_edge("A", "B", "causes", [S1])
    assert result.startswith("Error")
    assert "relationship" in result.lower()
    assert not gb.G.has_edge("A", "B")
    ok = gb.add_or_update_edge("A", "B", "qualifies", [S1])
    assert "added" in ok.lower() or "updated" in ok.lower()


def test_subtype_of_is_diagnosis_to_diagnosis_without_cycles():
    gb = GraphBuilder()
    gb.define_diagnosis_node("child", "child", [S1], quote=quotes(gb, {S1: "child excerpt"}))
    gb.define_diagnosis_node("mid", "mid", [S1], quote=quotes(gb, {S1: "mid excerpt"}))
    gb.define_diagnosis_node("parent", "parent", [S2], quote=quotes(gb, {S2: "parent excerpt"}))
    gb.G.add_node("some_rule", type="Rule")
    refused = gb.add_or_update_edge("some_rule", "parent", "subtype_of", [S1])
    assert refused.startswith("Error")
    assert "Diagnosis -subtype_of-> Diagnosis" in refused
    assert not gb.G.has_edge("some_rule", "parent")
    loop = gb.add_or_update_edge("child", "child", "subtype_of", [S1])
    assert loop.startswith("Error")
    assert "itself" in loop
    assert not gb.G.has_edge("child", "child")
    ok = gb.add_or_update_edge("child", "mid", "subtype_of", [S1])
    assert not ok.startswith("Error"), ok
    edge = gb.G.get_edge_data("child", "mid")
    assert edge["relationship"] == "subtype_of"
    assert edge["relation"] == "subtype_of"
    assert list(edge["sources"]) == [S1]
    second = gb.add_or_update_edge("mid", "parent", "subtype_of", [S1])
    assert not second.startswith("Error"), second
    other_parent = gb.add_or_update_edge("child", "parent", "subtype_of", [S2])
    assert not other_parent.startswith("Error"), other_parent
    cycle = gb.add_or_update_edge("parent", "child", "subtype_of", [S1])
    assert cycle.startswith("Error")
    assert "cycle" in cycle
    assert not gb.G.has_edge("parent", "child")
    again = gb.add_or_update_edge("child", "mid", "subtype_of", [S1, S2])
    assert not again.startswith("Error"), again
    flags = gb.validate_graph()
    assert any(item["item"] == "child" and "results_in" in item["issue"] for item in flags)
    assert any(item["item"] == "parent" and "results_in" in item["issue"] for item in flags)


def test_node_name_must_be_snake_case():
    gb = GraphBuilder()
    result = gb.define_diagnosis_node("Acute MI", "acute mi", [S1], quote=quotes(gb, {S1: "acute MI"}))
    assert result.startswith("Error")
    assert "snake_case" in result
    assert not gb.G.has_node("Acute MI")
    merge = gb.merge_nodes("heart_rate", "PR_interval", "bad name", "nope")
    assert merge.startswith("Error")
    assert "snake_case" in merge


def test_validate_graph_flags_diagnosis_without_activating_rule():
    gb = GraphBuilder()
    gb.define_diagnosis_node("acute_mi", "Acute MI", [S1], quote=quotes(gb, {S1: "acute MI"}))
    gb.define_diagnosis_node("ruled", "Ruled", [S1], quote=quotes(gb, {S1: "ruled diagnosis"}))
    message = gb.define_rule_node(
        "acute_rule",
        "heart_rate > 100",
        "fast rate",
        [S1],
        quote=quotes(gb, {S1: "heart rate"}),
        diagnosis="ruled",
        Name="Acute Rule",
    )
    assert "successfully" in message
    flags = gb.validate_graph()
    uncovered = [
        item for item in flags
        if item["item"] == "acute_mi" and "results_in" in item["issue"]
    ]
    assert len(uncovered) == 1
    assert uncovered[0]["severity"] == "low"
    assert "Attach a Rule when the cited sections support one." in uncovered[0]["issue"]
    assert "Leaving it without a Rule is allowed." in uncovered[0]["issue"]
    assert not any(
        item["item"] == "ruled" and "results_in" in item["issue"] for item in flags
    )


def test_validate_graph_flags_disconnected_literature_node():
    gb = GraphBuilder()
    gb.define_diagnosis_node("orphan_dx", "unlinked", [S1], quote=quotes(gb, {S1: "unlinked diagnosis"}))
    flags = gb.validate_graph()
    assert any("no edges" in item["issue"].lower() for item in flags)


def test_quote_list_per_source_is_stored_and_validated():
    text = "First claim about STEMI. Unrelated middle. Second claim about reperfusion."
    gb = GraphBuilder()
    gb.set_section_text_lookup(lambda source_id: text if source_id == S1 else None)
    ok = gb.define_diagnosis_node(
        "STEMI",
        "stemi",
        [S1],
        quote=quotes(gb, {S1: ["First claim about STEMI", "Second claim about reperfusion"]}),
    )
    assert "successfully" in ok
    assert _quote_texts(gb.G.nodes["STEMI"]["quote"])[S1] == [
        "First claim about STEMI",
        "Second claim about reperfusion",
    ]
    bad_span = {**quotes(gb, {S1: "First claim about STEMI"})[0], "text": "not in the section"}
    bad = gb.define_diagnosis_node(
        "Wrong",
        "nope",
        [S1],
        quote=bad_span,
    )
    assert bad.startswith("Error")
    assert not gb.G.has_node("Wrong")


def test_graph_analysis_tools_list_formulas_and_disconnected():
    import json

    from graph_building.tools import get_graph_analysis_tools

    gb = GraphBuilder()
    gb.define_diagnosis_node("orphan_dx", "unlinked", [S1], quote=quotes(gb, {S1: "unlinked diagnosis"}))
    gb.define_ecg_node(
        "tachycardia",
        bool,
        "heart_rate > 100",
        "fast rate",
        [S1],
        quote=quotes(gb, {S1: "heart rate above 100"}),
    )
    tools = {item.name: item for item in get_graph_analysis_tools(gb)}
    formulas = json.loads(tools["list_formulas"].invoke({}))
    names = {row["label"] for row in formulas}
    assert "tachycardia" in names
    assert "heart_rate" not in names
    disconnected = json.loads(tools["list_disconnected_nodes"].invoke({}))
    assert any(row["label"] == "orphan_dx" for row in disconnected)
    flags = tools["validate_graph"].invoke({})
    assert "orphan_dx" in flags
    assert not any(row["label"] == "ST_deviation_J_point_lead_aVF" for row in disconnected)
    assert "ST_deviation_J_point_lead_aVF" not in flags
    assert gb.G.has_node("ST_deviation_J_point_lead_aVF")
    assert gb.G.degree("ST_deviation_J_point_lead_aVF") == 0


def test_patient_node_and_rule_formula_over_ecg_and_age():
    gb = GraphBuilder()
    gb.define_diagnosis_node("high_smith_risk", "high risk", [S1], quote=quotes(gb, {S1: "risk index"}))
    age = gb.define_patient_node("age", "number", "patient age", [S1], quote=quotes(gb, {S1: "age"}))
    assert "successfully" in age
    assert gb.G.nodes["age"]["type"] == "Patient"
    sbp = gb.define_patient_node(
        "systolic_blood_pressure", "number", "SBP", [S1], quote=quotes(gb, {S1: "systolic"})
    )
    assert "successfully" in sbp
    mixed = gb.define_patient_node(
        "age_over_65",
        "bool",
        "elderly",
        [S1],
        quote=quotes(gb, {S1: "age over 65"}),
        Name="Age over 65",
        formula="age > 65",
    )
    assert "successfully" in mixed
    assert gb.G.has_edge("age", "age_over_65")
    numeric = gb.define_rule_node(
        "smith_index",
        "(heart_rate * age / 5) / systolic_blood_pressure",
        "Smith risk index",
        [S1],
        quote=quotes(gb, {S1: "risk index"}),
        diagnosis="high_smith_risk",
    )
    assert "successfully" in numeric
    assert gb.G.has_edge("heart_rate", "smith_index")
    assert gb.G.has_edge("age", "smith_index")
    assert gb.G.get_edge_data("smith_index", "high_smith_risk")["relationship"] == "results_in"


def test_builtin_and_literature_nodes_store_label_and_name():
    gb = GraphBuilder()
    assert gb.G.nodes["ST_deviation_J_point_lead_I"]["label"] == "ST_deviation_J_point_lead_I"
    assert gb.G.nodes["ST_deviation_J_point_lead_I"]["Name"] == "ST-deviation J-point lead-I"
    assert gb.G.nodes["ST_deviation_J_point_lead_I"]["ecg_feature"]["name"] == "ST_deviation_J_point"
    description = gb.G.nodes["ST_deviation_J_point_lead_I"]["description"]
    assert "ST-deviation at the J-point" in description
    assert "positive is above" in description
    assert "negative is below" in description
    assert "threshold" in description
    assert gb.G.nodes["ST_deviation_60ms_lead_II"]["Name"] == "ST-deviation 60ms lead-II"
    assert gb.G.nodes["ST_deviation_60ms_lead_II"]["ecg_feature"]["name"] == "ST_deviation_60ms"
    assert gb.G.nodes["ST_deviation_80ms_lead_aVF"]["Name"] == "ST-deviation 80ms lead-aVF"
    assert gb.G.nodes["ST_deviation_80ms_lead_aVF"]["ecg_feature"]["name"] == "ST_deviation_80ms"
    assert gb.G.nodes["heart_rate"]["Name"] == "Heart Rate"
    ok = gb.define_diagnosis_node(
        "rca_occlusion",
        "RCA",
        [S8],
        quote=quotes(gb, {S8: "RCA occlusion"}),
        Name="RCA Occlusion",
    )
    assert "successfully" in ok
    node = gb.G.nodes["rca_occlusion"]
    assert node["label"] == "rca_occlusion"
    assert node["Name"] == "RCA Occlusion"
    dup = gb.define_diagnosis_node(
        "proximal_rca_occlusion",
        "proximal",
        [S8],
        quote=quotes(gb, {S8: "RCA occlusion"}),
        Name="rca occlusion",
    )
    assert dup.startswith("Error")
    assert "already used" in dup.lower()
    assert not gb.G.has_node("proximal_rca_occlusion")
    renamed = gb.modify_node("rca_occlusion", new_name="Proximal RCA Occlusion")
    assert "modified" in renamed.lower()
    assert gb.G.nodes["rca_occlusion"]["Name"] == "Proximal RCA Occlusion"


def test_default_name_is_unique_per_node():
    gb = GraphBuilder()
    gb.define_diagnosis_node("acute_mi", "mi", [S1], quote=quotes(gb, {S1: "acute MI"}))
    assert gb.G.nodes["acute_mi"]["Name"]


def test_persist_writes_graphml_from_memory(tmp_path: Path):
    from graph_building.run_state import RunState, discard_run_state, persist_run

    gb = GraphBuilder()
    gb.define_diagnosis_node("rca_occlusion", "RCA", [S1], quote=quotes(gb, {S1: "RCA occlusion"}), Name="RCA Occlusion")
    state = RunState.load(tmp_path)
    state.attach_graph(gb)
    persist_run(tmp_path)
    gb.define_diagnosis_node("lad_occlusion", "LAD", [S2], quote=quotes(gb, {S2: "LAD occlusion"}), Name="LAD Occlusion")
    persist_run(tmp_path)
    discard_run_state(tmp_path)
    resumed = RunState.load(tmp_path)
    loaded = resumed.graph.G
    assert loaded.has_node("rca_occlusion")
    assert loaded.has_node("lad_occlusion")
    discard_run_state(tmp_path)


def test_formula_variable_names_treat_lowercase_booleans_as_literals():
    assert set(formula_variable_names("flag and not other")) == {"flag", "other"}
    assert formula_variable_names("x == false") == ["x"]
    assert formula_variable_names("true and y") == ["y"]


def test_verify_formula_evaluates_lowercase_booleans():
    gb = GraphBuilder()
    gb._GraphBuilder__verify_formula("true and not false")
