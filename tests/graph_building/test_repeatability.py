import json

import pytest

from graph_building.GraphBuilder import GraphBuilder
from graph_building.repeatability import (
    compare_repeatability,
    diagnosis_match_packet,
    diagnosis_name_similarity,
    spans_same_passage,
    tree_similarity,
)
from tests.graph_building.span_factory import SyntheticSections

S1 = "ECG_Emergency_Decision_Making/V1/1"
S8 = "ECG_Emergency_Decision_Making/V1/8"
S12 = "ECG_Emergency_Decision_Making/V1/12"
_SECTIONS = SyntheticSections()


def _quote(source: str, excerpt: str = "excerpt"):
    return _SECTIONS.span(source, excerpt)


def _gb() -> GraphBuilder:
    gb = GraphBuilder()
    gb.set_section_record_lookup(_SECTIONS.lookup)
    return gb


def test_diagnosis_exact_then_candidates_best_first_no_threshold():
    a = _gb()
    b = _gb()
    a.define_diagnosis_node("STEMI", "stemi", [S1], quote=_quote(S1, "STEMI"))
    a.define_diagnosis_node("type_1_MI", "type 1", [S1], quote=_quote(S1, "type 1"))
    a.define_diagnosis_node("RCA_occlusion", "rca", [S8], quote=_quote(S8, "RCA"))
    b.define_diagnosis_node("STEMI", "stemi", [S1], quote=_quote(S1, "STEMI"))
    b.define_diagnosis_node("MI_type_1", "type 1", [S1], quote=_quote(S1, "type 1"))
    b.define_diagnosis_node("LBBB", "lbbb", [S1], quote=_quote(S1, "LBBB"))
    report = compare_repeatability(a.G, b.G)
    assert report["diagnoses"]["exact_matches"] == [{"a": "STEMI", "b": "STEMI"}]
    assert report["diagnoses"]["llm_matches"] == []
    assert report["diagnoses"]["decisions_applied"] is False
    candidates = report["diagnoses"]["candidate_matches"]
    assert [row["a"] for row in candidates] == ["type_1_MI", "RCA_occlusion"]
    assert [row["b"] for row in candidates] == ["MI_type_1", "LBBB"]
    assert candidates[0]["score"] > candidates[1]["score"]
    assert report["diagnoses"]["only_a"] == []
    assert report["diagnoses"]["only_b"] == []
    counts = report["diagnoses"]["counts"]
    assert counts["n_exact"] == 1
    assert counts["n_llm"] == 0
    assert counts["n_candidate"] == 2
    # Proposed pairs are not matched, so each side counts in the union.
    assert counts["n_union"] == 1 + 4
    assert report["summary"]["diagnosis_overlap"]["matched"] == 1
    rows = report["diagnoses"]["rows"]
    assert [row["kind"] for row in rows] == ["exact", "candidate", "candidate"]
    assert rows[1]["a_name"] == "Type 1 MI"
    assert rows[1]["b_name"] == "MI Type 1"
    assert "thresholds" not in report
    json.dumps(report)


def test_extra_diagnosis_is_unmatched_when_one_side_has_more():
    a = _gb()
    b = _gb()
    a.define_diagnosis_node("STEMI", "stemi", [S1], quote=_quote(S1, "STEMI"))
    a.define_diagnosis_node("LBBB", "lbbb", [S1], quote=_quote(S1, "LBBB"))
    b.define_diagnosis_node("STEMI", "stemi", [S1], quote=_quote(S1, "STEMI"))
    report = compare_repeatability(a.G, b.G)
    assert report["diagnoses"]["candidate_matches"] == []
    assert report["diagnoses"]["only_a"] == ["LBBB"]
    assert report["diagnoses"]["only_b"] == []
    assert [row["kind"] for row in report["diagnoses"]["rows"]] == ["exact", "only_a"]


def test_candidate_pair_has_a_rule_board_but_is_not_counted():
    a = _gb()
    b = _gb()
    a.define_diagnosis_node("anterior_STEMI", "anterior", [S1], quote=_quote(S1, "STEMI"))
    b.define_diagnosis_node("pericarditis", "pericarditis", [S1], quote=_quote(S1, "peri"))
    for graph, rule, diagnosis in (
        (a, "rule_a", "anterior_STEMI"),
        (b, "rule_b", "pericarditis"),
    ):
        graph.define_ecg_node(
            "STE_III_gt_II",
            bool,
            "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
            "III>II",
            [S8],
            quote=_quote(S8, "III>II"),
        )
        graph.define_rule_node(rule, "STE_III_gt_II", rule, [S8], quote=_quote(S8, "III>II"), diagnosis=diagnosis)
    report = compare_repeatability(a.G, b.G)
    candidates = [row for row in report["diagnoses"]["rows"] if row["kind"] == "candidate"]
    assert len(candidates) == 1
    assert candidates[0]["a"] == "anterior_STEMI"
    assert candidates[0]["b"] == "pericarditis"
    assert report["rules"]["paired_rules"] == []
    assert report["rules"]["per_diagnosis"] == []
    assert report["symptoms"]["tree_similarity_values"] == []
    board = report["rules"]["boards"][0]
    assert board["diagnosis_a"] == "anterior_STEMI"
    assert board["diagnosis_b"] == "pericarditis"
    assert board["rows"][0]["rule_a"]["id"] == "rule_a"
    assert board["rows"][0]["rule_b"]["id"] == "rule_b"


def test_diagnosis_name_similarity_rewards_reordered_tokens():
    reordered = diagnosis_name_similarity("type_1_MI", "MI_type_1")
    unrelated = diagnosis_name_similarity("RCA_occlusion", "LBBB")
    assert reordered >= 85
    assert unrelated < 85
    assert reordered > unrelated


def test_same_display_name_is_exact_even_when_labels_differ():
    a = _gb()
    b = _gb()
    a.define_diagnosis_node(
        "type_1_mi",
        "a",
        [S1],
        quote=_quote(S1, "type 1"),
        Name="Type 1 myocardial infarction",
    )
    b.define_diagnosis_node(
        "mi_type_1",
        "b",
        [S1],
        quote=_quote(S1, "type 1"),
        Name="type 1 myocardial infarction",
    )
    report = compare_repeatability(a.G, b.G)
    assert report["diagnoses"]["exact_matches"] == [{"a": "type_1_mi", "b": "mi_type_1"}]
    assert report["diagnoses"]["candidate_matches"] == []
    assert report["diagnoses"]["llm_matches"] == []
    assert report["diagnoses"]["rows"][0]["kind"] == "exact"


def test_same_label_is_exact_even_when_display_names_differ():
    a = _gb()
    b = _gb()
    a.define_diagnosis_node("STEMI", "a", [S1], quote=_quote(S1, "STEMI"), Name="ST elevation")
    b.define_diagnosis_node("STEMI", "b", [S1], quote=_quote(S1, "STEMI"), Name="Anterior infarct")
    report = compare_repeatability(a.G, b.G)
    assert report["diagnoses"]["exact_matches"] == [{"a": "STEMI", "b": "STEMI"}]
    assert report["diagnoses"]["candidate_matches"] == []


def test_rule_with_the_same_name_pairs_ahead_of_a_closer_formula():
    a = _gb()
    b = _gb()
    for graph in (a, b):
        graph.define_diagnosis_node("STEMI", "stemi", [S1], quote=_quote(S1, "STEMI"))
        graph.define_ecg_node(
            "STE_III_gt_II",
            bool,
            "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
            "III>II",
            [S8],
            quote=_quote(S8, "III>II"),
        )
        graph.define_ecg_node(
            "STE_aVL_pos",
            bool,
            "(ST_deviation_J_point_lead_aVL > 0)",
            "aVL",
            [S8],
            quote=_quote(S8, "aVL"),
        )
    a.define_rule_node(
        "rule_name",
        "STE_III_gt_II",
        "shared",
        [S8],
        quote=_quote(S8, "III>II"),
        diagnosis="STEMI",
        Name="Shared title",
    )
    b.define_rule_node(
        "rule_other",
        "STE_III_gt_II",
        "closer formula",
        [S8],
        quote=_quote(S8, "III>II"),
        diagnosis="STEMI",
        Name="Different title",
    )
    b.define_rule_node(
        "rule_shared",
        "STE_aVL_pos",
        "same name",
        [S8],
        quote=_quote(S8, "aVL"),
        diagnosis="STEMI",
        Name="Shared title",
    )
    report = compare_repeatability(a.G, b.G)
    # Same formula pairs. A shared title with a different formula stays open.
    paired = report["rules"]["per_diagnosis"][0]["paired"]
    assert paired == [{"rule_a": "rule_name", "rule_b": "rule_other"}]
    assert "rule_shared" in report["rules"]["per_diagnosis"][0]["only_b"]


def test_identical_names_count_as_exact_not_fuzzy():
    a = _gb()
    b = _gb()
    a.define_diagnosis_node("STEMI", "stemi", [S1], quote=_quote(S1, "STEMI"))
    b.define_diagnosis_node("STEMI", "stemi", [S1], quote=_quote(S1, "STEMI"))
    report = compare_repeatability(a.G, b.G)
    assert report["diagnoses"]["counts"]["n_exact"] == 1
    assert report["diagnoses"]["counts"]["n_llm"] == 0
    assert report["diagnoses"]["counts"]["n_candidate"] == 0
    assert report["diagnoses"]["llm_matches"] == []
    assert report["diagnoses"]["candidate_matches"] == []


def test_rule_count_diff_on_same_diagnosis():
    a = _gb()
    b = _gb()
    for gb in (a, b):
        gb.define_diagnosis_node("STEMI", "stemi", [S1], quote=_quote(S1, "STEMI"))
        gb.define_ecg_node(
            "STE_III_gt_II",
            bool,
            "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
            "III>II",
            [S8],
            quote=_quote(S8, "III>II"),
        )
    a.define_ecg_node(
        "STE_aVL_pos",
        bool,
        "(ST_deviation_J_point_lead_aVL > 0)",
        "aVL",
        [S8],
        quote=_quote(S8, "aVL"),
    )
    a.define_rule_node("r1", "STE_III_gt_II", "r1", [S8], quote=_quote(S8, "III>II"), diagnosis="STEMI")
    a.define_rule_node("r2", "STE_aVL_pos", "r2", [S8], quote=_quote(S8, "aVL"), diagnosis="STEMI")
    b.define_rule_node("r1", "STE_III_gt_II", "r1", [S8], quote=_quote(S8, "III>II"), diagnosis="STEMI")
    report = compare_repeatability(a.G, b.G)
    row = report["rules"]["per_diagnosis"][0]
    assert row["n_a"] == 2
    assert row["n_b"] == 1
    assert row["equal"] is False
    assert row["abs_diff"] == 1
    assert report["rules"]["equal_count"] == 0
    assert report["rules"]["count_diff_values"] == [1]
    board = report["rules"]["boards"][0]
    assert board["diagnosis_a"] == "STEMI"
    assert board["diagnosis_b"] == "STEMI"
    assert [row["rule_a"]["id"] if row["rule_a"] else None for row in board["rows"]] == ["r1", "r2"]
    assert [row["rule_b"]["id"] if row["rule_b"] else None for row in board["rows"]] == ["r1", None]
    paired = board["rows"][0]
    assert paired["tree_similarity"] == 1.0
    card = paired["rule_a"]
    assert card["formula"] == "STE_III_gt_II"
    assert card["text"] == "r1"
    assert card["children"][0]["id"] == "STE_III_gt_II"
    assert "ST_deviation_J_point_lead_III" in card["children"][0]["formula"]
    assert "value" not in card
    assert "indexes" not in card
    assert "value" not in card["children"][0]
    assert "indexes" not in card["children"][0]


def test_equivalent_formulas_different_intermediate_names():
    a = _gb()
    b = _gb()
    for gb in (a, b):
        gb.define_diagnosis_node("RCA_occlusion", "rca", [S8], quote=_quote(S8, "RCA"))
    a.define_ecg_node(
        "STE_III_gt_II",
        bool,
        "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
        "III>II",
        [S8],
        quote=_quote(S8, "III>II"),
    )
    a.define_rule_node("rca_rule", "STE_III_gt_II", "r", [S8], quote=_quote(S8, "III>II"), diagnosis="RCA_occlusion")
    b.define_ecg_node(
        "inferior_III_over_II",
        bool,
        "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
        "III>II",
        [S8],
        quote=_quote(S8, "III>II"),
    )
    b.define_rule_node(
        "other_rule",
        "inferior_III_over_II",
        "r",
        [S8],
        quote=_quote(S8, "III>II"),
        diagnosis="RCA_occlusion",
    )
    report = compare_repeatability(a.G, b.G)
    assert report["symptoms"]["tree_similarity_values"] == [1.0]
    assert report["symptoms"]["exact_tree_count"] == 1
    assert report["symptoms"]["exact_tree_fraction"] == 1.0


def test_reversed_comparison_is_not_exact_tree():
    score, exact, leaves = tree_similarity(
        "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II)",
        "(ST_deviation_J_point_lead_II > ST_deviation_J_point_lead_III)",
    )
    assert exact is False
    assert score < 1.0
    assert leaves == 1.0


def _ok(result: str) -> None:
    assert not str(result).startswith("Error")
    assert not str(result).startswith("ArithmeticError")


def test_summary_scores_passage_rule_and_marked_differences():
    a = _gb()
    b = _gb()
    shared = _SECTIONS.span(S12, "ABCDEFGH")
    overlap = _SECTIONS.span(S12, "CDEF")
    only_a_span = _SECTIONS.span(S1, "AAAA")
    only_b_span = _SECTIONS.span(S8, "BBBB")
    assert spans_same_passage(shared, overlap)
    assert not spans_same_passage(shared, only_a_span)
    touching = {"section_id": S1, "start": only_a_span["end"], "end": only_a_span["end"] + 4}
    assert not spans_same_passage(only_a_span, touching)
    assert not spans_same_passage(
        {"section_id": S1, "start": 0, "end": 4},
        {"section_id": S8, "start": 0, "end": 4},
    )

    for graph in (a, b):
        _ok(graph.define_diagnosis_node("STEMI", "stemi", [S12], quote=shared))
        _ok(graph.define_diagnosis_node("LBBB", "lbbb", [S8], quote=only_b_span))
    _ok(a.define_diagnosis_node("RCA_occlusion", "rca", [S1], quote=only_a_span))
    _ok(
        a.define_ecg_node(
            "st_cut",
            bool,
            "(ST_deviation_J_point_lead_aVL >= 1)",
            "st",
            [S12],
            quote=shared,
        )
    )
    _ok(
        b.define_ecg_node(
            "st_cut",
            bool,
            "(1 <= ST_deviation_J_point_lead_aVL)",
            "st",
            [S12],
            quote=overlap,
        )
    )
    _ok(
        a.define_ecg_node(
            "iii_cut",
            bool,
            "(ST_deviation_J_point_lead_III > 0)",
            "iii",
            [S1],
            quote=only_a_span,
        )
    )
    _ok(
        b.define_ecg_node(
            "ii_cut",
            bool,
            "(ST_deviation_J_point_lead_II > 1)",
            "ii",
            [S8],
            quote=only_b_span,
        )
    )
    _ok(a.define_rule_node(
        "rule_a", "st_cut and iii_cut", "a", [S1], quote=only_a_span, diagnosis="STEMI", Name="ST rule",
    ))
    _ok(b.define_rule_node(
        "rule_b", "st_cut and ii_cut", "b", [S8], quote=only_b_span, diagnosis="STEMI", Name="ST rule",
    ))
    # Second matched diagnosis has no rules, so it does not add a paired rule.
    report = compare_repeatability(a.G, b.G)

    counts = report["diagnoses"]["counts"]
    matched = counts["n_exact"] + counts["n_llm"]
    assert matched == 2
    assert counts["n_union"] == 3
    overlap_score = report["summary"]["diagnosis_overlap"]
    assert overlap_score["value"] == round(matched / counts["n_union"], 4)
    assert overlap_score["matched"] == matched
    assert "union" in overlap_score["explanation"]

    trees = report["symptoms"]["tree_similarity_values"]
    assert trees == []
    rule_score = report["summary"]["rule_agreement"]
    assert rule_score["paired_rules"] == 0
    assert "one-sided" in rule_score["explanation"]

    threshold = report["summary"]["threshold_agreement"]
    # The rules are not an exact formula, so no cut-off is in a paired rule.
    assert threshold["shared"] == 0
    assert threshold["equal"] == 0
    assert threshold["value"] is None

    citation = report["summary"]["citation_overlap"]
    assert citation["passages"] >= 2
    assert citation["shared_passages"] >= 1
    assert citation["value"] == round(citation["shared_passages"] / citation["passages"], 4)
    assert "overlapping" in citation["explanation"]
    assert report["summary"]["patient_agreement"]["value"] is None
    assert "evaluation test set" in report["summary"]["patient_agreement"]["explanation"]

    coverage = report["source_coverage"]
    assert "overlap" in coverage["passage_rule"]
    sections = {
        (source["source_id"], section["section_id"]): section
        for source in coverage["sources"]
        for section in source["sections"]
    }
    shared_section = sections[("ECG_Emergency_Decision_Making", S12)]
    assert shared_section["a"] is True and shared_section["b"] is True
    only_a_section = sections[("ECG_Emergency_Decision_Making", S1)]
    both_section = sections[("ECG_Emergency_Decision_Making", S8)]
    assert only_a_section["a"] is True and only_a_section["b"] is False
    assert both_section["a"] is True and both_section["b"] is True
    assert citation["shared_passages"] == 2
    assert citation["passages"] == 3
    assert citation["value"] == 0.6667

    stemi = next(row for row in report["rules"]["per_diagnosis"] if row["diagnosis_a"] == "STEMI")
    # Different formulas are not paired in code. They stay open for the model.
    assert stemi["paired"] == []
    assert stemi["only_a"] and stemi["only_b"]
    json.dumps(report)


def test_changed_threshold_is_marked_and_lowers_threshold_agreement():
    a = _gb()
    b = _gb()
    quote = _quote(S1, "one millimetre")
    for graph, cut in ((a, "(ST_deviation_J_point_lead_aVL >= 1)"), (b, "(ST_deviation_J_point_lead_aVL >= 2)")):
        _ok(graph.define_diagnosis_node("STEMI", "stemi", [S1], quote=quote))
        _ok(graph.define_ecg_node("st_cut", bool, cut, "st", [S1], quote=quote))
        _ok(graph.define_rule_node("rule", "st_cut", "r", [S1], quote=quote, diagnosis="STEMI"))
    report = compare_repeatability(a.G, b.G)
    # Different numeric cut-offs are not an exact formula, so nothing is paired.
    threshold = report["summary"]["threshold_agreement"]
    assert threshold["shared"] == 0
    row = report["rules"]["per_diagnosis"][0]
    assert row["paired"] == []
    assert row["only_a"] and row["only_b"]


def test_empty_graphs_leave_ratio_scores_empty():
    report = compare_repeatability(_gb().G, _gb().G)
    summary = report["summary"]
    assert summary["diagnosis_overlap"]["value"] is None
    assert summary["rule_agreement"]["value"] is None
    assert summary["threshold_agreement"]["value"] is None
    assert summary["citation_overlap"]["value"] is None
    assert summary["patient_agreement"]["value"] is None
    assert report["source_coverage"]["sources"] == []


def test_qualifier_source_jaccard():
    a = _gb()
    b = _gb()
    for gb in (a, b):
        gb.define_diagnosis_node("RCA_occlusion", "rca", [S8], quote=_quote(S8, "RCA"))
    a.define_qualifier_node(
        "q_a",
        "RCA supplies AV node",
        [S8, S12],
        "always",
        quote=[_quote(S8, "RCA"), _quote(S12, "AV")],
        description="anatomy",
    )
    a.link_qualifier("q_a", "RCA_occlusion", [S8])
    b.define_qualifier_node(
        "q_b",
        "AV node from RCA",
        [S8],
        "always",
        quote=_quote(S8, "RCA"),
        description="anatomy",
    )
    b.link_qualifier("q_b", "RCA_occlusion", [S8])
    report = compare_repeatability(a.G, b.G)
    assert 0.5 in report["qualifiers"]["source_jaccard_values"]
    assert report["qualifiers"]["mean_jaccard"] == 0.5
    assert report["qualifiers"]["identical_source_set_count"] == 0


def _three_diagnoses():
    a = _gb()
    b = _gb()
    a.define_diagnosis_node("STEMI", "stemi text", [S1], quote=_quote(S1, "STEMI quote"))
    a.define_diagnosis_node("type_1_MI", "type one text", [S1], quote=_quote(S1, "type one quote"))
    a.define_diagnosis_node("RCA_occlusion", "rca text", [S8], quote=_quote(S8, "rca quote"))
    b.define_diagnosis_node("STEMI", "stemi text", [S1], quote=_quote(S1, "STEMI quote"))
    b.define_diagnosis_node("MI_type_1", "mi type text", [S1], quote=_quote(S1, "mi type quote"))
    b.define_diagnosis_node("LBBB", "lbbb text", [S1], quote=_quote(S1, "lbbb quote"))
    return a, b


def test_match_packet_omits_exact_pairs_and_keeps_quotes():
    a, b = _three_diagnoses()
    packet = diagnosis_match_packet(a.G, b.G)
    assert packet["exact"] == [{"a": "STEMI", "b": "STEMI"}]
    open_ids = {item["id"] for item in packet["open_a"]} | {item["id"] for item in packet["open_b"]}
    assert "STEMI" not in open_ids
    assert packet["candidates"][0]["a"] == "type_1_MI"
    assert packet["candidates"][0]["score"] >= packet["candidates"][1]["score"]
    detail = packet["candidates"][0]["a_detail"]
    assert detail["description"] == "type one text"
    assert detail["quotes"] == ["type one quote"]
    assert "source_id" not in detail
    assert packet["leftover_a"] == []
    assert packet["leftover_b"] == []


def test_saved_decisions_confirm_a_pair_and_leave_the_rest_unmatched():
    a, b = _three_diagnoses()
    decisions = {
        "pairs": [{"a": "type_1_MI", "b": "MI_type_1", "reason": "same infarction"}],
        "unmatched_a": [],
        "unmatched_b": [],
    }
    report = compare_repeatability(a.G, b.G, decisions=decisions)
    diagnoses = report["diagnoses"]
    assert diagnoses["decisions_applied"] is True
    assert diagnoses["candidate_matches"] == []
    llm = diagnoses["llm_matches"]
    assert llm == [
        {
            "a": "type_1_MI",
            "b": "MI_type_1",
            "score": llm[0]["score"],
            "reason": "same infarction",
        }
    ]
    assert diagnoses["only_a"] == ["RCA_occlusion"]
    assert diagnoses["only_b"] == ["LBBB"]
    assert diagnoses["counts"]["n_exact"] == 1
    assert diagnoses["counts"]["n_llm"] == 1
    assert diagnoses["counts"]["n_candidate"] == 0
    assert report["summary"]["diagnosis_overlap"]["matched"] == 2
    kinds = [row["kind"] for row in diagnoses["rows"]]
    assert kinds == ["exact", "llm", "only_a", "only_b"]
    assert diagnoses["rows"][1]["reason"] == "same infarction"


def test_saved_decisions_can_switch_pairs_and_ignore_exact_ids():
    a, b = _three_diagnoses()
    decisions = {
        "pairs": [
            {"a": "STEMI", "b": "LBBB", "reason": "not eligible"},
            {"a": "type_1_MI", "b": "LBBB", "reason": "switched"},
            {"a": "RCA_occlusion", "b": "LBBB", "reason": "reuses LBBB"},
        ]
    }
    report = compare_repeatability(a.G, b.G, decisions=decisions)
    llm = report["diagnoses"]["llm_matches"]
    assert [(row["a"], row["b"], row["reason"]) for row in llm] == [
        ("type_1_MI", "LBBB", "switched")
    ]
    assert report["diagnoses"]["exact_matches"] == [{"a": "STEMI", "b": "STEMI"}]
    assert report["diagnoses"]["only_a"] == ["RCA_occlusion"]
    assert report["diagnoses"]["only_b"] == ["MI_type_1"]


def test_repeatability_cli_loads_saved_decisions_and_match_flag(capsys, monkeypatch):
    from graph_building.repeatability import main

    loaded = {"pairs": [{"a": "type_1_MI", "b": "MI_type_1", "reason": "saved"}], "unmatched_a": [], "unmatched_b": []}
    calls = {"load": 0, "match": 0}

    def fake_load(path_a: str, path_b: str):
        calls["load"] += 1
        assert (path_a, path_b) == ("a.graphml", "b.graphml")
        return loaded

    def fake_match(path_a: str, path_b: str):
        calls["match"] += 1
        return {"pairs": [{"a": "p", "b": "q", "reason": "fresh"}], "unmatched_a": [], "unmatched_b": []}

    captured: dict[str, object] = {}

    def fake_compare(path_a, path_b, **kwargs):
        captured["paths"] = (path_a, path_b)
        captured["decisions"] = kwargs.get("decisions")
        assert "diagnosis_threshold" not in kwargs
        return {"diagnoses": {"rows": []}}

    monkeypatch.setattr("app.diagnosis_match_cache.load_match_cache", fake_load)
    monkeypatch.setattr("app.diagnosis_matcher.match_saved", fake_match)
    monkeypatch.setattr("graph_building.repeatability.compare_repeatability", fake_compare)

    assert main(["a.graphml", "b.graphml"]) == 0
    assert calls == {"load": 1, "match": 0}
    assert captured["decisions"] == loaded
    capsys.readouterr()

    assert main(["a.graphml", "b.graphml", "--match-diagnoses"]) == 0
    assert calls == {"load": 1, "match": 1}
    assert captured["decisions"]["pairs"][0]["reason"] == "fresh"

    with pytest.raises(SystemExit):
        main(["a.graphml", "b.graphml", "--diagnosis-threshold", "10"])


def test_empty_decisions_mark_every_non_exact_diagnosis_unmatched():
    a, b = _three_diagnoses()
    report = compare_repeatability(a.G, b.G, decisions={"pairs": []})
    assert report["diagnoses"]["candidate_matches"] == []
    assert report["diagnoses"]["llm_matches"] == []
    assert report["diagnoses"]["only_a"] == ["RCA_occlusion", "type_1_MI"]
    assert report["diagnoses"]["only_b"] == ["LBBB", "MI_type_1"]
    assert report["summary"]["diagnosis_overlap"]["matched"] == 1
