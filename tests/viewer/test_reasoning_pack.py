import json

import networkx as nx

from tests.graph_building.span_factory import quotes
from kb.qualifier_context import (
    build_reasoning_context_pack,
    patient_context_from_subject,
)
from reasoning.pack import render_case_file, build_case_pack, should_skip_reasoning_llm
from kb.display_names import default_display_name


def _beats(n: int, *, fs: int = 500) -> list[dict]:
    return [
        {"ordinal": i, "r_peak_sample": 100 * (i + 1), "time_s": (i + 1) * 0.2}
        for i in range(n)
    ]


def _ste_rule(*, satisfied: bool = True) -> dict:
    values = [0.3, 0.6, 1.8, 2.2, 1.9, 2.1, 2.0, 2.0, 2.0]
    flags = [False, False, True, True, True, True, True, True, True]
    return {
        "rule_name": "stemi_rule",
        "satisfied": satisfied,
        "resulting_diagnoses": ["STEMI"],
        "value": flags,
        "beat_ids": list(range(9)),
        "triggered_symptoms": [
            {
                "node_name": "ST_deviation_J_point_lead_V3",
                "value": values,
                "beat_ids": list(range(9)),
                "components": [],
            }
        ],
    }


def _stemi_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("STEMI", type="Diagnosis")
    graph.add_node("stemi_rule", type="Rule")
    graph.add_node("ST_deviation_J_point_lead_V3", type="ECG")
    graph.add_edge("ST_deviation_J_point_lead_V3", "stemi_rule", relationship="triggers")
    graph.add_edge("stemi_rule", "STEMI", relationship="results_in")
    return graph


def _rca_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("RCA_occlusion", type="Diagnosis", description="RCA")
    graph.add_node("STE_III_gt_II", type="ECG")
    graph.add_node("RCA_rule", type="Rule")
    graph.add_node(
        "anatomy",
        type="Qualifier",
        activation="always",
        text="RCA supplies AV node; consider AV block when RCA is the candidate.",
        description="RCA supplies AV node",
        quote=quotes(graph, {"s8": "RCA supplies AV node"}),
        sources=["s8"],
    )
    graph.add_node(
        "av_risk",
        type="Qualifier",
        activation="triggered",
        text="risk of AV block after proximal RCA occlusion",
        description="AV-block risk",
        quote=quotes(graph, {"s12": "risk of AV block"}),
        sources=["s12"],
    )
    graph.add_edge("STE_III_gt_II", "RCA_rule", relationship="triggers")
    graph.add_edge("RCA_rule", "RCA_occlusion", relationship="results_in")
    graph.add_edge("anatomy", "RCA_occlusion", relationship="qualifies")
    graph.add_edge("RCA_rule", "av_risk", relationship="triggers")
    graph.add_edge("av_risk", "RCA_occlusion", relationship="qualifies")
    return graph


def _gt_labels() -> dict:
    return {
        "patient_values": {"age": 43, "sex": "male", "height": 178},
        "documents": [{
            "name": "top-level-doc-secret.pdf",
            "link": "/tmp/top-level-doc-secret.pdf",
            "text": "TOP LEVEL DOCUMENT BODY",
        }],
        "subject": {
            "id": "subject-only-id-secret",
            "age": 991,
            "sex": "label-sex-secret",
            "height": 111,
            "heart_axis": "normal",
            "report": "sinus rhythm with artifact",
            "notes": "ok",
            "human_validated": True,
            "infarct_stage": "acute (stadium I)",
            "infarct_stage_2": "unknown",
            "documents": [
                {
                    "name": "giant-report.pdf",
                    "link": "/tmp/giant-report.pdf",
                    "text": "HUGE BODY SHOULD NOT DUMP",
                }
            ],
        },
        "diagnoses": [{"id": "AMI", "label": "AMI-dataset-chip"}],
        "delineation": {"II": {"R_peaks": [100, 200]}},
        "regions": [{"artery": "LAD"}],
        "events": [{"label": "balloon-up"}],
        "territories": [{"name": "balloon-territory-LAD"}],
        "dataset": "ptb_xl",
        "record_id": "00400_hr",
    }


def test_all_diagnoses_packed_fired_unfired_with_and_without_qualifiers():
    graph = nx.DiGraph()
    graph.add_node("STEMI", type="Diagnosis")
    graph.add_node("MINOCA", type="Diagnosis")
    graph.add_node("plain", type="Diagnosis")
    graph.add_node("lbbb", type="Diagnosis")
    graph.add_node("stemi_q", type="Qualifier", activation="always", text="stemi caveat")
    graph.add_node("minoca_q", type="Qualifier", activation="always", text="consider MINOCA")
    graph.add_node("stemi_rule", type="Rule")
    graph.add_node("ST_deviation_J_point_lead_V3", type="ECG")
    graph.add_edge("stemi_q", "STEMI", relationship="qualifies")
    graph.add_edge("minoca_q", "MINOCA", relationship="qualifies")
    graph.add_edge("ST_deviation_J_point_lead_V3", "stemi_rule", relationship="triggers")
    graph.add_edge("stemi_rule", "STEMI", relationship="results_in")
    pack = build_case_pack(
        graph,
        visualization=[_ste_rule()],
        beats=_beats(9),
        window_start_s=0.0,
        window_end_s=10.0,
    )
    names = {dx["id"] for dx in pack["diagnoses"]}
    assert names == {"STEMI", "MINOCA", "plain", "lbbb"}
    assert pack["has_diagnoses"] is True
    by_id = {dx["id"]: dx for dx in pack["diagnoses"]}
    assert by_id["STEMI"]["active_ordinals"] == list(range(2, 9))
    assert by_id["plain"]["active_ordinals"] == []
    assert by_id["lbbb"]["active_ordinals"] == []
    assert any(q["id"] == "stemi_q" for q in by_id["STEMI"]["qualifiers"])
    assert not any(q["id"] == "minoca_q" for q in by_id["MINOCA"]["qualifiers"])
    assert "minoca_q" in by_id["MINOCA"]["inactive_qualifiers"]
    assert by_id["plain"]["qualifiers"] == []
    assert "plain" in pack["case_file"]
    assert "lbbb" in pack["case_file"]


def test_should_skip_reasoning_llm_when_no_diagnoses():
    assert should_skip_reasoning_llm(None) is False
    assert should_skip_reasoning_llm({"has_diagnoses": False, "diagnoses": []}) is True
    assert should_skip_reasoning_llm({"has_diagnoses": True, "diagnoses": []}) is True
    assert should_skip_reasoning_llm({"has_diagnoses": True, "diagnoses": [{"id": "STEMI"}]}) is False


def test_zero_diagnosis_nodes_skips_model_note():
    graph = nx.DiGraph()
    graph.add_node("ST_deviation_J_point_lead_V3", type="ECG")
    pack = build_case_pack(graph, visualization=[], beats=_beats(3), signal_id="builtin:ptb_xl/00400_hr")
    assert pack["has_diagnoses"] is False
    assert pack["diagnoses"] == []
    assert pack["families"] == []
    assert "no Diagnosis" in pack["case_file"] or "no model call" in pack["case_file"]
    assert "Math stands" in pack["case_file"]


def test_ground_truth_stripped_from_pack_and_case_file():
    graph = _stemi_graph()
    labels = _gt_labels()
    pack = build_case_pack(
        graph,
        visualization=[_ste_rule()],
        beats=_beats(9),
        labels=labels,
        signal_id="builtin:ptb_xl/00400_hr",
        window_start_s=0.0,
        window_end_s=10.0,
    )
    blob = " ".join(
        [
            pack["patient_context"],
            pack["case_file"],
            " ".join(f"{k}:{v}" for k, v in pack["patient"].items()),
            json.dumps(pack["documents"]),
        ]
    )
    assert "age" in pack["patient"]
    assert "sex" in pack["patient"]
    assert "report" not in pack["patient"]
    assert "heart_axis" not in pack["patient"]
    assert "human_validated" not in pack["patient"]
    assert "43" in pack["patient_context"]
    assert "male" in pack["patient_context"]
    assert "sinus rhythm with artifact" not in blob
    assert "infarct_stage" not in pack["patient"]
    assert "infarct_stage" not in pack["patient_context"]
    assert "infarct_stage" not in pack["case_file"]
    assert "AMI-dataset-chip" not in blob
    assert "balloon-territory" not in blob
    assert "balloon-up" not in pack["case_file"]
    assert "delineation" not in pack["case_file"]
    assert "diagnoses" not in pack["patient"]
    assert "subject-only-id-secret" not in blob
    assert "TOP LEVEL DOCUMENT BODY" not in blob
    assert "top-level-doc-secret" not in blob


def test_patient_context_from_subject_strips_blocked_keys_and_documents():
    subject = {
        "age": 43,
        "sex": "male",
        "heart_axis": "normal",
        "report": "sinus rhythm with artifact",
        "human_validated": True,
        "infarct_stage": "acute (stadium I)",
        "documents": [
            {
                "name": "giant-report.pdf",
                "link": "/tmp/giant-report.pdf",
                "text": "HUGE BODY SHOULD NOT DUMP",
            }
        ],
    }
    text = patient_context_from_subject(subject)
    assert "age: 43" in text
    assert "sex: male" in text
    assert "sinus rhythm with artifact" not in text
    assert "heart_axis" not in text
    assert "human_validated" not in text
    assert "infarct_stage" not in text
    assert "giant-report.pdf" not in text
    assert "HUGE BODY" not in text
    assert "991" not in json.dumps(
        build_case_pack(
            _stemi_graph(),
            visualization=[_ste_rule()],
            beats=_beats(9),
            labels=_gt_labels(),
        )["patient"]
    )
    pack = build_case_pack(
        _stemi_graph(),
        visualization=[_ste_rule()],
        beats=_beats(9),
        labels=_gt_labels(),
        documents=[{"name": "note.pdf", "link": "/tmp/note.pdf"}],
    )
    assert "note.pdf" in pack["case_file"]
    assert "HUGE BODY SHOULD NOT DUMP" not in pack["case_file"]
    assert pack["documents"] == [{"name": "note.pdf", "link": "/tmp/note.pdf"}]


def test_ste_mm_summaries_true_vs_false_no_double_scale():
    graph = _stemi_graph()
    pack = build_case_pack(
        graph,
        visualization=[_ste_rule()],
        beats=_beats(9),
        window_start_s=0.0,
        window_end_s=10.0,
    )
    dx = next(item for item in pack["diagnoses"] if item["id"] == "STEMI")
    feat = next(item for item in dx["features"] if item["id"] == "ST_deviation_J_point_lead_V3")
    assert feat["unit"] == "mm"
    assert feat["true_ordinals"] == list(range(2, 9))
    assert feat["false_ordinals"] == [0, 1]
    assert feat["true"]["min"] == 1.8
    assert feat["true"]["max"] == 2.2
    assert abs(feat["true"]["mean"] - 2.0) < 1e-9
    assert feat["false"]["min"] == 0.3
    assert feat["false"]["max"] == 0.6
    text = pack["case_file"]
    assert "mm" in text
    assert "1.8" in text
    assert "2.2" in text
    assert "0.3" in text
    assert "18-22" not in text
    assert "18–22" not in text
    assert "18.0" not in text
    assert feat["true"]["max"] < 10
    assert "2-8" in text


def test_active_vs_inactive_ordinals_compact_ranges():
    pack = build_case_pack(
        _stemi_graph(),
        visualization=[_ste_rule()],
        beats=_beats(9),
        window_start_s=0.0,
        window_end_s=10.0,
    )
    dx = next(item for item in pack["diagnoses"] if item["id"] == "STEMI")
    assert dx["active_ordinals"] == list(range(2, 9))
    assert dx["inactive_ordinals"] == [0, 1]
    assert "2-8" in pack["case_file"]
    assert "0-1" in pack["case_file"]


def test_inactive_triggered_qualifier_not_dumped_active_included():
    graph = _rca_graph()
    visualization = [
        {
            "rule_name": "RCA_rule",
            "satisfied": False,
            "resulting_diagnoses": ["RCA_occlusion"],
            "value": [False, False],
            "beat_ids": [0, 1],
            "triggered_symptoms": [
                {
                    "node_name": "STE_III_gt_II",
                    "value": [False, False],
                    "beat_ids": [0, 1],
                    "components": [],
                }
            ],
        }
    ]
    pack = build_case_pack(graph, visualization=visualization, beats=_beats(2))
    dx = next(item for item in pack["diagnoses"] if item["id"] == "RCA_occlusion")
    active_ids = {item["id"] for item in dx["qualifiers"]}
    assert "anatomy" not in active_ids
    assert "av_risk" not in active_ids
    assert "anatomy" in dx["inactive_qualifiers"]
    assert "av_risk" in dx["inactive_qualifiers"]
    text = pack["case_file"]
    assert "risk of AV block after proximal RCA occlusion" not in text
    assert "inactive, not in play" in text
    fired = [
        {
            **visualization[0],
            "satisfied": True,
            "value": [True, False],
            "triggered_symptoms": [
                {
                    "node_name": "STE_III_gt_II",
                    "value": [True, False],
                    "beat_ids": [0, 1],
                    "components": [],
                }
            ],
        }
    ]
    fired_pack = build_case_pack(graph, visualization=fired, beats=_beats(2))
    fired_dx = next(item for item in fired_pack["diagnoses"] if item["id"] == "RCA_occlusion")
    fired_ids = {item["id"] for item in fired_dx["qualifiers"]}
    assert "anatomy" in fired_ids
    assert "av_risk" in fired_ids
    assert "risk of AV block after proximal RCA occlusion" in fired_pack["case_file"]


def test_allowed_link_index_has_human_feature_labels():
    pack = build_case_pack(
        _stemi_graph(),
        visualization=[_ste_rule()],
        beats=_beats(9),
        labels={"patient_values": {"age": 43, "sex": "male"}, "subject": {"age": 991}},
        signal_id="builtin:ptb_xl/00400_hr",
        window_start_s=0.0,
        window_end_s=10.0,
    )
    links = pack["allowed_links"]
    assert all({"scheme", "id", "label", "href"} <= set(item) for item in links)
    feature = next(item for item in links if item["scheme"] == "feature" and item["id"] == "ST_deviation_J_point_lead_V3")
    assert feature["href"] == "feature:ST_deviation_J_point_lead_V3"
    assert "ST-deviation" in feature["label"]
    assert "J-point" in feature["label"]
    assert feature["label"] != "ST_deviation_J_point_lead_V3" or "J-point" in default_display_name("ST_deviation_J_point_lead_V3")
    assert any(item["scheme"] == "node" and item["id"] == "STEMI" for item in links)
    assert any(item["scheme"] == "rule" and item["id"] == "stemi_rule" for item in links)
    assert any(item["scheme"] == "patient" and item["id"] == "age" for item in links)
    assert any(item["scheme"] == "beat" and item["id"] == "0" for item in links)


def test_node_history_excerpts_in_pack_and_case_file():
    history = {
        "events": [
            {
                "node": "STEMI",
                "quotes": [{
                    "text": "exact sentence about anterior STEMI",
                    "source_id": "ECG_Emergency_Decision_Making",
                    "source_version": "V1",
                    "section_id": "ECG_Emergency_Decision_Making/V1/8",
                    "section": "Synthetic",
                    "start": 0,
                    "end": 36,
                    "span_kind": "verbatim",
                }],
            }
        ]
    }
    pack = build_case_pack(
        _stemi_graph(),
        visualization=[_ste_rule()],
        beats=_beats(9),
        node_history=history,
    )
    rows = pack["excerpts"]["STEMI"]
    assert any(
        row["source_id"] == "ECG_Emergency_Decision_Making/V1/8"
        and row["sentence"] == '"exact sentence about anterior STEMI"'
        for row in rows
    )
    assert "exact sentence about anterior STEMI" in pack["case_file"]
    assert "ECG_Emergency_Decision_Making/V1/8" in pack["case_file"]
    assert any(
        item["scheme"] == "source" and item["id"] == "ECG_Emergency_Decision_Making/V1/8"
        for item in pack["allowed_links"]
    )
    assert any(
        item["scheme"] == "quote" and item["id"] == "ECG_Emergency_Decision_Making/V1/8"
        for item in pack["allowed_links"]
    )


def test_source_conflict_resolved_never_reaches_the_pack():
    kept = "kept cutoff sentence for the node"
    rejected = "rejected cutoff sentence for the node"
    reason = "sources disagree on the cutoff token"
    conflict_only = "conflict-only phrase that must stay out of the pack"

    def span(text: str, section: str) -> dict:
        return {
            "text": text,
            "source_id": "Synthetic",
            "source_version": "V1",
            "section_id": section,
            "section": "Synthetic",
            "start": 0,
            "end": len(text),
            "span_kind": "verbatim",
        }

    history = {
        "entries": [
            {
                "type": "source_conflict_resolved",
                "node": "STEMI",
                "reason": reason,
                "quotes": [span(kept, "Synthetic/V1/1"), span(rejected, "Synthetic/V1/2")],
                "outcome": {"kind": "one_kept", "quote_index": 0},
                "operations": ["op-reject"],
            }
        ],
        "events": [
            {
                "event_id": "op-reject",
                "node": "STEMI",
                "quotes": [span(rejected, "Synthetic/V1/2")],
            },
            {
                "event_id": "op-keep",
                "node": "STEMI",
                "quotes": [span(kept, "Synthetic/V1/1")],
            },
            {
                "type": "source_conflict_resolved",
                "layer": "entry",
                "node": "STEMI",
                "reason": reason,
                "quotes": [span(conflict_only, "Synthetic/V1/3")],
            },
        ],
    }
    pack = build_case_pack(
        _stemi_graph(),
        visualization=[_ste_rule()],
        beats=_beats(9),
        node_history=history,
    )
    blob = json.dumps(pack)
    assert "source_conflict_resolved" not in blob
    assert rejected not in blob
    assert reason not in blob
    assert conflict_only not in blob
    assert kept in pack["case_file"]


def test_families_group_stemi_and_leave_lbbb_other():
    graph = nx.DiGraph()
    graph.add_node("STEMI", type="Diagnosis")
    graph.add_node("anterior_stemi", type="Diagnosis")
    graph.add_node("lbbb", type="Diagnosis")
    graph.add_node("stemi_rule", type="Rule")
    graph.add_node("ST_deviation_J_point_lead_V3", type="ECG")
    graph.add_edge("ST_deviation_J_point_lead_V3", "stemi_rule", relationship="triggers")
    graph.add_edge("stemi_rule", "STEMI", relationship="results_in")
    graph.add_edge("stemi_rule", "anterior_stemi", relationship="results_in")
    visualization = [
        {
            **_ste_rule(),
            "resulting_diagnoses": ["STEMI", "anterior_stemi"],
        }
    ]
    pack = build_case_pack(
        graph,
        visualization=visualization,
        beats=_beats(9),
        window_start_s=0.0,
        window_end_s=10.0,
    )
    family_ids = [set(family["diagnoses"]) for family in pack["families"]]
    assert any({"STEMI", "anterior_stemi"} <= group for group in family_ids)
    assert all("lbbb" not in group for group in family_ids)
    text = pack["case_file"]
    assert "STEMI" in text
    assert "anterior_stemi" in text
    family_pos = text.find("# Family:")
    other_pos = text.find("# Other diagnoses")
    assert family_pos != -1
    assert other_pos != -1
    family_block = text[family_pos:other_pos]
    other_block = text[other_pos:]
    assert "STEMI" in family_block
    assert "anterior_stemi" in family_block
    assert "lbbb" in other_block
    assert "lbbb" not in family_block


def test_build_reasoning_context_pack_contract_unchanged():
    graph = _rca_graph()
    pack = build_reasoning_context_pack(
        graph,
        candidate_diagnoses=["RCA_occlusion"],
        fired_rules=["RCA_rule"],
        true_symptoms=["STE_III_gt_II"],
        patient_context="age: 60",
    )
    assert pack["candidate_diagnoses"] == ["RCA_occlusion"]
    assert pack["patient_context"] == "age: 60"
    assert any(item["id"] == "anatomy" for item in pack["qualifiers"])
    assert "anatomy" in pack["qualifier_graph"]
    assert "curly braces" in pack["citation_rule"]
    case = build_case_pack(
        graph,
        visualization=[
            {
                "rule_name": "RCA_rule",
                "satisfied": True,
                "resulting_diagnoses": ["RCA_occlusion"],
                "value": [True],
                "beat_ids": [0],
                "triggered_symptoms": [
                    {"node_name": "STE_III_gt_II", "value": [True], "beat_ids": [0], "components": []}
                ],
            }
        ],
        beats=_beats(1),
        labels={"patient_values": {"age": 60}, "subject": {"age": 991}},
    )
    assert any(item["id"] == "anatomy" for item in case["qualifiers"])
    assert "anatomy" in case["qualifier_graph"]
    assert "curly braces" in case["citation_rule"]


def test_review_notes_are_included_in_the_case_file():
    graph = nx.DiGraph()
    note = "ST in this corpus is millimetres at the J point. " * 40
    graph.graph["review_notes"] = note
    text = render_case_file(
        graph,
        signal_id="rec",
        window=[],
        start_s=None,
        end_s=None,
        patient={},
        documents=[],
        diagnoses=[],
        families=[],
        other_ids=[],
        excerpts={},
    )
    assert "# Literature notes" in text
    assert note.strip() in text
    graph.graph["review_notes"] = "   "
    empty = render_case_file(
        graph,
        signal_id="rec",
        window=[],
        start_s=None,
        end_s=None,
        patient={},
        documents=[],
        diagnoses=[],
        families=[],
        other_ids=[],
        excerpts={},
    )
    assert "# Literature notes" not in empty
