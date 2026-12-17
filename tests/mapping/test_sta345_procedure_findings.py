"""STA-345: procedure-conditioned findings stay unknown unless documents state them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx

from app.evaluation_agents import default_version
from app.patient_assignment import PATIENT_VALUES_VERSION, leaf_patient_nodes
from kb.procedure_findings import DEPENDS_ON_PROCEDURE_ATTR, annotate_procedure_dependence
from mapping.cache import MappingExtractionCache
from mapping.merge import STATUS_CLEAR, STATUS_NO_VALUE, merge_worker_results
from mapping.pipeline import run_mapping
from mapping.types import DocumentResult, STATUS_READ
from mapping.worker import render_node_list
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call

# Recorded Run 2 quotes for patient E (no completed procedure this admission).
QUOTE_TROPONIN_BEFORE = "12:50 (on arrival in the cath lab, before the procedure): 131 ng/L"
QUOTE_TROPONIN_RISE = (
    "The troponin is rising, not stable or falling: a rise of 73 ng/L "
    "(about 126%, well above 20%) between the two samples."
)
QUOTE_SUSPECTED = "Suspected stent thrombosis."
QUOTE_STEMI = "Anterior STEMI."
QUOTE_ACUTE_MI = "This is an acute myocardial infarction after a prior myocardial infarction"
QUOTE_TYPE1 = (
    "in a man with a recent stent in Spain, five days after he stopped ticagrelor. "
    "Suspected stent thrombosis."
)
QUOTE_CHEST = "Chest pain since 08:30."
QUOTE_ANGIO = "Angiography documented stent thrombosis in the LAD scaffold."

SUBJECT_KEYS = (
    "type4b_stent_thrombosis_evidence",
    "type_1_mi_atherothrombotic_evidence",
    "ischaemic_mechanism_for_myocardial_injury",
    "procedural_troponin_above_url",
    "procedural_troponin_rise_gt_20_percent",
)

PATIENT_E_TEXT = "\n".join(
    [
        QUOTE_CHEST,
        QUOTE_TROPONIN_BEFORE,
        QUOTE_TROPONIN_RISE,
        QUOTE_STEMI,
        QUOTE_ACUTE_MI,
        QUOTE_TYPE1,
        QUOTE_SUSPECTED,
    ]
)


def _patient_node(
    node_name: str,
    subject_key: str,
    label: str,
    description: str,
) -> dict[str, Any]:
    return {
        "node_name": node_name,
        "label": label,
        "datatype": "bool",
        "subject_key": subject_key,
        "description": description,
        "unit": "",
    }


def _leaf_nodes() -> list[dict[str, Any]]:
    return [
        _patient_node(
            "procedural_troponin_above_url",
            "procedural_troponin_above_url",
            "Post-Procedure Troponin Above URL",
            "Post-procedure cardiac troponin exceeds its assay-specific 99th-percentile URL.",
        ),
        _patient_node(
            "procedural_troponin_rise_gt_20_percent",
            "procedural_troponin_rise_gt_20_percent",
            "Post-Procedure Troponin Rise Greater Than 20 Percent",
            "Post-procedure cTn rises by more than 20% from an elevated baseline that is stable or falling.",
        ),
        _patient_node(
            "type4b_stent_thrombosis_evidence",
            "type4b_stent_thrombosis_evidence",
            "Stent or Scaffold Thrombosis Evidence",
            "Angiographic or autopsy documentation of stent/scaffold thrombosis.",
        ),
        _patient_node(
            "type_1_mi_causal_evidence",
            "type_1_mi_atherothrombotic_evidence",
            "Type 1 MI Atherothrombotic Evidence",
            "Clinical evidence that an acute MI is due to atherothrombotic coronary disease, usually plaque rupture or erosion.",
        ),
        _patient_node(
            "ischaemic_mechanism_for_myocardial_injury",
            "ischaemic_mechanism_for_myocardial_injury",
            "Ischaemic Mechanism for Myocardial Injury",
            "Myocardial injury is attributed to an ischaemic mechanism rather than a non-ischaemic cause.",
        ),
        _patient_node(
            "chest_pain",
            "chest_pain",
            "Chest Pain",
            "Whether acute chest pain is present.",
        ),
    ]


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
    for rule in ("rule_proc", "rule_4b", "rule_minoca", "rule_type_1", "rule_pain"):
        graph.add_node(rule, type="Rule")
    for node in _leaf_nodes():
        graph.add_node(
            node["node_name"],
            type="Patient",
            Name=node["label"],
            datatype="bool",
            subject_key=node["subject_key"],
            description=node["description"],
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


def _annotated_nodes() -> list[dict[str, Any]]:
    return annotate_procedure_dependence(_leaf_nodes(), _procedure_graph())


def _doc() -> dict[str, Any]:
    return {"name": "clerking", "link": "clerking", "text": PATIENT_E_TEXT}


def _span(quote: str) -> dict[str, Any]:
    start = PATIENT_E_TEXT.index(quote)
    return {"doc_id": "clerking", "start": start, "end": start + len(quote)}


def _candidate(subject_key: str, node_name: str, quotes: list[str], value: Any = True) -> dict[str, Any]:
    spans = [_span(quote) for quote in quotes]
    return {
        "subject_key": subject_key,
        "node_name": node_name,
        "label": node_name,
        "value": value,
        "polarity": "asserted",
        "quotes": quotes,
        "spans": spans,
    }


def _result(candidates: list[dict[str, Any]]) -> DocumentResult:
    document = _doc()
    return DocumentResult(
        document_id="clerking",
        document_name="clerking",
        status=STATUS_READ,
        candidates=candidates,
    )


def _run2_over_asserts() -> list[dict[str, Any]]:
    return [
        _candidate("procedural_troponin_above_url", "procedural_troponin_above_url", [QUOTE_TROPONIN_BEFORE]),
        _candidate(
            "procedural_troponin_rise_gt_20_percent",
            "procedural_troponin_rise_gt_20_percent",
            [QUOTE_TROPONIN_RISE],
        ),
        _candidate("type4b_stent_thrombosis_evidence", "type4b_stent_thrombosis_evidence", [QUOTE_SUSPECTED]),
        _candidate("type_1_mi_atherothrombotic_evidence", "type_1_mi_causal_evidence", [QUOTE_TYPE1]),
        _candidate(
            "ischaemic_mechanism_for_myocardial_injury",
            "ischaemic_mechanism_for_myocardial_injury",
            [QUOTE_STEMI, QUOTE_SUSPECTED, QUOTE_ACUTE_MI],
        ),
        _candidate("chest_pain", "chest_pain", [QUOTE_CHEST]),
    ]


def test_graph_metadata_marks_the_five_patient_e_keys_and_not_chest_pain() -> None:
    by_key = {row["subject_key"]: row for row in _annotated_nodes()}
    for key in SUBJECT_KEYS:
        assert by_key[key][DEPENDS_ON_PROCEDURE_ATTR] is True
    assert DEPENDS_ON_PROCEDURE_ATTR not in by_key["chest_pain"]


def test_run2_over_asserts_stay_unknown_at_merge() -> None:
    merged = merge_worker_results(
        [_result(_run2_over_asserts())],
        _leaf_nodes(),
        documents=[_doc()],
        graph=_procedure_graph(),
    )
    by_key = {row["subject_key"]: row for row in merged.assignments}
    for key in SUBJECT_KEYS:
        assert by_key[key]["value"] is None, key
        assert by_key[key]["status"] == STATUS_NO_VALUE, key
    assert by_key["chest_pain"]["value"] is True
    assert by_key["chest_pain"]["status"] == STATUS_CLEAR


def test_stated_angiographic_documentation_stays_true() -> None:
    text = f"{PATIENT_E_TEXT}\n{QUOTE_ANGIO}"
    document = {"name": "clerking", "link": "clerking", "text": text}
    start = text.index(QUOTE_ANGIO)
    candidate = {
        "subject_key": "type4b_stent_thrombosis_evidence",
        "node_name": "type4b_stent_thrombosis_evidence",
        "label": "Stent or Scaffold Thrombosis Evidence",
        "value": True,
        "polarity": "asserted",
        "quotes": [QUOTE_ANGIO],
        "spans": [{"doc_id": "clerking", "start": start, "end": start + len(QUOTE_ANGIO)}],
    }
    merged = merge_worker_results(
        [
            DocumentResult(
                document_id="clerking",
                document_name="clerking",
                status=STATUS_READ,
                candidates=[candidate],
            )
        ],
        _leaf_nodes(),
        documents=[document],
        graph=_procedure_graph(),
    )
    row = next(
        item
        for item in merged.assignments
        if item["subject_key"] == "type4b_stent_thrombosis_evidence"
    )
    assert row["status"] == STATUS_CLEAR
    assert row["value"] is True


def test_fake_worker_over_assert_on_patient_e_stays_unknown(tmp_path: Path) -> None:
    document = _doc()
    nodes = _leaf_nodes()
    submissions = [
        ("procedural_troponin_above_url", True, [QUOTE_TROPONIN_BEFORE]),
        ("procedural_troponin_rise_gt_20_percent", True, [QUOTE_TROPONIN_RISE]),
        ("type4b_stent_thrombosis_evidence", True, [QUOTE_SUSPECTED]),
        ("type_1_mi_causal_evidence", True, [QUOTE_TYPE1]),
        ("ischaemic_mechanism_for_myocardial_injury", True, [QUOTE_STEMI, QUOTE_SUSPECTED, QUOTE_ACUTE_MI]),
        ("chest_pain", True, [QUOTE_CHEST]),
    ]
    responses: list[Any] = [
        ai_tool_call("read_document", {"doc": "clerking", "page": 1}, call_id="read-1"),
    ]
    for index, (node, value, quotes) in enumerate(submissions, start=1):
        responses.append(
            ai_tool_call(
                "submit_value",
                {"node": node, "value": value, "polarity": "asserted", "quotes": quotes},
                call_id=f"sub-{index}",
            )
        )
    responses.append(ai_stop("done"))
    model = ScriptedChatModel(responses=responses)

    merged = run_mapping(
        [document],
        nodes,
        llm_factory=lambda _doc: model,
        page_chars=4000,
        model="scripted",
        patient_id="Demo_patient_E",
        cache=MappingExtractionCache(tmp_path / "extract"),
        run_root=tmp_path / "runs",
        lead_runner=None,
        graph=_procedure_graph(),
    )
    by_key = {row["subject_key"]: row for row in merged.assignments}
    for key in SUBJECT_KEYS:
        assert by_key[key]["value"] is None, key
        # The gate stores a rejection, not a candidate row, so the assignment
        # has no status. no_value is only for rows that were actually submitted.
        assert "status" not in by_key[key], key
        backstops = [
            note
            for note in merged.notes
            if note.get("origin") == "gate_backstop" and key in (note.get("subject_keys") or [])
        ]
        assert len(backstops) == 1, key
    assert by_key["chest_pain"]["value"] is True
    assert merged.conflicts == []


def test_node_list_shows_description_and_procedure_conditioned_mark() -> None:
    text = render_node_list(_annotated_nodes())
    assert "procedure-conditioned" in text
    assert "Post-procedure cardiac troponin" in text
    assert "Whether acute chest pain is present." in text
    assert text.count("procedure-conditioned") == 5


def test_leaf_patient_nodes_omits_procedure_flag_and_uses_registry_v2(
    tmp_path: Path,
) -> None:
    path = tmp_path / "Graph.graphml"
    nx.write_graphml(_procedure_graph(), path)
    rows = leaf_patient_nodes(path)
    assert PATIENT_VALUES_VERSION == default_version("patient_values")
    assert PATIENT_VALUES_VERSION == "V3"
    assert rows
    for row in rows:
        assert "depends_on_procedure" not in row
