"""Read tools on the case store (STA-116 / R5)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import networkx as nx

from reasoning.case_builder import build_case_store, candidate_math_status
from reasoning.case_reads import attach_case_reads, is_known_ref, known_refs
from reasoning.coverage import ledger_row_summaries
from reasoning.preclose import STATUS_ABSENT, preclose_uncontested_rows
from reasoning.read_tools import (
    inspect_diagnosis,
    inspect_feature,
    inspect_rule,
    make_read_tools,
    make_read_tools_from_case,
    missing_info,
    read_document,
    read_patient,
)
from reasoning.refs import is_well_formed_ref, parse_ref
from reasoning.report_render import _candidate_math_status
from reasoning.run_state import CASE_STORE, ReasoningRunState, discard_reasoning_run_state
from tests.reasoning.legacy_inspect_diagnosis import (
    count_inspect_sizes,
    legacy_inspect_diagnosis,
)


def _beats(n: int, *, fs: int = 500) -> list[dict]:
    return [
        {"ordinal": i, "r_peak_sample": 100 * (i + 1), "time_s": (i + 1) * 0.2}
        for i in range(n)
    ]


def _ecg_rule(
    rule_name: str,
    diagnosis: str,
    *,
    feature: str,
    formula: str = "",
    satisfied: bool = False,
    values: list[float] | None = None,
    flags: list[bool] | None = None,
    n: int = 3,
) -> dict:
    values = values if values is not None else [float(100 + i) for i in range(n)]
    flags = flags if flags is not None else [False] * n
    rule = {
        "rule_name": rule_name,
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
    if formula:
        rule["formula"] = formula
    return rule


def _graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Right_Bundle_Branch_Block", type="Diagnosis", Name="Right bundle branch block")
    graph.add_node("Long_QT", type="Diagnosis", Name="Long QT")
    graph.add_node("qrs_duration_lead_V1", type="ECG", unit="ms")
    graph.add_node("qrs_duration_lead_V2", type="ECG", unit="ms")
    graph.add_node("qt_interval_lead_V2", type="ECG", unit="ms")
    graph.add_node("Wide_QRS_Rule", type="Rule", formula="qrs_duration >= 120")
    graph.add_node("long_qt_rule", type="Rule", formula="qt_interval >= 480")
    graph.add_node("age", type="Patient")
    graph.add_node("sex", type="Patient")
    graph.add_node(
        "rbbb_caveat",
        type="Qualifier",
        description="Right precordial QRS delay.",
        activation="always",
        sources=["Guide/V1/3"],
        quote={
            "text": "QRS is wide in V1.",
            "source_id": "Guide",
            "source_version": "V1",
            "section_id": "Guide/V1/3",
            "section": "QRS morphology",
            "start": 0,
            "end": 18,
            "span_kind": "verbatim",
        },
    )
    graph.add_edge("qrs_duration_lead_V1", "Wide_QRS_Rule", relationship="triggers")
    graph.add_edge("qrs_duration_lead_V2", "Wide_QRS_Rule", relationship="triggers")
    graph.add_edge("Wide_QRS_Rule", "Right_Bundle_Branch_Block", relationship="results_in")
    graph.add_edge("qt_interval_lead_V2", "long_qt_rule", relationship="triggers")
    graph.add_edge("age", "long_qt_rule", relationship="triggers")
    graph.add_edge("long_qt_rule", "Long_QT", relationship="results_in")
    graph.add_edge("rbbb_caveat", "Right_Bundle_Branch_Block", relationship="qualifies")
    graph.add_node(
        "rbbb_paced",
        type="Qualifier",
        description="Paced rhythm can mimic RBBB.",
        activation="triggered",
        text="Paced rhythm can mimic RBBB.",
    )
    graph.add_edge("sex", "rbbb_paced", relationship="triggers")
    graph.add_edge("rbbb_paced", "Right_Bundle_Branch_Block", relationship="qualifies")
    graph.add_node(
        "lqt_note",
        type="Qualifier",
        description="QT correction depends on sex.",
        activation="always",
        text="QT correction depends on sex.",
    )
    graph.add_edge("lqt_note", "Long_QT", relationship="qualifies")
    graph.add_node(
        "lqt_age",
        type="Qualifier",
        description="Age adjusts the QT cutoff.",
        activation="triggered",
        text="Age adjusts the QT cutoff.",
    )
    graph.add_edge("age", "lqt_age", relationship="triggers")
    graph.add_edge("lqt_age", "Long_QT", relationship="qualifies")
    return graph


def _visualization(*, n: int = 3) -> list[dict]:
    return [
        _ecg_rule(
            "Wide_QRS_Rule",
            "Right_Bundle_Branch_Block",
            feature="qrs_duration_lead_V1",
            formula="qrs_duration >= 120",
            satisfied=True,
            values=[140.0, 142.0, 138.0][:n],
            flags=[True] * n,
            n=n,
        ),
        _ecg_rule(
            "long_qt_rule",
            "Long_QT",
            feature="qt_interval_lead_V2",
            formula="qt_interval >= 480",
            satisfied=False,
            values=[400.0, 410.0, 390.0][:n],
            flags=[False] * n,
            n=n,
        ),
    ]


def _history() -> dict:
    return {
        "events": [
            {
                "node": "Right_Bundle_Branch_Block",
                "quotes": [
                    {
                        "text": "QRS is wide in V1.",
                        "source_id": "Guide",
                        "source_version": "V1",
                        "section_id": "Guide/V1/3",
                        "section": "QRS morphology",
                        "start": 0,
                        "end": 18,
                        "span_kind": "verbatim",
                    }
                ],
            }
        ]
    }


def _documents() -> list[dict]:
    return [
        {
            "name": "referral_note",
            "link": "referral_note.txt",
            "text": "Check QT interval.",
        }
    ]


def _labels() -> dict:
    return {"patient_values": {"age": 72}}


def _case(*, n: int = 3, slots: list[dict] | None = None, beats=None) -> dict:
    graph = _graph()
    visualization = _visualization(n=n)
    if beats is None:
        beats = _beats(n)
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=beats,
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
        signal_id="uploaded:demo/rbbb",
    )
    extra_v1 = dict(visualization[0])
    extra_v1["triggered_symptoms"] = [
        {
            "node_name": "qrs_duration_lead_V2",
            "value": [136.0, 137.0, 135.0][:n],
            "beat_ids": list(range(n)),
            "components": [],
        },
        *extra_v1["triggered_symptoms"],
    ]
    visualization_with_v2 = [extra_v1, visualization[1]]
    return attach_case_reads(
        case,
        graph,
        visualization=visualization_with_v2,
        beats=beats,
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
        slots=slots,
    )


def _loads(result: str) -> dict:
    assert not str(result).startswith("Error:"), result
    payload = json.loads(result)
    assert isinstance(payload, dict)
    return payload


INSPECT_DIAGNOSIS_BEFORE_CHARS = 1094  # was 1107 while the whole missing list rode on every row (item 7)
_RAW_FLOAT = re.compile(r"\d+\.\d{8,}")


def _recording_bundle(*, satisfied: bool = True, n: int = 3):
    graph = nx.DiGraph()
    graph.add_node(
        "acute_myocardial_infarction",
        type="Diagnosis",
        Name="Acute myocardial infarction",
    )
    graph.add_node("troponin", type="Patient", description="High-sensitivity troponin I")
    graph.add_node("ami_troponin_rule", type="Rule", formula="troponin > 0.04")
    graph.add_edge("troponin", "ami_troponin_rule", relationship="triggers")
    graph.add_edge("ami_troponin_rule", "acute_myocardial_infarction", relationship="results_in")
    visualization = [
        {
            "rule_name": "ami_troponin_rule",
            "satisfied": satisfied,
            "resulting_diagnoses": ["acute_myocardial_infarction"],
            "value": True if satisfied else False,
            "beat_ids": [],
            "formula": "troponin > 0.04",
            "triggered_symptoms": [
                {
                    "node_name": "troponin",
                    "value": 1.2 if satisfied else 0.01,
                    "beat_ids": [],
                    "components": [],
                }
            ],
        }
    ]
    beats = _beats(n)
    labels = {"patient_values": {"troponin": 1.2 if satisfied else 0.01}}
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=beats,
        labels=labels,
    )
    attached = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=beats,
        labels=labels,
    )
    return graph, visualization, labels, beats, attached


def _recording_case(*, satisfied: bool = True, n: int = 3) -> dict:
    _graph, _visualization, _labels, _beats, case = _recording_bundle(satisfied=satisfied, n=n)
    return case


def test_inspect_diagnosis_covers_several_diagnoses():
    case = _case()
    payload = _loads(
        inspect_diagnosis(case, ["Right_Bundle_Branch_Block", "Long_QT"])
    )
    assert len(payload["diagnoses"]) == 2
    rbbb = payload["diagnoses"][0]
    long_qt = payload["diagnoses"][1]
    for dropped in (
        "id",
        "label",
        "link",
        "quotes",
        "chain",
        "active_ordinals",
        "inactive_ordinals",
        "analysable_beats",
        "evaluable_ordinals",
        "preclose_reason",
    ):
        assert dropped not in rbbb
        assert dropped not in long_qt
    assert rbbb["math_status"] == "present"
    assert rbbb["scope"] == "active beats 0-2 (3/3 analysable)"
    rule_refs = [row["ref"] for row in rbbb["rules"]]
    assert rule_refs == ["rule:Wide_QRS_Rule@all"]
    assert rbbb["rules"][0]["scope"] == "beat"
    assert rbbb["rules"][0]["status"] == "fired"
    assert rbbb["rules"][0]["output_runs"].startswith("beats ")
    assert "formula" not in rbbb["rules"][0]
    assert "satisfied" not in rbbb["rules"][0]
    assert "evaluable_ordinals" not in rbbb["rules"][0]
    assert "qualifiers_met" not in rbbb
    assert "qualifiers_inactive" not in rbbb
    assert [item["id"] for item in rbbb["qualifiers"]] == ["rbbb_caveat"]
    assert rbbb["qualifiers"][0]["text"] == "Right precordial QRS delay."
    assert "active" not in rbbb["qualifiers"][0]
    assert rbbb["qualifiers"][0]["targets"] == ["Right_Bundle_Branch_Block"]
    assert rbbb["qualifiers"][0]["condition"]["type"] == "text"
    assert "quotes" not in rbbb["qualifiers"][0]
    assert "summary" not in rbbb["qualifiers"][0]
    assert "lqt_note" not in json.dumps(rbbb)
    assert "lqt_age" not in json.dumps(rbbb)
    assert [item["id"] for item in long_qt["qualifiers"]] == ["lqt_age", "lqt_note"]
    assert long_qt["qualifiers"][0]["text"] == "Age adjusts the QT cutoff."
    assert long_qt["qualifiers"][1]["text"] == "QT correction depends on sex."
    assert "rbbb_caveat" not in json.dumps(long_qt)
    assert "rbbb_paced" not in json.dumps(long_qt)
    # item 7: a diagnosis lists only the missing fields of its own tree. Long_QT's tree
    # holds age, which is present, so the unrelated "sex" gap is not attached to it.
    assert "missing_patient" not in long_qt
    assert "patient:sex" not in json.dumps(payload)


def test_missing_info_ids_are_accepted_as_refs():
    from tests.reasoning.test_case_builder import pending_ami_case

    graph, visualization, case = pending_ami_case()
    case = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels={"patient_values": {}},
    )
    payload = _loads(missing_info(case, "acute_myocardial_infarction"))
    assert payload["diagnosis"] == "acute_myocardial_infarction"
    assert payload["diagnosis_link"] == "[[acute_myocardial_infarction]]"
    assert payload["sets"]
    refs = [field["ref"] for item in payload["sets"] for field in item["fields"]]
    assert refs
    for ref in refs:
        assert is_well_formed_ref(ref)
        parsed = parse_ref(ref)
        assert parsed is not None
        assert parsed.scheme == "patient"
        assert "troponin" in parsed.id
        assert is_known_ref(case, ref)
        assert ref in known_refs(case)


def test_bad_input_returns_error_shape_and_never_raises():
    case = _case()
    samples = [
        inspect_diagnosis(case, ["NoSuchDx"]),
        inspect_diagnosis(case, None),
        inspect_diagnosis(case, 12),
        inspect_rule(case, "missing_rule"),
        inspect_rule(case, ""),
        inspect_feature(case, "qrs_widht"),
        inspect_feature(case, "qrs_duration", range="nope"),
        inspect_feature(case, "qrs_duration", leads=["ZZ"]),
        read_patient(case, ["nope"]),
        read_document(case, "missing_doc"),
        missing_info(case, "NoSuchDx"),
        missing_info(case, ""),
    ]
    for result in samples:
        assert isinstance(result, str)
        assert result.startswith("Error:")
        assert "Allowed:" in result
        assert result.endswith(".")


def test_inspect_rule_returns_formula_and_runs():
    case = _case()
    payload = _loads(inspect_rule(case, "Wide_QRS_Rule", beats="all"))
    assert payload["ref"] == "rule:Wide_QRS_Rule@all"
    assert payload["formula"] == "qrs_duration >= 120"
    assert payload["output_runs"] == "beats 0-2 true"
    assert "beats" not in payload
    assert "quotes" not in payload
    assert "value_quote" not in payload
    by_feature = {item["feature"]: item for item in payload["beat_inputs"]}
    v1 = by_feature["qrs_duration_lead_V1"]
    assert v1["unit"] == "ms"
    assert v1["min"] == "138"
    assert v1["median"] == "140"
    assert v1["max"] == "142"
    assert v1["n"] == 3
    assert v1["threshold"] == ">= 120 ms"
    assert "18" in v1["margin"]
    ranged = _loads(inspect_rule(case, "rule:Wide_QRS_Rule@all", beats="0-1"))
    assert ranged["ref"] == "rule:Wide_QRS_Rule@0-1"
    assert ranged["output_runs"] == "beats 0-1 true"
    table = _loads(inspect_rule(case, "Wide_QRS_Rule", beats="all", detail="beats"))
    assert table["beats"][0]["inputs"]["qrs_duration_lead_V1"] == "140"


def test_inspect_feature_summary_and_cross_slot_trend():
    slot_a = {
        "slot_index": 0,
        "visualization": [
            _ecg_rule(
                "Wide_QRS_Rule",
                "Right_Bundle_Branch_Block",
                feature="qrs_duration_lead_V1",
                values=[140.0, 142.0, 138.0],
                flags=[True, True, True],
            )
        ],
    }
    slot_b = {
        "slot_index": 1,
        "visualization": [
            _ecg_rule(
                "Wide_QRS_Rule",
                "Right_Bundle_Branch_Block",
                feature="qrs_duration_lead_V1",
                values=[150.0, 152.0, 148.0],
                flags=[True, True, True],
            )
        ],
    }
    case = _case(slots=[slot_a, slot_b])
    payload = _loads(
        inspect_feature(case, "qrs_duration", range="0-2", leads=["V1", "V2"])
    )
    assert payload["ref"] == "feature:qrs_duration@0-2:V1,V2"
    leads = {item["lead"]: item for item in payload["leads"]}
    assert leads["V1"]["n"] == 3
    assert leads["V1"]["min"] == 138.0
    assert leads["V1"]["ref"] == "feature:qrs_duration@0-2:V1"
    assert leads["V2"]["ref"] == "feature:qrs_duration@0-2:V2"
    assert "trend" in leads["V1"]
    assert [row["slot_index"] for row in leads["V1"]["trend"]] == [0, 1]
    assert leads["V1"]["trend"][1]["mean"] == 150.0


def test_read_patient_and_document():
    case = _case()
    patient = _loads(read_patient(case, ["age", "sex"]))
    by_id = {row["id"]: row for row in patient["fields"]}
    assert by_id["age"]["ref"] == "patient:age"
    assert by_id["age"]["value"] == 72
    assert by_id["sex"]["ref"] == "patient:sex"
    assert by_id["sex"]["present"] is False
    empty = _loads(read_patient(case, []))
    assert any(row["ref"] == "patient:age" for row in empty["available"])
    assert any(row["ref"] == "patient:sex" for row in empty["missing"])
    doc = _loads(read_document(case, "referral_note"))
    assert doc["ref"] == "doc:referral_note"
    assert doc["text"] == "Check QT interval."


def test_langchain_tools_read_reasoning_run_state(tmp_path: Path):
    case = _case()
    run = tmp_path / "graph" / "offline" / "ds" / "rec"
    state = ReasoningRunState.load(run)
    try:
        with state.write("case") as tx:
            tx.replace(CASE_STORE, case)
        tools = {item.name: item for item in make_read_tools(state)}
        assert set(tools) == {
            "inspect_diagnosis",
            "inspect_diagnosis_detail",
            "inspect_rule",
            "inspect_feature",
            "read_patient",
            "read_document",
            "missing_info",
        }
        batched = _loads(
            tools["inspect_diagnosis"].invoke(
                {"diagnoses": ["Right_Bundle_Branch_Block", "Long_QT"]}
            )
        )
        assert len(batched["diagnoses"]) == 2
        missing = _loads(tools["missing_info"].invoke({"diagnosis": "Long_QT"}))
        for item in missing["sets"]:
            for field in item["fields"]:
                assert is_known_ref(case, field["ref"])
        bad = tools["inspect_rule"].invoke({"rule": "nope"})
        assert bad.startswith("Error: rule:")
        assert "Allowed:" in bad
        for tool in tools.values():
            assert "Example:" in (tool.description or "")
    finally:
        discard_reasoning_run_state(run)


def test_docstrings_name_the_product_and_carry_an_example():
    case = _case()
    tools = {item.name: item for item in make_read_tools_from_case(case)}
    products = {
        "inspect_diagnosis": "everything that decides",
        "inspect_rule": "Formula",
        "inspect_feature": "Summary per lead",
        "read_patient": "patient fields",
        "read_document": "patient-context document",
        "missing_info": "missing patient values",
    }
    for name, snippet in products.items():
        description = tools[name].description or ""
        assert snippet.lower() in description.lower()
        assert "Example:" in description
    inspect_dx = tools["inspect_diagnosis"].description or ""
    assert 'detail="rules"' in inspect_dx
    assert "applying qualifier" in inspect_dx
    assert "targets" in inspect_dx
    inspect_rule_desc = tools["inspect_rule"].description or ""
    assert 'detail="beats"' in inspect_rule_desc


def test_zero_beat_window_inspect_diagnosis_does_not_raise():
    graph = _graph()
    visualization = _visualization()
    case = build_case_store(graph, visualization=visualization, beats=[])
    case = attach_case_reads(graph=graph, case=case, visualization=visualization, beats=[])
    payload = _loads(inspect_diagnosis(case, ["Long_QT", "Right_Bundle_Branch_Block"]))
    assert len(payload["diagnoses"]) == 2
    for row in payload["diagnoses"]:
        assert "math_status" in row
        assert "scope" in row
        assert "id" not in row
        assert "link" not in row


def test_inspect_diagnosis_default_is_leaner_than_before():
    case = _case()
    text = inspect_diagnosis(case, ["Right_Bundle_Branch_Block"])
    payload = _loads(text)
    row = payload["diagnoses"][0]
    assert "quotes" not in row
    assert "value_quote" not in row
    assert "none stored" not in text
    assert "chain" not in row
    assert "id" not in row
    assert row["qualifiers"][0]["text"] == "Right precordial QRS delay."
    assert "quotes" not in row["qualifiers"][0]
    assert _RAW_FLOAT.search(text) is None
    old = legacy_inspect_diagnosis(case, ["Right_Bundle_Branch_Block"])
    assert len(old) == INSPECT_DIAGNOSIS_BEFORE_CHARS
    assert len(text) < len(old)
    assert len(text) < 0.75 * INSPECT_DIAGNOSIS_BEFORE_CHARS


def test_inspect_diagnosis_detail_returns_full_text():
    case = _case()
    payload = _loads(
        inspect_diagnosis(case, ["Right_Bundle_Branch_Block"], detail="full")
    )
    row = payload["diagnoses"][0]
    assert row["rules"][0]["formula"] == "qrs_duration >= 120"
    assert row["qualifiers"][0]["text"] == "Right precordial QRS delay."
    named = _loads(
        inspect_diagnosis(case, ["Right_Bundle_Branch_Block"], detail=["rbbb_caveat"])
    )
    assert named["diagnoses"][0]["qualifiers"][0]["text"] == "Right precordial QRS delay."
    assert "formula" not in named["diagnoses"][0]["rules"][0]
    rules = _loads(
        inspect_diagnosis(case, ["Right_Bundle_Branch_Block"], detail="rules")
    )
    assert rules["diagnoses"][0]["rules"][0]["formula"] == "qrs_duration >= 120"
    assert rules["diagnoses"][0]["qualifiers"][0]["text"] == "Right precordial QRS delay."
    quals = _loads(
        inspect_diagnosis(case, ["Right_Bundle_Branch_Block"], detail="qualifiers")
    )
    assert quals["diagnoses"][0]["qualifiers"][0]["text"] == "Right precordial QRS delay."
    assert "formula" not in quals["diagnoses"][0]["rules"][0]


def test_unactivated_qualifier_is_omitted_even_when_listed():
    case = _case()
    dx = case["reads"]["diagnoses"]["Right_Bundle_Branch_Block"]
    dx["related_qualifiers"] = ["ghost_qualifier"]
    dx["qualifiers"] = ["ghost_qualifier"]
    payload = _loads(inspect_diagnosis(case, ["Right_Bundle_Branch_Block"]))
    assert "qualifiers" not in payload["diagnoses"][0]
    expanded = _loads(
        inspect_diagnosis(case, ["Right_Bundle_Branch_Block"], detail="qualifiers")
    )
    assert "qualifiers" not in expanded["diagnoses"][0]


def test_unrelated_qualifiers_are_dropped_from_inspect_diagnosis():
    graph = _graph()
    graph.add_node("vt_context", type="Qualifier", description="VT context.", activation="always")
    graph.add_edge("vt_context", "qrs_duration_lead_V1", relationship="qualifies")
    visualization = _visualization()
    beats = _beats(3)
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=beats,
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
    )
    case = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=beats,
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
    )
    payload = _loads(inspect_diagnosis(case, ["Right_Bundle_Branch_Block"]))
    row = payload["diagnoses"][0]
    listed = [item["id"] for item in row.get("qualifiers") or []]
    assert listed == ["rbbb_caveat"]
    assert row["qualifiers"][0]["text"] == "Right precordial QRS delay."
    assert "vt_context" not in listed
    assert "qualifiers_met" not in row


def test_recording_scoped_fired_rule_is_present_without_active_beats():
    graph, visualization, labels, beats, case = _recording_bundle(satisfied=True)
    dx = "acute_myocardial_infarction"
    cand = next(item for item in case["candidates"] if item["id"] == dx)
    assert cand["active_ordinals"] == []
    assert cand["math_status"] == "present"
    assert candidate_math_status(case, dx) == "present"
    summaries = ledger_row_summaries(case, {"rows": {dx: {"status": "open"}}})
    assert summaries[0]["math_status"] == "present"
    assert _candidate_math_status(case)[dx] == "present"
    payload = _loads(inspect_diagnosis(case, [dx]))
    row = payload["diagnoses"][0]
    assert row["math_status"] == "present"
    assert row["scope"] == "recording-level rule fired: ami_troponin_rule"
    assert row["rules"][0]["scope"] == "recording"
    assert row["rules"][0]["status"] == "fired"
    assert row["rules"][0]["output_runs"] == "recording true"
    closed = preclose_uncontested_rows(case, graph=graph, visualization=visualization)
    assert closed["rows"][dx]["status"] != STATUS_ABSENT
    absent = _recording_case(satisfied=False)
    absent_cand = next(item for item in absent["candidates"] if item["id"] == dx)
    assert absent_cand["active_ordinals"] == []
    assert absent_cand["math_status"] == "absent"


def test_inspect_diagnosis_pending_shows_missing_patient():
    from tests.reasoning.test_case_builder import pending_ami_case

    graph, visualization, case = pending_ami_case()
    case = attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=_beats(3),
        labels={"patient_values": {}},
    )
    dx = "acute_myocardial_infarction"
    payload = _loads(inspect_diagnosis(case, [dx]))
    row = payload["diagnoses"][0]
    assert row["math_status"] == "pending"
    assert any("troponin" in str(item) for item in row.get("missing_patient") or [])


def test_inspect_rule_recording_patient_input_and_skipped_beats():
    case = _recording_case(satisfied=True)
    payload = _loads(inspect_rule(case, "ami_troponin_rule"))
    assert payload["scope"] == "recording"
    assert payload["output_runs"] == "recording true"
    assert payload["patient_inputs"][0]["id"] == "troponin"
    assert payload["patient_inputs"][0]["value"] == "1.2"
    assert "troponin" in payload["patient_inputs"][0]["description"].lower()
    assert "beats" not in payload

    beat_case = _case()
    rule = beat_case["reads"]["rules"]["Wide_QRS_Rule"]
    rule["evaluable_ordinals"] = [0, 2]
    skipped = _loads(inspect_rule(beat_case, "Wide_QRS_Rule", beats="all"))
    assert "1 not evaluable" in skipped["output_runs"]


def test_inspect_outputs_have_no_quotes_or_raw_floats():
    case = _case()
    diagnosis = inspect_diagnosis(case, ["Right_Bundle_Branch_Block", "Long_QT"])
    rule = inspect_rule(case, "Wide_QRS_Rule")
    for text in (diagnosis, rule):
        assert "none stored" not in text
        assert '"quotes"' not in text
        assert "value_quote" not in text
        assert _RAW_FLOAT.search(text) is None


def test_inactive_qualifiers_are_not_passed_to_the_agent():
    case = _case()
    case["reads"]["qualifiers"]["rbbb_caveat"]["active"] = False
    payload = _loads(inspect_diagnosis(case, ["Right_Bundle_Branch_Block"]))
    row = payload["diagnoses"][0]
    assert "qualifiers" not in row
    assert "qualifiers_inactive" not in row
    expanded = _loads(
        inspect_diagnosis(case, ["Right_Bundle_Branch_Block"], detail="qualifiers")
    )
    assert "qualifiers" not in expanded["diagnoses"][0]
    named = _loads(
        inspect_diagnosis(case, ["Right_Bundle_Branch_Block"], detail=["rbbb_caveat"])
    )
    assert "qualifiers" not in named["diagnoses"][0]


def test_inspect_diagnosis_qualifier_layers_and_dedupes():
    case = _case()
    dx = case["reads"]["diagnoses"]["Right_Bundle_Branch_Block"]
    quals = case["reads"]["qualifiers"]
    quals["inactive_a"] = {"text": "  First inactive.  ", "active": False}
    quals["maybe"] = {
        "text": "Could apply in a paced rhythm.",
        "active": "unknown",
        "missing": "patient:paced",
    }
    dx["qualifiers"] = ["rbbb_caveat", "inactive_a", "maybe", "rbbb_caveat"]
    dx["related_qualifiers"] = ["rbbb_caveat", "inactive_a", "maybe", "rbbb_caveat"]
    payload = _loads(inspect_diagnosis(case, ["Right_Bundle_Branch_Block"]))
    row = payload["diagnoses"][0]
    ids = [item["id"] for item in row["qualifiers"]]
    assert ids == ["rbbb_caveat"]
    assert row["qualifiers"][0]["text"] == "Right precordial QRS delay."
    assert "active" not in row["qualifiers"][0]
    assert "quotes" not in row["qualifiers"][0]
    assert "summary" not in row["qualifiers"][0]
    assert "qualifiers_inactive" not in row
    named = _loads(
        inspect_diagnosis(case, ["Right_Bundle_Branch_Block"], detail=["inactive_a", "maybe"])
    )
    named_row = named["diagnoses"][0]
    assert [item["id"] for item in named_row["qualifiers"]] == ["rbbb_caveat"]
    assert "qualifiers_inactive" not in named_row


def test_rule_status_uses_satisfied_when_status_missing():
    case = _case()
    rule = case["reads"]["rules"]["Wide_QRS_Rule"]
    eval_row = case["evaluability"]["rules"]["Wide_QRS_Rule"]
    rule["status"] = ""
    eval_row["status"] = ""
    rule["satisfied"] = True
    eval_row["satisfied"] = True
    fired = _loads(inspect_diagnosis(case, ["Right_Bundle_Branch_Block"]))
    assert fired["diagnoses"][0]["rules"][0]["status"] == "fired"
    assert "satisfied" not in fired["diagnoses"][0]["rules"][0]
    rule["satisfied"] = False
    eval_row["satisfied"] = False
    not_fired = _loads(inspect_diagnosis(case, ["Right_Bundle_Branch_Block"]))
    assert not_fired["diagnoses"][0]["rules"][0]["status"] == "not fired"


def test_measure_inspect_size_script_on_saved_run(tmp_path: Path):
    case = _case()
    run = tmp_path / "graph" / "offline" / "ds" / "size"
    state = ReasoningRunState.load(run)
    try:
        with state.write("case") as tx:
            tx.replace(CASE_STORE, case)
        outcome = state.persist()
        assert outcome.ok
    finally:
        discard_reasoning_run_state(run)

    script = Path(__file__).resolve().parents[2] / "scripts" / "measure_inspect_size.py"
    completed = subprocess.run(
        [sys.executable, str(script), str(run), "Right_Bundle_Branch_Block", "Long_QT"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Right_Bundle_Branch_Block" in completed.stdout
    assert "TOTAL" in completed.stdout
    assert "activated" in completed.stdout
    sizes = count_inspect_sizes(case, ["Right_Bundle_Branch_Block", "Long_QT"])
    assert sizes[0][1] == INSPECT_DIAGNOSIS_BEFORE_CHARS
    assert sizes[0][2] < sizes[0][1]
    assert sizes[0][3] == 1
    assert sizes[1][3] == 2
    assert sum(item[2] for item in sizes) < sum(item[1] for item in sizes)
