"""Code pre-closes uncontested ledger rows (STA-115 / R4b)."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS
from reasoning.case_builder import build_case_store
from reasoning.preclose import (
    DECIDED_BY_CODE,
    NOTE_NOT_EVALUABLE,
    STATUS_ABSENT,
    STATUS_OPEN,
    STATUS_PRESENT,
    STATUS_UNDETERMINED,
    apply_preclose,
    preclose_uncontested_rows,
)
from reasoning.run_state import (
    CASE_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)


QRS_FEATURE = "qrs_duration_lead_V1"
QRS_CUTOFF = 120
QRS_FORMULA = f"{QRS_FEATURE} >= {QRS_CUTOFF}"


def _beats(n: int, *, fs: int = 500) -> list[dict]:
    return [
        {"ordinal": i, "r_peak_sample": 100 * (i + 1), "time_s": (i + 1) * 0.2}
        for i in range(n)
    ]


def _ecg_rule(
    rule_name: str,
    diagnosis: str,
    *,
    feature: str = QRS_FEATURE,
    satisfied: bool = False,
    values: list[float] | None = None,
    flags: list[bool] | None = None,
    formula: str | None = None,
    n: int | None = None,
) -> dict:
    if values is not None:
        count = len(values)
    elif flags is not None:
        count = len(flags)
    else:
        count = n if n is not None else 3
    values = list(values) if values is not None else [80.0] * count
    flags = list(flags) if flags is not None else [False] * count
    rule = {
        "rule_name": rule_name,
        "satisfied": satisfied,
        "resulting_diagnoses": [diagnosis],
        "value": flags,
        "beat_ids": list(range(count)),
        "formula": formula if formula is not None else f"{feature} >= {QRS_CUTOFF}",
        "triggered_symptoms": [
            {
                "node_name": feature,
                "value": values,
                "beat_ids": list(range(count)),
                "components": [],
            }
        ],
    }
    return rule


def _rbbb_graph(*, patient: str | None = None, caveat: bool = False) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("Right_Bundle_Branch_Block", type="Diagnosis")
    graph.add_node(QRS_FEATURE, type="ECG")
    graph.add_node("rbbb_rule", type="Rule", formula=QRS_FORMULA)
    graph.add_edge(QRS_FEATURE, "rbbb_rule", relationship="triggers")
    graph.add_edge("rbbb_rule", "Right_Bundle_Branch_Block", relationship="results_in")
    if patient:
        graph.add_node(patient, type="Patient")
        graph.add_edge(patient, "rbbb_rule", relationship="triggers")
    if caveat:
        graph.add_node(
            "rbbb_caveat",
            type="Qualifier",
            activation="always",
            text="rate-related aberrancy can mimic RBBB",
            description="rate-related aberrancy",
            caveat=True,
            kind="caveat",
        )
        graph.add_edge("rbbb_caveat", "Right_Bundle_Branch_Block", relationship="qualifies")
    return graph


def _three_dx_graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    for dx, rule, feature, formula in (
        ("STEMI", "stemi_rule", "ST_deviation_J_point_lead_V3", "ST_deviation_J_point_lead_V3 >= 1"),
        ("Long_QT", "long_qt_rule", "qt_interval_lead_V2", "qt_interval_lead_V2 >= 480"),
        ("Right_Bundle_Branch_Block", "rbbb_rule", QRS_FEATURE, QRS_FORMULA),
    ):
        graph.add_node(dx, type="Diagnosis")
        graph.add_node(feature, type="ECG")
        graph.add_node(rule, type="Rule", formula=formula)
        graph.add_edge(feature, rule, relationship="triggers")
        graph.add_edge(rule, dx, relationship="results_in")
    return graph


def _preclose(graph: nx.DiGraph, visualization: list[dict], *, beats: list[dict], config=None, labels=None, delineation_status=None):
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=beats,
        labels=labels,
        delineation_status=delineation_status,
    )
    return case, preclose_uncontested_rows(
        case,
        graph=graph,
        visualization=visualization,
        config=config,
    )


def test_zero_beat_window_no_row_ends_absent():
    graph = _three_dx_graph()
    visualization = [
        _ecg_rule("stemi_rule", "STEMI", feature="ST_deviation_J_point_lead_V3", formula="ST_deviation_J_point_lead_V3 >= 1"),
        _ecg_rule("long_qt_rule", "Long_QT", feature="qt_interval_lead_V2", formula="qt_interval_lead_V2 >= 480"),
        _ecg_rule("rbbb_rule", "Right_Bundle_Branch_Block"),
    ]
    _case, result = _preclose(graph, visualization, beats=[])
    rows = result["rows"]
    assert set(rows) == {"STEMI", "Long_QT", "Right_Bundle_Branch_Block"}
    assert all(row["status"] != STATUS_ABSENT for row in rows.values())
    for row in rows.values():
        assert row["status"] == STATUS_UNDETERMINED
        assert row["decided_by"] == DECIDED_BY_CODE
        assert row["note"] == NOTE_NOT_EVALUABLE
        assert row["evidence_ids"]


def test_delineation_missing_not_evaluable_claim():
    graph = _three_dx_graph()
    visualization = [
        _ecg_rule("stemi_rule", "STEMI", feature="ST_deviation_J_point_lead_V3", formula="ST_deviation_J_point_lead_V3 >= 1"),
        _ecg_rule("long_qt_rule", "Long_QT", feature="qt_interval_lead_V2", formula="qt_interval_lead_V2 >= 480"),
        _ecg_rule("rbbb_rule", "Right_Bundle_Branch_Block"),
    ]
    _case, result = _preclose(
        graph,
        visualization,
        beats=[],
        delineation_status=DELINEATION_MISSING_STATUS,
    )
    claims = [item["claim"] for item in result["items"].values()]
    assert claims
    assert all("0 analysable beats" not in claim for claim in claims)
    assert all(DELINEATION_MISSING_STATUS in claim for claim in claims)
    assert all("criterion could not be checked" in claim for claim in claims)


def test_near_threshold_value_stays_open():
    graph = _rbbb_graph()
    # |110 - 120| = 10, which is not more than 0.10 * 120 = 12.
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[110.0, 109.0, 111.0],
        flags=[False, False, False],
        satisfied=False,
    )
    _case, result = _preclose(graph, [rule], beats=_beats(3))
    row = result["rows"]["Right_Bundle_Branch_Block"]
    assert row["status"] == STATUS_OPEN
    assert row["decided_by"] is None
    assert row["evidence_ids"] == []


def test_two_beat_case_stays_open():
    graph = _rbbb_graph()
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[80.0, 81.0],
        flags=[False, False],
        satisfied=False,
        n=2,
    )
    _case, result = _preclose(graph, [rule], beats=_beats(2))
    row = result["rows"]["Right_Bundle_Branch_Block"]
    assert row["status"] == STATUS_OPEN
    assert _case["evaluability"]["rules"]["rbbb_rule"]["analysable_beats"] == 2


def test_per_feature_margin_override_changes_outcome():
    graph = _rbbb_graph()
    # |105 - 120| = 15. Default 10% of 120 is 12 → absent. Override 20% is 24 → open.
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[105.0, 104.0, 106.0],
        flags=[False, False, False],
        satisfied=False,
    )
    _case, default = _preclose(graph, [rule], beats=_beats(3))
    assert default["rows"]["Right_Bundle_Branch_Block"]["status"] == STATUS_ABSENT
    assert default["rows"]["Right_Bundle_Branch_Block"]["decided_by"] == DECIDED_BY_CODE

    _case, overridden = _preclose(
        graph,
        [rule],
        beats=_beats(3),
        config={
            "preclose": {
                "min_beats": 3,
                "margin_fraction": 0.10,
                "margin_by_feature": {QRS_FEATURE: 0.20},
            }
        },
    )
    assert overridden["rows"]["Right_Bundle_Branch_Block"]["status"] == STATUS_OPEN


def test_recording_scoped_fired_rule_is_not_preclosed_absent():
    graph = nx.DiGraph()
    graph.add_node("acute_myocardial_infarction", type="Diagnosis")
    graph.add_node("troponin", type="Patient")
    graph.add_node("ami_troponin_rule", type="Rule", formula="troponin > 0.04")
    graph.add_edge("troponin", "ami_troponin_rule", relationship="triggers")
    graph.add_edge("ami_troponin_rule", "acute_myocardial_infarction", relationship="results_in")
    visualization = [
        {
            "rule_name": "ami_troponin_rule",
            "satisfied": True,
            "resulting_diagnoses": ["acute_myocardial_infarction"],
            "value": True,
            "beat_ids": [],
            "formula": "troponin > 0.04",
            "triggered_symptoms": [
                {"node_name": "troponin", "value": 1.2, "beat_ids": [], "components": []}
            ],
        }
    ]
    case, result = _preclose(
        graph,
        visualization,
        beats=_beats(3),
        labels={"patient_values": {"troponin": 1.2}},
    )
    cand = next(item for item in case["candidates"] if item["id"] == "acute_myocardial_infarction")
    assert cand["active_ordinals"] == []
    assert cand["math_status"] == "present"
    assert result["rows"]["acute_myocardial_infarction"]["status"] != STATUS_ABSENT


def test_far_from_threshold_precloses_absent():
    graph = _rbbb_graph()
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[80.0, 82.0, 81.0],
        flags=[False, False, False],
        satisfied=False,
    )
    _case, result = _preclose(graph, [rule], beats=_beats(3))
    row = result["rows"]["Right_Bundle_Branch_Block"]
    assert row["status"] == STATUS_ABSENT
    assert row["decided_by"] == DECIDED_BY_CODE
    item = result["items"][row["evidence_ids"][0]]
    assert item["direction"] == "against"
    assert item["source"] == DECIDED_BY_CODE
    assert any(ref.startswith("rule:rbbb_rule") for ref in item["refs"])


def test_fired_on_every_beat_precloses_present():
    graph = _rbbb_graph()
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[140.0, 150.0, 145.0],
        flags=[True, True, True],
        satisfied=True,
    )
    _case, result = _preclose(graph, [rule], beats=_beats(3))
    row = result["rows"]["Right_Bundle_Branch_Block"]
    assert row["status"] == STATUS_PRESENT
    assert row["decided_by"] == DECIDED_BY_CODE
    item = result["items"][row["evidence_ids"][0]]
    assert item["direction"] == "supports"


def test_partial_beats_stay_open():
    graph = _rbbb_graph()
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[140.0, 80.0, 145.0],
        flags=[True, False, True],
        satisfied=True,
    )
    _case, result = _preclose(graph, [rule], beats=_beats(3))
    assert result["rows"]["Right_Bundle_Branch_Block"]["status"] == STATUS_OPEN


def test_missing_patient_field_stays_open():
    graph = _rbbb_graph(patient="age")
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[140.0, 150.0, 145.0],
        flags=[True, True, True],
        satisfied=True,
    )
    _case, result = _preclose(graph, [rule], beats=_beats(3))
    row = result["rows"]["Right_Bundle_Branch_Block"]
    assert row["status"] == STATUS_OPEN
    assert "age" in row["missing_fields"]


def test_activated_qualifier_keeps_diagnosis_open():
    graph = _rbbb_graph()
    graph.add_node(
        "rbbb_anatomy",
        type="Qualifier",
        activation="always",
        text="right bundle anatomy note",
        description="anatomy",
    )
    graph.add_edge("rbbb_anatomy", "Right_Bundle_Branch_Block", relationship="qualifies")
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[140.0, 150.0, 145.0],
        flags=[True, True, True],
        satisfied=True,
    )
    _case, result = _preclose(graph, [rule], beats=_beats(3))
    row = result["rows"]["Right_Bundle_Branch_Block"]
    assert row["status"] == STATUS_OPEN
    assert row["decided_by"] is None


def test_caveat_qualifier_blocks_present():
    graph = _rbbb_graph(caveat=True)
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[140.0, 150.0, 145.0],
        flags=[True, True, True],
        satisfied=True,
    )
    _case, result = _preclose(graph, [rule], beats=_beats(3))
    assert result["rows"]["Right_Bundle_Branch_Block"]["status"] == STATUS_OPEN


def test_apply_preclose_writes_ledger_and_evidence(tmp_path: Path):
    graph = _rbbb_graph()
    rule = _ecg_rule(
        "rbbb_rule",
        "Right_Bundle_Branch_Block",
        values=[80.0, 82.0, 81.0],
        flags=[False, False, False],
        satisfied=False,
    )
    case = build_case_store(graph, visualization=[rule], beats=_beats(3))
    run = tmp_path / "preclose_run"
    state = ReasoningRunState.load(run)
    try:
        with state.write("case") as tx:
            tx.replace(CASE_STORE, case)
        result = apply_preclose(state, graph=graph, visualization=[rule])
        ledger = state.read().payload(LEDGER_STORE)
        evidence = state.read().payload(EVIDENCE_STORE)
        row = ledger["rows"]["Right_Bundle_Branch_Block"]
        assert row["status"] == STATUS_ABSENT
        assert row["decided_by"] == DECIDED_BY_CODE
        assert evidence["items"][row["evidence_ids"][0]]["source"] == DECIDED_BY_CODE
        assert result["rows"]["Right_Bundle_Branch_Block"]["status"] == STATUS_ABSENT
    finally:
        discard_reasoning_run_state(run)
