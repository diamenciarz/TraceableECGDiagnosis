"""Evidence refs and the decide tool (STA-117 / R6)."""

from __future__ import annotations

import json
from pathlib import Path

from symptom_detection.delineation_cache import DELINEATION_MISSING_STATUS
from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads, case_reads, is_known_ref
from reasoning.decide import DECIDED_BY_AGENT, decide, make_decide_tool
from reasoning.preclose import DECIDED_BY_CODE, STATUS_ABSENT, STATUS_PRESENT, apply_preclose
from reasoning.read_tools import (
    inspect_diagnosis,
    inspect_feature,
    inspect_rule,
    make_read_tools,
    missing_info,
    read_document,
    read_patient,
)
from reasoning.refs import is_well_formed_ref, parse_ref
from reasoning.resolve import resolve_ref
from reasoning.run_state import (
    CASE_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)

from tests.reasoning.test_read_tools import (
    _case,
    _documents,
    _graph,
    _history,
    _labels,
    _visualization,
)


def _loads(result: str) -> dict:
    assert not str(result).startswith("Error:"), result
    payload = json.loads(result)
    assert isinstance(payload, dict)
    return payload


def _state_with_case(tmp_path: Path, case: dict, *, name: str = "decide") -> ReasoningRunState:
    run = tmp_path / name
    state = ReasoningRunState.load(run)
    with state.write("case") as tx:
        tx.replace(CASE_STORE, case)
    return state


def _zero_beat_case() -> dict:
    graph = _graph()
    visualization = _visualization()
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=[],
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
        signal_id="uploaded:demo/rbbb",
    )
    return attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=[],
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
    )


def _delineation_missing_case() -> dict:
    graph = _graph()
    visualization = _visualization()
    case = build_case_store(
        graph,
        visualization=visualization,
        beats=[],
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
        signal_id="uploaded:demo/rbbb",
        delineation_status=DELINEATION_MISSING_STATUS,
    )
    return attach_case_reads(
        case,
        graph,
        visualization=visualization,
        beats=[],
        labels=_labels(),
        documents=_documents(),
        node_history=_history(),
    )


def _supports_rbbb(refs: list[str]) -> list[dict]:
    return [
        {
            "direction": "supports",
            "claim": "QRS is wide in V1-V2 on every beat",
            "refs": refs,
        }
    ]


def test_agent_redecides_preclosed_row(tmp_path: Path):
    case = _case()
    graph = _graph()
    for qid in ("rbbb_caveat", "rbbb_paced", "lqt_note", "lqt_age"):
        if graph.has_node(qid):
            graph.remove_node(qid)
    visualization = _visualization()
    extra_v1 = dict(visualization[0])
    extra_v1["triggered_symptoms"] = [
        {
            "node_name": "qrs_duration_lead_V2",
            "value": [136.0, 137.0, 135.0],
            "beat_ids": [0, 1, 2],
            "components": [],
        },
        *extra_v1["triggered_symptoms"],
    ]
    visualization_with_v2 = [extra_v1, visualization[1]]
    state = _state_with_case(tmp_path, case)
    try:
        apply_preclose(state, graph=graph, visualization=visualization_with_v2)
        ledger = state.read().payload(LEDGER_STORE)
        row = ledger["rows"]["Right_Bundle_Branch_Block"]
        assert row["status"] == STATUS_PRESENT
        assert row["decided_by"] == DECIDED_BY_CODE
        old_ids = list(row["evidence_ids"])
        assert old_ids

        inspected = _loads(inspect_diagnosis(case, ["Right_Bundle_Branch_Block"]))
        quote_ref = ((case_reads(case).get("diagnoses") or {}).get("Right_Bundle_Branch_Block") or {}).get("quotes")[0]
        feature = _loads(
            inspect_feature(case, "qrs_duration", range="0-2", leads=["V1", "V2"])
        )
        result = _loads(
            decide(
                state,
                "Right_Bundle_Branch_Block",
                "present",
                evidence_items=[
                    {
                        "direction": "supports",
                        "claim": "QRS is wide in V1-V2 on every beat",
                        "refs": ["rule:Wide_QRS_Rule@all", feature["ref"]],
                    },
                    {
                        "direction": "caveat",
                        "claim": "Right precordial QRS delay is noted",
                        "refs": [quote_ref],
                    },
                ],
                beats="all",
            )
        )
        assert result["replaced"] is True
        assert result["decided_by"] == DECIDED_BY_AGENT
        assert result["retired_ids"] == old_ids
        assert result["evidence_ids"]
        assert result["evidence_ids"] != old_ids
        for eid in old_ids:
            assert eid not in result["evidence_ids"]

        ledger = state.read().payload(LEDGER_STORE)
        evidence = state.read().payload(EVIDENCE_STORE)
        updated = ledger["rows"]["Right_Bundle_Branch_Block"]
        assert updated["status"] == STATUS_PRESENT
        assert updated["decided_by"] == DECIDED_BY_AGENT
        assert updated["previous"]["status"] == STATUS_PRESENT
        assert updated["previous"]["decided_by"] == DECIDED_BY_CODE
        assert updated["previous"]["evidence_ids"] == old_ids
        for eid in old_ids:
            assert evidence["items"][eid]["retired"] is True
            assert eid not in updated["evidence_ids"]
        for eid in updated["evidence_ids"]:
            item = evidence["items"][eid]
            assert item.get("retired") is not True
            assert item["source"] == DECIDED_BY_AGENT
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_absent_without_citing_a_rule_is_rejected_when_criterion_not_evaluable(tmp_path: Path):
    """Citing a measurement or document cannot skip the diagnosis's own criterion."""
    case = _zero_beat_case()
    graph = _graph()
    visualization = _visualization()
    state = _state_with_case(tmp_path, case, name="no-rule")
    try:
        apply_preclose(state, graph=graph, visualization=visualization)
        before = state.read().payload(LEDGER_STORE)
        assert before["rows"]["Long_QT"]["status"] != STATUS_ABSENT
        result = decide(
            state,
            "Long_QT",
            "absent",
            evidence_items=[
                {
                    "direction": "against",
                    "claim": "QT is not prolonged",
                    "refs": ["doc:referral_note"],
                }
            ],
        )
        assert isinstance(result, str)
        assert result.startswith("Error: status:")
        assert "Allowed:" in result
        assert result.endswith(".")
        assert "undetermined" in result
        after = state.read().payload(LEDGER_STORE)
        assert after["rows"]["Long_QT"]["status"] != STATUS_ABSENT
        assert after["rows"]["Long_QT"]["decided_by"] != DECIDED_BY_AGENT
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_absent_on_zero_beat_rule_returns_recoverable_error(tmp_path: Path):
    case = _zero_beat_case()
    graph = _graph()
    visualization = _visualization()
    state = _state_with_case(tmp_path, case, name="zero")
    try:
        apply_preclose(state, graph=graph, visualization=visualization)
        ledger = state.read().payload(LEDGER_STORE)
        assert ledger["rows"]["Long_QT"]["status"] != STATUS_ABSENT
        result = decide(
            state,
            "Long_QT",
            "absent",
            evidence_items=[
                {
                    "direction": "against",
                    "claim": "QT is not prolonged",
                    "refs": ["rule:long_qt_rule@all"],
                }
            ],
        )
        assert isinstance(result, str)
        assert result.startswith("Error: status:")
        assert "Allowed:" in result
        assert result.endswith(".")
        assert "undetermined" in result
        assert "0 analysable beats" in result
        after = state.read().payload(LEDGER_STORE)
        assert after["rows"]["Long_QT"]["status"] != STATUS_ABSENT
        assert after["rows"]["Long_QT"]["decided_by"] != DECIDED_BY_AGENT
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_absent_on_delineation_missing_returns_recoverable_error(tmp_path: Path):
    case = _delineation_missing_case()
    graph = _graph()
    visualization = _visualization()
    state = _state_with_case(tmp_path, case, name="delin-missing")
    try:
        apply_preclose(state, graph=graph, visualization=visualization)
        result = decide(
            state,
            "Long_QT",
            "absent",
            evidence_items=[
                {
                    "direction": "against",
                    "claim": "QT is not prolonged",
                    "refs": ["rule:long_qt_rule@all"],
                }
            ],
        )
        assert isinstance(result, str)
        assert result.startswith("Error: status:")
        assert "0 analysable beats" not in result
        assert DELINEATION_MISSING_STATUS in result
        assert 'reason "delineation missing"' in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_measured_values_come_from_refs_not_the_call(tmp_path: Path):
    case = _case()
    state = _state_with_case(tmp_path, case, name="values")
    try:
        result = _loads(
            decide(
                state,
                "Right_Bundle_Branch_Block",
                "present",
                evidence_items=[
                    {
                        "direction": "supports",
                        "claim": "QRS is wide in V1 on every beat",
                        "refs": ["feature:qrs_duration@0-2:V1", "rule:Wide_QRS_Rule@all"],
                        "value": 999,
                        "cutoff": 1,
                    }
                ],
            )
        )
        dumped = json.dumps(result)
        assert "999" not in dumped
        items = result["items"]
        assert items
        resolved = items[0]["resolved"]
        by_scheme = {row["scheme"]: row for row in resolved}
        feature = by_scheme["feature"]
        rule = by_scheme["rule"]
        assert feature["min"] == 138.0
        assert feature["max"] == 142.0
        assert feature["cutoff"] == 120.0
        assert "999" not in json.dumps(feature)
        # rule internals were delivered by inspect_rule; decide does not echo them (item 7)
        assert rule["ref"] == "rule:Wide_QRS_Rule@all"
        assert "formula" not in rule and "cutoff" not in rule and "output_runs" not in rule
        stored = state.read().payload(EVIDENCE_STORE)["items"][result["evidence_ids"][0]]
        assert "value" not in stored
        assert "cutoff" not in stored
        assert stored["resolved"][0]["scheme"] in {"feature", "rule"}
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_decide_accepts_refs_returned_by_read_tools(tmp_path: Path):
    case = _case()
    state = _state_with_case(tmp_path, case, name="roundtrip")
    try:
        inspected = _loads(
            inspect_diagnosis(case, ["Right_Bundle_Branch_Block", "Long_QT"])
        )
        rbbb = inspected["diagnoses"][0]
        long_qt = inspected["diagnoses"][1]
        rule_ref = rbbb["rules"][0]["ref"]
        quote_ref = ((case_reads(case).get("diagnoses") or {}).get("Right_Bundle_Branch_Block") or {}).get("quotes")[0]
        feature = _loads(
            inspect_feature(case, "qrs_duration", range="0-2", leads=["V1", "V2"])
        )
        feature_ref = feature["ref"]
        rule = _loads(inspect_rule(case, "Wide_QRS_Rule", beats="all"))
        assert rule["ref"] == rule_ref
        quote_payload, quote_err = resolve_ref(case, quote_ref)
        assert quote_err is None, quote_err
        assert quote_payload is not None
        patient = _loads(read_patient(case, ["age"]))
        patient_ref = patient["fields"][0]["ref"]
        missing = _loads(missing_info(case, "Long_QT"))
        missing_refs = [field["ref"] for item in missing["sets"] for field in item["fields"]]
        doc = _loads(read_document(case, "referral_note"))
        refs = [rule_ref, feature_ref, quote_ref, patient_ref, doc["ref"]]
        for ref in refs:
            assert is_well_formed_ref(ref)
            assert is_known_ref(case, ref)
            payload, err = resolve_ref(case, ref)
            assert err is None, err
            assert payload is not None
            assert parse_ref(payload["ref"]) is not None
        if missing_refs:
            for ref in missing_refs:
                assert is_well_formed_ref(ref)
                payload, err = resolve_ref(case, ref)
                assert err is None, err

        result = _loads(
            decide(
                state,
                "Right_Bundle_Branch_Block",
                "present",
                evidence_items=_supports_rbbb(refs),
                beats="all",
            )
        )
        item = result["items"][0]
        assert "refs" not in item and "claim" not in item  # the caller's own evidence is not echoed back
        stored = state.read().payload(EVIDENCE_STORE)["items"][item["id"]]
        assert len(stored["refs"]) == len(refs)
        resolved_schemes = {row["scheme"] for row in result["items"][0]["resolved"]}
        assert resolved_schemes == {"rule", "feature", "quote", "patient", "doc"}
        doc_resolved = next(
            row for row in result["items"][0]["resolved"] if row["scheme"] == "doc"
        )
        assert "text" not in doc_resolved
        assert "missing_patient" not in long_qt  # age (present) is the only patient field in its tree (item 7)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_unknown_and_malformed_refs_use_error_shape(tmp_path: Path):
    case = _case()
    state = _state_with_case(tmp_path, case, name="errors")
    try:
        unknown = decide(
            state,
            "Right_Bundle_Branch_Block",
            "present",
            evidence_items=_supports_rbbb(["rule:NoSuchRule@all"]),
        )
        assert unknown.startswith("Error: refs:")
        assert "Allowed:" in unknown
        assert unknown.endswith(".")
        malformed = decide(
            state,
            "Right_Bundle_Branch_Block",
            "present",
            evidence_items=_supports_rbbb(["qrs_duration"]),
        )
        assert malformed.startswith("Error: refs:")
        assert "rule:<id>@<beats>" in malformed
        bad_status = decide(
            state,
            "Right_Bundle_Branch_Block",
            "ruled_out",
            evidence_items=_supports_rbbb(["rule:Wide_QRS_Rule@all"]),
        )
        assert bad_status.startswith("Error: status:")
        assert "present" in bad_status
        ledger = state.read().payload(LEDGER_STORE)
        assert "Right_Bundle_Branch_Block" not in ledger.get("rows", {})
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_open_reopens_and_retires_evidence(tmp_path: Path):
    case = _case()
    state = _state_with_case(tmp_path, case, name="open")
    try:
        first = _loads(
            decide(
                state,
                "Right_Bundle_Branch_Block",
                "present",
                evidence_items=_supports_rbbb(["rule:Wide_QRS_Rule@all"]),
            )
        )
        opened = _loads(
            decide(
                state,
                "Right_Bundle_Branch_Block",
                "open",
                missing=["patient:sex"],
            )
        )
        assert opened["status"] == "open"
        assert opened["retired_ids"] == first["evidence_ids"]
        assert opened["evidence_ids"] == []
        assert opened["missing_fields"] == ["patient:sex"]
        row = state.read().payload(LEDGER_STORE)["rows"]["Right_Bundle_Branch_Block"]
        assert row["previous"]["status"] == STATUS_PRESENT
        assert row["decided_by"] == DECIDED_BY_AGENT
        for eid in first["evidence_ids"]:
            assert state.read().payload(EVIDENCE_STORE)["items"][eid]["retired"] is True
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_langchain_decide_tool_product_and_example(tmp_path: Path):
    case = _case()
    state = _state_with_case(tmp_path, case, name="tool")
    try:
        tool = make_decide_tool(state)
        description = tool.description or ""
        assert "ledger row" in description.lower()
        assert "Example:" in description
        assert "Right_Bundle_Branch_Block" in description
        assert '"status": "undetermined"' in description
        assert "no analysable beats" in description
        assert "Long_QT" in description
        payload = _loads(
            tool.invoke(
                {
                    "diagnosis": "Right_Bundle_Branch_Block",
                    "status": "present",
                    "beats": "all",
                    "evidence_items": _supports_rbbb(["rule:Wide_QRS_Rule@all"]),
                }
            )
        )
        assert payload["evidence_ids"]
        reads = {item.name: item for item in make_read_tools(state)}
        assert "decide" not in reads
        bad = tool.invoke(
            {
                "diagnosis": "NoSuchDx",
                "status": "present",
                "evidence_items": _supports_rbbb(["rule:Wide_QRS_Rule@all"]),
            }
        )
        assert bad.startswith("Error: diagnosis:")
        assert "Allowed:" in bad
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_undetermined_with_missing_field(tmp_path: Path):
    case = _case()
    state = _state_with_case(tmp_path, case, name="missing")
    try:
        result = _loads(
            decide(
                state,
                "Long_QT",
                "undetermined",
                missing=["sex"],
            )
        )
        assert result["status"] == "undetermined"
        assert result["missing_fields"] == ["patient:sex"]
        assert result["evidence_ids"] == []
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_resolve_ref_fills_cut_point_for_read_tool_feature():
    case = _case()
    payload, err = resolve_ref(case, "feature:qrs_duration@0-2:V1,V2")
    assert err is None, err
    assert payload is not None
    assert payload["ref"] == "feature:qrs_duration@0-2:V1,V2"
    assert payload["cutoff"] == 120.0
    assert payload["n"] > 0
    assert "V1" in payload["by_lead"]
    unknown, unknown_err = resolve_ref(case, "feature:qrs_widht@all")
    assert unknown is None
    assert unknown_err is not None
    assert unknown_err.startswith("Error: refs:")
    assert "Allowed:" in unknown_err
