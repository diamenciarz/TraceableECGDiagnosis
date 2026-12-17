"""Code checks, submit_report, overlay inference (STA-119 / R8)."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage

from reasoning.overlay import overlay_ranking
from app.reasoning_cache import (
    clear_reasoning_cache,
    get_reasoning_cache,
    run_key_from_graph_path,
    save_reasoning_cache,
    reasoning_cache_identity,
    sidecar_path_for,
)
from reasoning.checks import IDENTICAL_FAILURE_LIMIT, literal_number_issues
from reasoning.decide import decide
from reasoning.overlay import (
    ACTION_DISABLE,
    ACTION_ENABLE,
    ACTION_KEEP,
    ACTION_RESTRICT,
    infer_overlay,
    infer_overlay_action,
    math_fired,
)
from reasoning.preclose import STATUS_ABSENT, STATUS_OPEN, STATUS_PRESENT, STATUS_UNDETERMINED
from reasoning.report_fallback import apply_ledger_fallback_report_if_needed, report_is_submitted
from reasoning.report_tools import make_report_tools, submit_report, write_report
from reasoning.run_package import execute_v5_turn_loop
from reasoning.run_state import (
    CASE_STORE,
    CHECKS_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)
from reasoning.turn_loop import load_package_config
from tests.reasoning.test_decide import _supports_rbbb
from tests.reasoning.test_read_tools import _case
from tests.reasoning.test_turn_loop import ScriptedChatModel


def _loads(text: str) -> dict:
    assert not str(text).startswith("Error:"), text
    assert "not saved" not in str(text)
    return json.loads(text)


def _assert_write_blocked(result: str, field: str) -> None:
    assert "not saved" in result
    assert "write_report" in result
    assert f"Error: {field}:" in result



def _state_with_case(tmp_path: Path, case: dict, *, name: str = "checks") -> ReasoningRunState:
    state = ReasoningRunState.load(tmp_path / name)
    with state.write("case") as tx:
        tx.replace(CASE_STORE, case)
    return state


def _plant_rows(
    state: ReasoningRunState,
    rows: dict,
    items: dict | None = None,
) -> None:
    with state.write("ledger") as tx:
        tx.replace(LEDGER_STORE, {"schema_version": 1, "rows": rows})
        if items is not None:
            tx.replace(EVIDENCE_STORE, {"schema_version": 1, "items": items})


def _present_row(evidence_ids: list[str], *, beats: str = "all") -> dict:
    return {
        "status": STATUS_PRESENT,
        "decided_by": "agent",
        "evidence_ids": list(evidence_ids),
        "beats": beats,
        "missing_fields": [],
        "note": "",
    }


def _item(eid: str, refs: list[str]) -> dict:
    return {
        eid: {
            "direction": "supports",
            "claim": "criterion evaluated",
            "refs": refs,
            "resolved": [{"ref": refs[0], "scheme": "rule"}] if refs else [],
            "source": "agent",
        }
    }


def _closed_ledger(*, rbbb_present: bool = True, rbbb_evidence: list[str] | None = None) -> tuple[dict, dict]:
    rbbb_ids = ["E1"] if rbbb_evidence is None else list(rbbb_evidence)
    items = {}
    if rbbb_ids:
        items.update(_item(rbbb_ids[0], ["rule:Wide_QRS_Rule@all"]))
    rows = {
        "Right_Bundle_Branch_Block": _present_row(rbbb_ids) if rbbb_present else {
            "status": STATUS_ABSENT,
            "decided_by": "agent",
            "evidence_ids": rbbb_ids,
            "beats": "all",
            "missing_fields": [],
            "note": "ruled out",
        },
        "Long_QT": {
            "status": STATUS_UNDETERMINED,
            "decided_by": "code",
            "evidence_ids": [],
            "beats": "all",
            "missing_fields": ["patient:age"],
            "note": "not evaluable",
        },
    }
    return rows, items


def test_make_report_tools_includes_submit_report(tmp_path: Path):
    state = ReasoningRunState.load(tmp_path / "tools")
    try:
        names = [tool.name for tool in make_report_tools(state, agent_name="V10")]
        assert names == ["write_interpretation", "write_report", "view_report", "submit_report"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_write_report_missing_evidence_ref(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        result = write_report(state, "conclusion", "See [E9].")
        _assert_write_blocked(result, "refs")
        assert "Allowed:" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_write_report_unknown_embed_feature(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        result = write_report(state, "conclusion", "Check {{gauge feature=qrs_widht lead=V1}}.")
        _assert_write_blocked(result, "feature")
        assert "Allowed:" in result
        assert "qrs_duration" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_write_report_link_must_be_a_candidate(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        result = write_report(state, "conclusion", "See [[Not_A_Candidate]].")
        _assert_write_blocked(result, "links")
        assert "Allowed:" in result
        assert "Right_Bundle_Branch_Block" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_write_report_named_present_must_match_ledger(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        rows, items = _closed_ledger(rbbb_present=False)
        _plant_rows(state, rows, items)
        result = write_report(state, "conclusion", "[[Right_Bundle_Branch_Block]] in V1.")
        _assert_write_blocked(result, "links")
        assert "not present in the ledger" in result
        assert "Allowed:" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_write_report_matching_stored_number_is_allowed(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        result = _loads(
            write_report(
                state,
                "conclusion",
                "QRS duration is 140 ms on beat 2 [E1] {{gauge feature=qrs_duration lead=V1}}.",
            )
        )
        assert result["section"] == "conclusion"
        assert "unresolved_refs" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_write_report_mistyped_number_shows_value_embed(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        result = write_report(
            state,
            "conclusion",
            "QRS duration is 200 ms in V1 [E1].",
        )
        assert result.startswith("Error:") or "Error: value:" in result, result
        assert "not saved" in result
        assert "write_report" in result
        assert "200" in result
        assert "use {{value feature=qrs_duration lead=V1}}" in result
        assert "{{value feature=qrs_duration lead=V1}}" in result
        assert "Allowed:" in result
        report = state.read().payload(REPORT_STORE)
        sections = report.get("sections") if isinstance(report, dict) else {}
        assert not (sections or {}).get("conclusion")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_write_report_lists_every_value_token_and_does_not_save(tmp_path: Path):
    case = _case()
    reads = dict(case.get("reads") or {})
    features = dict(reads.get("features") or {})
    features["ST_deviation_J_point_lead_V2"] = {
        "id": "ST_deviation_J_point_lead_V2",
        "stem": "ST_deviation_J_point",
        "lead": "V2",
        "values": {"0": 1.2, "1": 1.3},
        "unit": "mm",
    }
    reads["features"] = features
    case["reads"] = reads
    state = _state_with_case(tmp_path, case, name="st_values")
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        result = write_report(
            state,
            "conclusion",
            "ST deviation is 8 mm in V2 [E1]. QRS duration is 200 ms in V1.",
        )
        assert "not saved" in result
        assert "use {{value feature=ST_deviation_J_point lead=V2}}" in result
        assert "use {{value feature=qrs_duration lead=V1}}" in result
        assert result.count("Error: value:") >= 2
        report = state.read().payload(REPORT_STORE)
        sections = report.get("sections") if isinstance(report, dict) else {}
        assert not (sections or {}).get("conclusion")
        issues = literal_number_issues(
            "ST deviation is 8 mm in V2.",
            case=case,
        )
        assert issues
        assert "use {{value feature=ST_deviation_J_point lead=V2}}" in issues[0].error
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_write_report_out_of_window_beats(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        result = write_report(
            state,
            "conclusion",
            "Morphology {{strip lead=V1 beats=9-12}} [E1].",
        )
        _assert_write_blocked(result, "beats")
        assert "outside the window" in result
        assert "Allowed:" in result
        assert "all" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_write_report_confidence_resolves_source_in_code(tmp_path: Path):
    case = _case()
    state = _state_with_case(tmp_path, case)
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        result = write_report(
            state,
            "conclusion",
            "Certainty {{confidence node=Right_Bundle_Branch_Block source=q_missing}} [E1].",
        )
        assert "Error: embed:" in result or "Error: confidence:" in result, result
        assert "not saved" in result
        ok = _loads(
            write_report(
                state,
                "conclusion",
                "Certainty {{confidence node=Right_Bundle_Branch_Block}} [E1].",
            )
        )
        assert ok["section"] == "conclusion"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_identical_structural_write_failures_stay_blocked(tmp_path: Path):
    """STA-474: a structural check (a bad embed) is never downgraded, however often it repeats."""
    state = _state_with_case(tmp_path, _case(), name="strikes")
    try:
        body = "Check {{gauge feature=qrs_widht lead=V1}}."
        for _ in range(IDENTICAL_FAILURE_LIMIT + 2):
            result = write_report(state, "conclusion", body)
            _assert_write_blocked(result, "feature")
        checks = state.read().payload(CHECKS_STORE)
        assert checks["warnings"] == []
        report = state.read().payload(REPORT_STORE)
        assert "conclusion" not in report["sections"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_identical_stylistic_write_failures_downgrade_to_warning(tmp_path: Path):
    """A stylistic check (a typed number) still downgrades on its 3rd identical failure."""
    state = _state_with_case(tmp_path, _case(), name="strikes_style")
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        body = "QRS duration is 200 ms in V1 [E1]."
        for _ in range(IDENTICAL_FAILURE_LIMIT - 1):
            result = write_report(state, "conclusion", body)
            _assert_write_blocked(result, "value")
        third = _loads(write_report(state, "conclusion", body))
        assert third["warnings"]
        assert third["warnings"][0]["downgraded"] is True
        assert third["warnings"][0]["check"] == "value"
        checks = state.read().payload(CHECKS_STORE)
        assert checks["warnings"]
        report = state.read().payload(REPORT_STORE)
        assert "conclusion" in report["sections"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_submit_open_row(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        _plant_rows(
            state,
            {
                "Right_Bundle_Branch_Block": {
                    "status": STATUS_OPEN,
                    "decided_by": "code",
                    "evidence_ids": [],
                    "beats": "all",
                },
                "Long_QT": {
                    "status": STATUS_UNDETERMINED,
                    "decided_by": "code",
                    "evidence_ids": [],
                    "beats": "all",
                },
            },
            {},
        )
        result = submit_report(state, agent_name="V10")
        assert result.startswith("Error: ledger:")
        assert "still open" in result
        assert "undetermined" in result
        assert "Allowed:" in result
        assert report_is_submitted(state.read().payload(REPORT_STORE)) is False
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_submit_present_diagnosis_missing_from_conclusion(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        _loads(write_report(state, "conclusion", "Wide QRS [E1]."))
        _loads(write_report(state, "conclusion", "Sinus rhythm."))
        result = submit_report(state, agent_name="V10")
        assert result.startswith("Error: conclusion:")
        assert "missing from the Conclusion" in result
        assert "[[Right_Bundle_Branch_Block]]" in result
        assert "Allowed:" in result
        assert report_is_submitted(state.read().payload(REPORT_STORE)) is False
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_submit_present_row_without_evidence(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        rows, items = _closed_ledger(rbbb_evidence=[])
        rows["Right_Bundle_Branch_Block"]["evidence_ids"] = []
        _plant_rows(state, rows, items)
        _loads(write_report(state, "conclusion", "[[Right_Bundle_Branch_Block]]."))
        result = submit_report(state, agent_name="V10")
        assert result.startswith("Error: evidence:")
        assert "present but has no evidence" in result
        assert "Allowed:" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_submit_absent_row_without_evidence(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        rows, items = _closed_ledger(rbbb_present=False, rbbb_evidence=[])
        rows["Right_Bundle_Branch_Block"]["evidence_ids"] = []
        _plant_rows(state, rows, items)
        _loads(write_report(state, "conclusion", "No conduction block."))
        result = submit_report(state, agent_name="V10")
        assert result.startswith("Error: evidence:")
        assert "absent but has no evidence" in result
        assert "Allowed:" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_submit_unresolved_ref(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        _loads(write_report(state, "conclusion", "[[Right_Bundle_Branch_Block]] [E1]."))
        with state.write("break") as tx:
            report = dict(state.read().payload(REPORT_STORE))
            sections = dict(report.get("sections") or {})
            sections["conclusion"] = {"markdown": "[[Right_Bundle_Branch_Block]] Broken [E99]."}
            report["sections"] = sections
            tx.replace(REPORT_STORE, report)
        result = submit_report(state, agent_name="V10")
        assert result.startswith("Error: refs:")
        assert "E99" in result
        assert "Allowed:" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_submit_unresolved_embed(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        _loads(write_report(state, "conclusion", "[[Right_Bundle_Branch_Block]] [E1]."))
        with state.write("break") as tx:
            report = dict(state.read().payload(REPORT_STORE))
            sections = dict(report.get("sections") or {})
            sections["conclusion"] = {"markdown": "[[Right_Bundle_Branch_Block]] Bad {{gauge feature=qrs_widht lead=V1}}."}
            report["sections"] = sections
            tx.replace(REPORT_STORE, report)
        result = submit_report(state, agent_name="V10")
        assert result.startswith("Error: feature:")
        assert "Allowed:" in result
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_submit_report_sets_submitted_and_skips_fallback(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        _loads(write_report(state, "conclusion", "Wide QRS [E1]."))
        _loads(write_report(state, "conclusion", "[[Right_Bundle_Branch_Block]] [E1]."))
        payload = _loads(submit_report(state, agent_name="V10"))
        assert payload["submitted"] is True
        report = state.read().payload(REPORT_STORE)
        assert report["submitted"] is True
        assert report["incomplete"] is False
        assert report_is_submitted(report) is True
        assert not apply_ledger_fallback_report_if_needed(state, stopped_reason="no_tool_calls")
        assert report_is_submitted(state.read().payload(REPORT_STORE)) is True
        actions = payload["overlay"]["diagnoses"]
        assert actions["Right_Bundle_Branch_Block"]["action"] == ACTION_KEEP
        assert actions["Long_QT"]["action"] == ACTION_KEEP
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_overlay_actions_keep_enable_disable_restrict():
    window = [0, 1, 2]
    assert (
        infer_overlay_action(status=STATUS_PRESENT, math_is_fired=True, beats="all", window=window)
        == ACTION_KEEP
    )
    assert (
        infer_overlay_action(status=STATUS_PRESENT, math_is_fired=False, beats="all", window=window)
        == ACTION_ENABLE
    )
    assert (
        infer_overlay_action(status=STATUS_ABSENT, math_is_fired=True, beats="all", window=window)
        == ACTION_DISABLE
    )
    assert (
        infer_overlay_action(status=STATUS_PRESENT, math_is_fired=True, beats="0-1", window=window)
        == ACTION_RESTRICT
    )
    assert (
        infer_overlay_action(status=STATUS_UNDETERMINED, math_is_fired=True, beats="all", window=window)
        == ACTION_KEEP
    )
    assert (
        infer_overlay_action(status="pending", math_is_fired=False, beats="all", window=window)
        == ACTION_KEEP
    )


def test_pending_math_is_not_fired_and_not_decided():
    from tests.reasoning.test_case_builder import pending_ami_case

    _graph, _visualization, case = pending_ami_case()
    dx = "acute_myocardial_infarction"
    assert math_fired(case, dx) is False
    assert infer_overlay_action(status="pending", math_is_fired=False) == ACTION_KEEP


def test_infer_overlay_order_and_restrict(tmp_path: Path):
    case = _case()
    state = _state_with_case(tmp_path, case, name="overlay")
    try:
        rows, items = _closed_ledger()
        rows["Right_Bundle_Branch_Block"]["beats"] = "0-1"
        items["E2"] = {
            "direction": "supports",
            "claim": "second item",
            "refs": ["feature:qrs_duration@0-2:V1"],
            "source": "agent",
        }
        rows["Right_Bundle_Branch_Block"]["evidence_ids"] = ["E1", "E2"]
        rows["Long_QT"] = _present_row(["E3"])
        items["E3"] = {
            "direction": "supports",
            "claim": "qt review",
            "refs": ["rule:long_qt_rule@all"],
            "source": "agent",
        }
        overlay = infer_overlay(case, {"rows": rows}, {"items": items})
        assert overlay["diagnoses"]["Right_Bundle_Branch_Block"]["action"] == ACTION_RESTRICT
        assert overlay["diagnoses"]["Long_QT"]["action"] == ACTION_ENABLE
        assert overlay["order"][0] == "Right_Bundle_Branch_Block"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_legacy_sidecar_toggle_contract(tmp_path: Path, monkeypatch):
    from app import reasoning_cache as reason_mod

    cache_root = tmp_path / "reasoning_cache"
    monkeypatch.setattr(reason_mod, "CACHE_DIR", cache_root)
    clear_reasoning_cache()
    case = _case()
    case["graph"] = {"path": "run_x/Graph.graphml", "mtime_ns": 3_000_000_000}
    state = _state_with_case(tmp_path, case, name="sidecar")
    from reasoning.run_scope import stamp_run_origin

    stamp_run_origin(Path(state.run_dir), "app")
    try:
        rows, items = _closed_ledger()
        _plant_rows(state, rows, items)
        _loads(write_report(state, "conclusion", "[[Right_Bundle_Branch_Block]] [E1]."))
        payload = _loads(submit_report(state, agent_name="V10"))
        sidecar = payload.get("sidecar")
        assert sidecar
        path = Path(sidecar)
        assert path.is_file()
        assert path.suffix == ".json"
        signal_id = "uploaded:demo/rbbb"
        graph_path = "run_x/Graph.graphml"
        # The sidecar is saved under the run's agent and strategy (STA-423).
        _agent, strategy = reasoning_cache_identity("V10", None)
        entry = get_reasoning_cache(signal_id, graph_path, 3.0, None, strategy, "V10")
        assert entry.diagnoses
        assert entry.diagnoses["Right_Bundle_Branch_Block"].action == ACTION_KEEP
        assert entry.applied == "reasoning"
        ranking = overlay_ranking(
            [{"name": "Right_Bundle_Branch_Block", "active": True, "rank": 0}],
            entry,
            list(entry.covered_r_peaks or [100, 200, 300]),
        )
        assert ranking
        entry.applied = "math"
        if isinstance(entry.log, dict):
            entry.log["applied"] = "math"
        save_reasoning_cache(signal_id, run_key_from_graph_path(graph_path), entry)
        toggled = get_reasoning_cache(signal_id, graph_path, 3.0, None, strategy, "V10")
        assert toggled.applied == "math"
        toggled.applied = "reasoning"
        if isinstance(toggled.log, dict):
            toggled.log["applied"] = "reasoning"
        save_reasoning_cache(signal_id, run_key_from_graph_path(graph_path), toggled)
        assert get_reasoning_cache(signal_id, graph_path, 3.0, None, strategy, "V10").applied == "reasoning"
        assert sidecar_path_for(signal_id, graph_path, agent_version="V10", strategy=strategy).is_file()
    finally:
        clear_reasoning_cache()
        discard_reasoning_run_state(state.run_dir)


def test_fake_model_can_submit_report(tmp_path: Path):
    case = _case()
    state = _state_with_case(tmp_path, case, name="fake")
    try:
        decide(
            state,
            "Right_Bundle_Branch_Block",
            "present",
            evidence_items=_supports_rbbb(["rule:Wide_QRS_Rule@all"]),
        )
        decide(
            state,
            "Long_QT",
            "undetermined",
            missing=["patient:age"],
        )
        ledger = state.read().payload(LEDGER_STORE)
        eid = ledger["rows"]["Right_Bundle_Branch_Block"]["evidence_ids"][0]
        responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_report",
                        "args": {
                            "section": "conclusion",
                            "markdown": f"Wide QRS [{eid}].",
                        },
                        "id": "w1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_report",
                        "args": {
                            "section": "conclusion",
                            "markdown": f"[[Right_Bundle_Branch_Block]] [{eid}].",
                        },
                        "id": "w2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_report",
                        "args": {},
                        "id": "s1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Submitted."),
        ]
        fake = ScriptedChatModel(responses=responses)
        config = load_package_config()
        config["max_iterations"] = 8
        from reasoning.context_tabs import IdleContextTabsModel
        from reasoning.qualifier_eval import IdleQualifierEvalModel
        from reasoning.signal_check import IdleSignalCheckModel

        result = execute_v5_turn_loop(
            state,
            llm=fake,
            model_name="fake-test-model",
            extra_tools=[*make_report_tools(state, agent_name="V10")],
            config=config,
            signal_check_llm=IdleSignalCheckModel(),
            qualifier_eval_llm=IdleQualifierEvalModel(),
            context_tabs_llm=IdleContextTabsModel(),
        )
        assert result.turns >= 1
        report = state.read().payload(REPORT_STORE)
        assert report_is_submitted(report) is True
        assert report.get("incomplete") is not True
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_unparsed_double_brace_is_a_recoverable_error(tmp_path: Path):
    state = _state_with_case(tmp_path, _case())
    try:
        result = write_report(state, "conclusion", "See {{not a closed embed}}.")
        _assert_write_blocked(result, "embed")
        assert "Allowed:" in result
    finally:
        discard_reasoning_run_state(state.run_dir)
