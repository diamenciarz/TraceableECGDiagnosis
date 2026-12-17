"""STA-474: checks and the report read one ledger; repeated structural failure ends in one fallback.

Real data: the case B rerun fixtures (tests/fixtures/caseB_rerun, STA-457). Real tools
(``decide``, ``write_report``, ``submit_report``, the turn loop). Scripted models only
where a provider call would happen.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from ecgpipeline import step_records
from graph_building.run_state import thaw
from reasoning import checks as checks_module
from reasoning.checks import (
    CHECK_EVIDENCE,
    CHECK_STANDARD_STATEMENT,
    CHECK_VALUES,
    IDENTICAL_FAILURE_LIMIT,
    STRUCTURAL_CHECKS,
    STYLISTIC_CHECKS,
    snapshot_stores,
    submit_check_issues,
)
from reasoning.decide import decide
from reasoning.freeze import load_frozen, report_case_ledger, save_frozen
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.report_fallback import apply_ledger_fallback_report_if_needed
from reasoning.report_tools import make_report_tools, submit_report, write_report
from reasoning.run_package import execute_v5_turn_loop
from reasoning.run_state import (
    CASE_STORE,
    CHECKS_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    ReasoningRunState,
    bind_reasoning_run_state,
    discard_reasoning_run_state,
)
from reasoning.turn_loop import load_package_config, run_turn_loop
from tests.reasoning.test_turn_loop import _seed_run

FIXTURE_STATE = Path(__file__).resolve().parents[1] / "fixtures" / "caseB_rerun" / "state"
DX = "distal_lad_occlusion_suggested"
RE_DECIDE_REF = "rule:rule_distal_lad_occlusion_suggested@3-6,8-10"
PAIRED_CASE_KEYS = ("reads", "evaluability", "candidates", "beat_index")


def _fixture(name: str) -> dict:
    return json.loads((FIXTURE_STATE / f"{name}.v000167.json").read_text(encoding="utf-8"))


def _case_b_state(tmp_path: Path) -> ReasoningRunState:
    """The real case B stores (case, frozen, ledger, evidence, overrides, facts) in a run state."""
    state = bind_reasoning_run_state(ReasoningRunState(tmp_path / "caseB_run"))
    with state.write("caseB_fixture") as tx:
        for store, name in (
            (CASE_STORE, "case"),
            (LEDGER_STORE, "diagnosis_ledger"),
            (EVIDENCE_STORE, "evidence"),
            ("overrides", "overrides"),
            ("qualifier_facts", "qualifier_facts"),
            ("frozen", "frozen"),
        ):
            tx.replace(store, _fixture(name))
    return state


def _present_ids(state: ReasoningRunState) -> list[str]:
    rows = state.read().payload(LEDGER_STORE)["rows"]
    return [dx for dx, row in rows.items() if row.get("status") == "present"]


def _built_state_without_live_evidence(tmp_path: Path) -> tuple[ReasoningRunState, list[str]]:
    """BUILT-STATE PIN: the 13 present rows of case B with every evidence item retired.

    Synthetic (live evidence stripped), not a replay of the run. The Conclusion names
    every present diagnosis so the only structural issues are the evidence ones.
    """
    state = _case_b_state(tmp_path)
    present = _present_ids(state)
    with state.write("strip_evidence") as tx:
        evidence = thaw(tx.current(EVIDENCE_STORE))
        for row in tx.current(LEDGER_STORE)["rows"].values():
            if row.get("status") != "present":
                continue
            for eid in row["evidence_ids"]:
                evidence["items"][eid]["retired"] = True
        tx.replace(EVIDENCE_STORE, evidence)
        report = thaw(tx.current(REPORT_STORE))
        report["sections"]["conclusion"] = {"markdown": " ".join(f"[[{dx}]]" for dx in present)}
        tx.replace(REPORT_STORE, report)
    return state, present


def _fallback_records(run_dir: Path) -> list[dict]:
    return [
        row
        for row in step_records.load_records(run_dir, "fallback_report")
        if row.get("kind") == "finished"
    ]


# --- AC1: red on master, real frozen/live pair ----------------------------------------


def test_redecide_after_freeze_leaves_no_evidence_error(tmp_path: Path):
    state = _case_b_state(tmp_path)
    try:
        assert load_frozen(state)["frozen"] is True
        out = decide(
            state,
            DX,
            "present",
            [{"direction": "supports", "claim": "beat-specific", "refs": [RE_DECIDE_REF]}],
            beats="3-6,8-10",
        )
        new_id = json.loads(out)["evidence_ids"][0]
        case, ledger, evidence, report = snapshot_stores(state)
        issues, _by_ev, _by_embed = submit_check_issues(
            case=case, evidence=evidence, ledger=ledger, report=report
        )
        evidence_errors = [issue.error for issue in issues if issue.check == CHECK_EVIDENCE]
        assert evidence_errors == [], evidence_errors
        assert ledger["rows"][DX]["evidence_ids"] == [new_id]
    finally:
        discard_reasoning_run_state(state.run_dir)


# --- AC2: built-state pin, three real submits -------------------------------------------


def test_built_state_three_submits_end_in_one_fallback(tmp_path: Path):
    state, present = _built_state_without_live_evidence(tmp_path)
    try:
        assert len(present) == 13
        replies = [submit_report(state, agent_name="V9") for _ in range(4)]
        for reply in replies[:2]:
            assert reply.startswith("Error: evidence:"), reply
        third = json.loads(replies[2])
        assert third["submitted"] is False and third["fallback"] is True
        assert third["reason"] == "report_checks_failed"
        evidence_errors = {row["subject"] for row in third["errors"] if row["check"] == CHECK_EVIDENCE}
        assert evidence_errors == set(present)
        assert json.loads(replies[3]) == third
        report_store = state.read().payload(REPORT_STORE)
        assert not report_store.get("submitted")
        assert report_store["stop_reason"] == "report_checks_failed"
        checks = state.read().payload(CHECKS_STORE)
        assert [w for w in checks["warnings"] if w.get("check") in STRUCTURAL_CHECKS] == []
        apply_ledger_fallback_report_if_needed(state, stopped_reason="report_checks_failed")
        records = _fallback_records(state.run_dir)
        assert len(records) == 1
        assert records[0]["reason"] == "report checks failed"
        assert {e["subject"] for e in records[0]["errors"] if e["check"] == CHECK_EVIDENCE} == set(present)
        final = state.read().payload(REPORT_STORE)
        assert final["fallback_reason"] == "report checks failed"
        assert len(final["fallback_errors"]) >= 13
    finally:
        discard_reasoning_run_state(state.run_dir)


# --- AC3 / AC5: counting is by call ---------------------------------------------------------


def test_row_without_live_evidence_blocks_twice_then_falls_back(tmp_path: Path):
    state = _case_b_state(tmp_path)
    try:
        present = _present_ids(state)
        with state.write("one_row") as tx:
            evidence = thaw(tx.current(EVIDENCE_STORE))
            for eid in tx.current(LEDGER_STORE)["rows"][present[0]]["evidence_ids"]:
                evidence["items"][eid]["retired"] = True
            tx.replace(EVIDENCE_STORE, evidence)
            report = thaw(tx.current(REPORT_STORE))
            report["sections"]["conclusion"] = {"markdown": " ".join(f"[[{dx}]]" for dx in present)}
            tx.replace(REPORT_STORE, report)
        first, second = (submit_report(state, agent_name="V9") for _ in range(2))
        assert present[0] in first and present[0] in second
        third = json.loads(submit_report(state, agent_name="V9"))
        assert third["fallback"] is True and third["submitted"] is False
        assert json.loads(submit_report(state, agent_name="V9")) == third
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_repeat_counting_ignores_error_text(tmp_path: Path):
    """Three submits, a different diagnosis named in the error each time: still the 3rd call."""
    state, present = _built_state_without_live_evidence(tmp_path)
    try:
        first = submit_report(state, agent_name="V9")
        assert present[0] in first
        # Fix the row named first, so the leading error changes on the next call.
        with state.write("fix_first") as tx:
            evidence = thaw(tx.current(EVIDENCE_STORE))
            eid = tx.current(LEDGER_STORE)["rows"][present[0]]["evidence_ids"][0]
            evidence["items"][eid]["retired"] = False
            tx.replace(EVIDENCE_STORE, evidence)
        second = submit_report(state, agent_name="V9")
        assert present[0] not in second and present[1] in second
        with state.write("fix_second") as tx:
            evidence = thaw(tx.current(EVIDENCE_STORE))
            eid = tx.current(LEDGER_STORE)["rows"][present[1]]["evidence_ids"][0]
            evidence["items"][eid]["retired"] = False
            tx.replace(EVIDENCE_STORE, evidence)
        third = json.loads(submit_report(state, agent_name="V9"))
        assert third["fallback"] is True and third["submitted"] is False
    finally:
        discard_reasoning_run_state(state.run_dir)


# --- AC4: closed lists --------------------------------------------------------------------------


def test_every_check_constant_is_in_exactly_one_set():
    constants = {
        value
        for name, value in vars(checks_module).items()
        if name.startswith("CHECK_") and isinstance(value, str)
    }
    assert constants
    assert STRUCTURAL_CHECKS.isdisjoint(STYLISTIC_CHECKS)
    assert constants == STRUCTURAL_CHECKS | STYLISTIC_CHECKS
    assert {checks_module.CHECK_PRESENT_NAMED, checks_module.CHECK_CONCLUSION_PRESENT} <= STRUCTURAL_CHECKS
    assert CHECK_VALUES in STYLISTIC_CHECKS and CHECK_STANDARD_STATEMENT in STYLISTIC_CHECKS


def test_stylistic_check_still_downgrades_on_third_identical_failure(tmp_path: Path):
    state = _seed_run(tmp_path)
    try:
        issue = checks_module.CheckIssue(CHECK_VALUES, "Error: value: typed 6.59.", field="value")
        outcomes = [
            checks_module.record_check_attempt(state, tool="write_report", issues=[issue])
            for _ in range(IDENTICAL_FAILURE_LIMIT)
        ]
        assert [bool(o.errors) for o in outcomes] == [True, True, False]
        assert checks_module.downgraded_checks_from_store(state.read().payload(CHECKS_STORE)) == [CHECK_VALUES]
        # a stylistic-only submit is not counted toward the structural fallback
        for _ in range(IDENTICAL_FAILURE_LIMIT + 1):
            out = checks_module.record_check_attempt(state, tool="submit_report", issues=[issue])
            assert out.fallback is False
    finally:
        discard_reasoning_run_state(state.run_dir)


# --- turn loop: stop reason and the single fallback -----------------------------------------


def _loop_config() -> dict:
    config = load_package_config()
    config["max_iterations"] = 6
    return config


def _idle_models() -> dict:
    from reasoning.context_tabs import IdleContextTabsModel
    from reasoning.qualifier_eval import IdleQualifierEvalModel
    from reasoning.signal_check import IdleSignalCheckModel

    return {
        "signal_check_llm": IdleSignalCheckModel(),
        "qualifier_eval_llm": IdleQualifierEvalModel(),
        "context_tabs_llm": IdleContextTabsModel(),
    }


def test_turn_loop_stops_on_report_checks_failed_and_writes_one_fallback(tmp_path: Path):
    state = _seed_run(tmp_path)  # Long_QT stays open: a structural issue on every submit
    try:
        lead = ScriptedChatModel(
            responses=[ai_tool_call("submit_report", {}, call_id=f"s{i}") for i in range(1, 6)]
            + [ai_stop("unreachable")]
        )
        result = execute_v5_turn_loop(
            state,
            llm=lead,
            model_name="fake-test-model",
            extra_tools=make_report_tools(state, agent_name="V8"),
            config=_loop_config(),
            **_idle_models(),
        )
        assert result.stopped_reason == "report_checks_failed"
        assert lead.cursor == IDENTICAL_FAILURE_LIMIT
        records = _fallback_records(state.run_dir)
        assert len(records) == 1
        assert records[0]["reason"] == "report checks failed"
        assert any(e["check"] == "open_rows" for e in records[0]["errors"])
        report_store = state.read().payload(REPORT_STORE)
        assert report_store["fallback_reason"] == "report checks failed"
        assert report_store["incomplete"] is True and not report_store["submitted"]
        assert any(e["check"] == "open_rows" for e in report_store["fallback_errors"])
    finally:
        discard_reasoning_run_state(state.run_dir)


# --- AC6: repeated structural write_report runs to the cap -----------------------------


def test_repeated_structural_write_report_runs_to_cap_and_fallback_lists_errors(tmp_path: Path):
    state = _seed_run(tmp_path)
    try:
        bad = {"section": "conclusion", "markdown": "Named but not a candidate [[Not_A_Candidate]]."}
        lead = ScriptedChatModel(
            responses=[ai_tool_call("write_report", bad, call_id=f"w{i}") for i in range(1, 12)]
        )
        config = _loop_config()
        config["max_iterations"] = 5
        config["enforce_lead_turn_cap"] = True
        result = execute_v5_turn_loop(
            state,
            llm=lead,
            model_name="fake-test-model",
            extra_tools=make_report_tools(state, agent_name="V8"),
            config=config,
            **_idle_models(),
        )
        assert result.stopped_reason == "max_iterations"
        assert lead.cursor > IDENTICAL_FAILURE_LIMIT  # blocked every time, never downgraded
        assert state.read().payload(CHECKS_STORE)["warnings"] == []
        records = _fallback_records(state.run_dir)
        assert len(records) == 1 and records[0]["reason"] == "turn cap reached"
        assert any(
            e["check"] == "links" and e["subject"] == "Not_A_Candidate" for e in records[0]["errors"]
        )
    finally:
        discard_reasoning_run_state(state.run_dir)


# --- AC8: one ledger for rerun, wiki and the report ---------------------------------------------


def test_report_case_ledger_is_frozen_case_and_live_ledger(tmp_path: Path):
    state = _case_b_state(tmp_path)
    try:
        frozen_case = load_frozen(state)["case"]
        out = decide(
            state,
            DX,
            "present",
            [{"direction": "supports", "claim": "beat-specific", "refs": [RE_DECIDE_REF]}],
            beats="3-6,8-10",
        )
        new_id = json.loads(out)["evidence_ids"][0]
        case, ledger = report_case_ledger(state)
        assert case == frozen_case
        assert ledger["rows"][DX]["evidence_ids"] == [new_id]
        with state.write("live_case_edit") as tx:
            live = thaw(tx.current(CASE_STORE))
            live["candidates"] = []
            tx.replace(CASE_STORE, live)
        case_after, _ = report_case_ledger(state)
        assert case_after == frozen_case  # the case stays pinned
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_freeze_stores_no_ledger_copy(tmp_path: Path):
    from reasoning.freeze import freeze_values

    state = _seed_run(tmp_path)
    try:
        rows = state.read().payload(LEDGER_STORE)["rows"]
        with state.write("close") as tx:
            ledger = thaw(tx.current(LEDGER_STORE))
            for row in ledger["rows"].values():
                row["status"] = "undetermined"
            tx.replace(LEDGER_STORE, ledger)
        assert rows
        assert json.loads(freeze_values(state)) == {"frozen": True}
        assert "ledger" not in load_frozen(state) or load_frozen(state)["ledger"] is None
        assert "ledger" not in state.read().payload("frozen")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_wiki_pages_read_the_live_ledger_after_freeze(tmp_path: Path):
    from reasoning.wiki_pages import _resolve_case

    state = _case_b_state(tmp_path)
    try:
        decide(
            state,
            DX,
            "present",
            [{"direction": "supports", "claim": "beat-specific", "refs": [RE_DECIDE_REF]}],
            beats="3-6,8-10",
        )
        live_ids = state.read().payload(LEDGER_STORE)["rows"][DX]["evidence_ids"]
        _case, ledger, _overrides = _resolve_case(None, state.run_dir, None)
        assert ledger["rows"][DX]["evidence_ids"] == live_ids
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_live_rerun_restores_the_redecided_live_row(tmp_path: Path):
    from reasoning.live_rerun import apply_live_rerun
    from reasoning.run_scope import save_run_scope
    from tests.reasoning.test_reasoning_workers import CONDUCTION_ID, RHYTHM_ID, _returning_model
    from tests.reasoning.test_sta182_u7 import _seed, _write_ledger

    previous, graph = _seed(tmp_path, "run_a")
    row = {"status": "present", "decided_by": "agent", "evidence_ids": [], "missing_fields": []}
    _write_ledger(previous, {RHYTHM_ID: {**row, "note": "first decision"}, CONDUCTION_ID: {**row, "note": "c"}})
    save_frozen(
        previous,
        {
            "frozen": True,
            "case": previous.read().payload(CASE_STORE),
            "facts": {},
            "overrides": {},
        },
    )
    _write_ledger(previous, {RHYTHM_ID: {**row, "note": "re-decided after the freeze"}})
    current, _g = _seed(tmp_path, "run_b")
    save_run_scope(current.run_dir, {"rerun": True, "previous_run_id": "run_a", "covered_ranges": []})
    try:
        apply_live_rerun(current, previous, llm=_returning_model(CONDUCTION_ID), graph=graph)
        restored = current.read().payload(LEDGER_STORE)["rows"][RHYTHM_ID]
        assert restored["note"] == "re-decided after the freeze"
    finally:
        discard_reasoning_run_state(current.run_dir)
        discard_reasoning_run_state(previous.run_dir)


def test_paired_case_keys_never_change_after_the_freeze(tmp_path: Path):
    """After the freeze nothing the lead runs writes reads, evaluability, candidates or beat_index.

    Not the whole CASE_STORE: qualifier_eval.save_facts writes it after the freeze.
    """
    state = _case_b_state(tmp_path)
    try:
        before = {key: json.dumps(thaw(state.read().payload(CASE_STORE)[key]), sort_keys=True) for key in PAIRED_CASE_KEYS}
        assert all(before.values())
        decide(
            state,
            DX,
            "present",
            [{"direction": "supports", "claim": "beat-specific", "refs": [RE_DECIDE_REF]}],
            beats="3-6,8-10",
        )
        write_report(state, "conclusion", f"[[{DX}]] is present.")
        submit_report(state, agent_name="V9")
        from reasoning.read_tools import make_read_tools

        for tool in make_read_tools(state, deliver_once=True):
            if tool.name in {"read_patient", "read_evaluability"}:
                try:
                    tool.invoke({"fields": []} if tool.name == "read_patient" else {})
                except Exception:
                    pass
        after = {key: json.dumps(thaw(state.read().payload(CASE_STORE)[key]), sort_keys=True) for key in PAIRED_CASE_KEYS}
        assert after == before
    finally:
        discard_reasoning_run_state(state.run_dir)
