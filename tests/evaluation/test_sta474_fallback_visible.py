"""STA-474: a fallback report is visible in the per-test result and the run totals."""

from __future__ import annotations

from pathlib import Path

from app.evaluation_service import _totals, _v5_result_payload, check_result
from graph_building.run_state import thaw
from reasoning.harness import ScriptedChatModel, ai_tool_call
from reasoning.report_tools import make_report_tools
from reasoning.run_package import execute_v5_turn_loop
from reasoning.run_state import LEDGER_STORE, discard_reasoning_run_state
from reasoning.turn_loop import load_package_config
from tests.reasoning.test_sta474_post_freeze_decide import _idle_models
from tests.reasoning.test_turn_loop import _seed_run


def _run(tmp_path: Path, responses) -> Path:
    state = _seed_run(tmp_path)
    try:
        config = load_package_config()
        config["max_iterations"] = 6
        execute_v5_turn_loop(
            state,
            llm=ScriptedChatModel(responses=responses),
            model_name="fake-test-model",
            extra_tools=make_report_tools(state, agent_name="V8"),
            config=config,
            **_idle_models(),
        )
        state.persist(label="test")
        return state.run_dir
    finally:
        discard_reasoning_run_state(state.run_dir)


def _scored(run_dir: Path) -> dict:
    payload = _v5_result_payload(run_dir)
    return check_result({"diagnoses": ["Long_QT"]}, payload, mode="reasoning")


def _totals_for(scored: dict) -> dict:
    row = {"public": {"set": "tune", "free": {"verdict": "pass"}, "reasoning": scored}}
    return _totals([row], 0.0)


def test_fallback_run_is_visible_in_result_and_totals(tmp_path: Path):
    run_dir = _run(tmp_path, [ai_tool_call("submit_report", {}, call_id=f"s{i}") for i in range(1, 5)])
    scored = _scored(run_dir)
    assert scored["report_outcome"] == "fallback"
    assert scored["fallback_reason"] == "report checks failed"
    assert scored["report_downgraded_checks"] == []
    totals = _totals_for(scored)
    assert totals["report_fallback_count"] == 1
    assert totals["report_fallback_rate"] == 1.0


def test_submitted_run_shows_submitted_and_zero_fallbacks(tmp_path: Path):
    state = _seed_run(tmp_path)
    try:
        # Close the only row (undetermined needs no evidence) so submit passes.
        with state.write("close_rows") as tx:
            ledger = thaw(tx.current(LEDGER_STORE))
            for row in ledger["rows"].values():
                row["status"] = "undetermined"
            tx.replace(LEDGER_STORE, ledger)
        config = load_package_config()
        config["max_iterations"] = 6
        from reasoning.report_tools import write_report

        assert "Error" not in write_report(state, "conclusion", "No diagnosis could be concluded.")
        lead = ScriptedChatModel(responses=[ai_tool_call("submit_report", {}, call_id="s1")])
        execute_v5_turn_loop(
            state,
            llm=lead,
            model_name="fake-test-model",
            extra_tools=make_report_tools(state, agent_name="V8"),
            config=config,
            **_idle_models(),
        )
        state.persist(label="test")
        scored = _scored(state.run_dir)
    finally:
        discard_reasoning_run_state(state.run_dir)
    assert scored["report_outcome"] == "submitted"
    assert "fallback_reason" not in scored
    assert scored["report_downgraded_checks"] == []
    totals = _totals_for(scored)
    assert totals["report_fallback_count"] == 0
    assert totals["report_fallback_rate"] == 0.0
