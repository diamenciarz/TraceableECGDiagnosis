"""Dry-run harness with a fake model and a 039c-shaped fixture (STA-126 / E1)."""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.compare_runs import compute_reasoning_run_metrics, format_comparison_table
from reasoning.harness import (
    LONG_QT_ID,
    RBBB_ID,
    STEMI_ID,
    WINDOW_NOT_INTERPRETABLE,
    ScriptedChatModel,
    report_markdown,
    run_dry_v5,
    seed_zero_beat_run,
    zero_beat_039c_fixture,
    zero_beat_idle_script,
    zero_beat_submit_script,
)
from reasoning.preclose import STATUS_ABSENT, STATUS_OPEN, STATUS_UNDETERMINED
from reasoning.report_fallback import report_is_submitted
from reasoning.run_state import (
    CASE_STORE,
    CHECKS_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    discard_reasoning_run_state,
)
from reasoning.turn_loop import load_package_config


def _facts(state) -> list[str]:
    case = state.read().payload(CASE_STORE)
    evaluability = case.get("evaluability") if isinstance(case, dict) else {}
    return list((evaluability or {}).get("case_facts") or [])


def _rows(state) -> dict:
    ledger = state.read().payload(LEDGER_STORE)
    rows = ledger.get("rows") if isinstance(ledger, dict) else {}
    return rows if isinstance(rows, dict) else {}


def test_zero_beat_fixture_has_no_quotes_and_no_beats(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "fixture")
    try:
        case = state.read().payload(CASE_STORE)
        assert case["evaluability"]["analysable_beats"] == 0
        assert case["beat_index"]["count"] == 0
        facts = _facts(state)
        assert any("0 analysable beats" in item for item in facts)
        assert not any("quote" in str(item).lower() for item in facts)
        assert fixture.documents is None
        assert fixture.node_history is None
        assert fixture.labels is None
        rows = _rows(state)
        assert set(rows) == {STEMI_ID, LONG_QT_ID, RBBB_ID}
        assert all(row["status"] != STATUS_ABSENT for row in rows.values())
        assert rows[STEMI_ID]["status"] == STATUS_UNDETERMINED
        assert rows[RBBB_ID]["status"] == STATUS_UNDETERMINED
        assert rows[LONG_QT_ID]["status"] == STATUS_OPEN
        assert "age" in (rows[LONG_QT_ID].get("missing_fields") or [])
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_zero_beat_scripted_submit_no_row_absent_and_window_not_interpretable(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "submit")
    try:
        fake = ScriptedChatModel(responses=zero_beat_submit_script())
        result = run_dry_v5(
            state,
            fake,
            via="package",
            recording_id="uploaded:demo/zero_beat_039c",
            slot_range="all",
        )
        assert result.turns >= 1
        rows = _rows(state)
        assert rows
        assert all(row["status"] != STATUS_ABSENT for row in rows.values())
        assert all(row["status"] != STATUS_OPEN for row in rows.values())
        assert rows[LONG_QT_ID]["status"] == STATUS_UNDETERMINED
        report = state.read().payload(REPORT_STORE)
        assert report_is_submitted(report) is True
        assert report.get("incomplete") is not True
        markdown = report_markdown(state)
        assert WINDOW_NOT_INTERPRETABLE in markdown
        checks = state.read().payload(CHECKS_STORE)
        failures = checks.get("failures") or []
        assert failures, "the rejected [E999] write must land in the checks store"
        last = checks.get("last") or {}
        assert last.get("tool") == "submit_report"
        assert last.get("ok") is True
        metrics = compute_reasoning_run_metrics(state.run_dir)
        assert metrics["unsupported_exclusions"] == 0
        assert metrics["report_ledger_mismatches"] == 0
        assert metrics["check_rejections"] >= 1
        assert metrics["submitted"] is True
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_zero_beat_idle_uses_ledger_fallback(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "fallback")
    try:
        config = load_package_config()
        config["max_iterations"] = 2
        fake = ScriptedChatModel(responses=zero_beat_idle_script())
        result = run_dry_v5(
            state,
            fake,
            via="execute",
            config=config,
            recording_id="uploaded:demo/zero_beat_039c",
        )
        assert result.stopped_reason in {"no_tool_calls", "max_iterations", "completed"}
        rows = _rows(state)
        assert all(row["status"] != STATUS_ABSENT for row in rows.values())
        report = state.read().payload(REPORT_STORE)
        assert report_is_submitted(report) is False
        assert report.get("incomplete") is True
        assert report.get("fallback_reason")
        markdown = report_markdown(state)
        assert WINDOW_NOT_INTERPRETABLE in markdown
        findings = ((report.get("sections") or {}).get("findings") or {}).get("markdown") or ""
        assert "Incomplete report" in findings
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_execute_and_loop_vias_drive_the_same_zero_beat_fixture(tmp_path: Path):
    state, _fixture = seed_zero_beat_run(tmp_path / "loop")
    try:
        config = load_package_config()
        config["max_iterations"] = 4
        fake = ScriptedChatModel(responses=zero_beat_idle_script(thought="loop via"))
        result = run_dry_v5(
            state,
            fake,
            via="loop",
            config=config,
        )
        assert result.turns >= 1
        report = state.read().payload(REPORT_STORE)
        assert report_is_submitted(report) is False
        assert report.get("incomplete") is not True
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_comparison_table_from_two_run_dirs(tmp_path: Path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    state_a, _ = seed_zero_beat_run(left)
    state_b, _ = seed_zero_beat_run(right)
    try:
        run_dry_v5(state_a, ScriptedChatModel(responses=zero_beat_submit_script()), via="package")
        config = load_package_config()
        config["max_iterations"] = 2
        run_dry_v5(
            state_b,
            ScriptedChatModel(responses=zero_beat_idle_script()),
            via="execute",
            config=config,
        )
        metrics = [
            compute_reasoning_run_metrics(state_a.run_dir),
            compute_reasoning_run_metrics(state_b.run_dir),
        ]
        table = format_comparison_table(metrics)
        assert "turns" in table
        assert "unsupported_exclusions" in table
        assert "report_ledger_mismatches" in table
        assert "check_rejections" in table
        assert "wall_time_s" in table
        assert metrics[0]["unsupported_exclusions"] == 0
        assert metrics[1]["unsupported_exclusions"] == 0
        assert metrics[0]["submitted"] is True
        assert metrics[1]["incomplete"] is True
        assert json.dumps(metrics)
    finally:
        discard_reasoning_run_state(state_a.run_dir)
        discard_reasoning_run_state(state_b.run_dir)


def test_fixture_graph_is_synthetic():
    fixture = zero_beat_039c_fixture()
    assert fixture.signal_id.startswith("uploaded:demo/")
    for _node, data in fixture.graph.nodes(data=True):
        assert "quote" not in data
        text = str(data.get("text") or "")
        assert "patient" not in text.lower() or data.get("type") == "Patient"
