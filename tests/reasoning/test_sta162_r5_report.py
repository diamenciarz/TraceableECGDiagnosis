"""STA-162 / R5 follow-up: wiki_targets on every item; changes section ordering."""

from __future__ import annotations

from pathlib import Path

from reasoning.harness import beats_window_fixture, seed_zero_beat_run
from reasoning.report_render import assemble_report_document, render_changes_during_review
from reasoning.report_wiki import validate_report_item_wiki_targets
from reasoning.run_overrides import blank_overrides
from reasoning.run_state import (
    CASE_STORE,
    EVIDENCE_STORE,
    FROZEN_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    discard_reasoning_run_state,
)
from reasoning.turn_loop import load_package_config
from graph_building.run_state import thaw


def test_two_feature_table_widget_lists_both_features(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "multi", fixture=beats_window_fixture())
    try:
        snapshot = state.read()
        with state.write("sections") as tx:
            report = thaw(tx.current(REPORT_STORE))
            report.setdefault("sections", {})["conclusion"] = {
                "markdown": "Intervals {{table features=qrs_duration,pr_interval beats=0,1}}.",
            }
            tx.replace(REPORT_STORE, report)
        case = snapshot.payload(CASE_STORE)
        document = assemble_report_document(
            case=case,
            ledger=snapshot.payload(LEDGER_STORE),
            evidence=snapshot.payload(EVIDENCE_STORE),
            report_store=state.read().payload(REPORT_STORE),
            graph=fixture.graph,
            config=load_package_config(),
            overrides={"entries": []},
            run_dir=state.run_dir,
        )
        findings = next(row for row in document["sections"] if row["id"] == "conclusion")
        widget = findings["widgets"][0]
        ids = [item["id"] for item in widget.get("wiki_targets") or [] if item.get("type") == "feature"]
        assert "qrs_duration" in ids
        assert "pr_interval" in ids
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_rendered_fixture_items_have_resolvable_wiki_targets(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "wiki162", fixture=beats_window_fixture())
    try:
        snapshot = state.read()
        evidence = thaw(snapshot.payload(EVIDENCE_STORE))
        items = evidence.setdefault("items", {})
        items["E1"] = {
            "claim": "demo",
            "refs": ["rule:stemi_rule", "feature:ST_deviation_J_point_lead_V3"],
            "resolved": {},
        }
        with state.write("sections") as tx:
            report = thaw(tx.current(REPORT_STORE))
            report.setdefault("sections", {})["findings"] = {
                "markdown": "QRS {{gauge feature=qrs_duration lead=V1}} [[STEMI]] [E1].",
            }
            report["sections"]["conclusion"] = {"markdown": "[[STEMI]]."}
            tx.replace(REPORT_STORE, report)
        case = snapshot.payload(CASE_STORE)
        overrides = blank_overrides()
        overrides["entries"] = [
            {
                "kind": "rule",
                "rule": "stemi_rule",
                "beats": "all",
                "old": True,
                "value": False,
                "reason": "Paced beats; ST-T not readable.",
                "by": "STEMI",
            },
            {
                "kind": "feature",
                "feature": "st_deviation_j_point",
                "node": "ST_deviation_J_point_lead_V3",
                "lead": "V3",
                "beats": "all",
                "old": 0.2,
                "new": 0.2,
                "reason": "Re-checked; value unchanged.",
                "by": "signal_check",
            },
        ]
        document = assemble_report_document(
            case=case,
            ledger=snapshot.payload(LEDGER_STORE),
            evidence=evidence,
            report_store=state.read().payload(REPORT_STORE),
            graph=fixture.graph,
            config=load_package_config(),
            overrides=overrides,
            run_dir=state.run_dir,
        )
        errors = validate_report_item_wiki_targets(
            document,
            case=case,
            evidence=evidence,
            graph=fixture.graph,
        )
        assert errors == []
        trace = None
        for section in document["sections"]:
            if section.get("id") != "conclusion":
                continue
            for fold in section.get("folds") or []:
                for nested in fold.get("folds") or []:
                    if nested.get("id", "").endswith("_trace"):
                        trace = nested
        assert trace is not None
        assert any(item.get("type") == "rule" for item in trace.get("wiki_targets") or [])
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_changes_section_orders_by_result_impact():
    case = {"candidates": [{"id": "STEMI"}], "reads": {"rules": {"stemi_rule": {"formula": "st >= 1"}}}}
    flipped = render_changes_during_review(
        {
            "entries": [
                {
                    "id": "e1",
                    "kind": "feature",
                    "feature": "st_deviation_j_point",
                    "lead": "V3",
                    "beats": "all",
                    "old": 0.2,
                    "new": 0.2,
                    "reason": "No numeric change.",
                    "by": "signal_check",
                },
                {
                    "id": "e2",
                    "kind": "rule",
                    "rule": "stemi_rule",
                    "beats": "all",
                    "old": True,
                    "value": False,
                    "reason": "Paced beats.",
                    "by": "STEMI",
                },
            ],
            "effects": [
                {"entry_ids": ["e1"], "changed": []},
                {
                    "entry_ids": ["e2"],
                    "changed": [
                        {
                            "node": "stemi_rule",
                            "before": {"satisfied": True},
                            "after": {"satisfied": False},
                        }
                    ],
                },
            ],
        },
        case=case,
    )
    assert "stemi_rule" in flipped["body"]
    assert flipped["items"][0]["changed_result"] is True
    assert flipped["folds"][0]["id"] == "other_recorded_corrections"
    other_items = flipped["folds"][0]["items"]
    assert other_items[0]["changed_result"] is False
    assert "0.2" in flipped["folds"][0]["body"]
