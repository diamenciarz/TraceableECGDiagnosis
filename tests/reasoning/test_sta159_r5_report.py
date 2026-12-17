"""STA-159 / R5: report from frozen values, layout, snippets, wiki targets."""

from __future__ import annotations

from pathlib import Path

import pytest

import reasoning.report_render as report_render
from reasoning.harness import beats_window_fixture, seed_zero_beat_run
from reasoning.report_render import (
    REPORT_LAYOUT,
    assemble_report_document,
    render_changes_during_review,
)
from reasoning.report_tools import view_report
from reasoning.report_wiki import validate_document_wiki_targets
from graph_building.run_state import thaw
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
from tests.reasoning.test_read_tools import _graph


def _loads(text: str) -> dict:
    assert not text.startswith("Error:"), text
    import json

    return json.loads(text)


def _section_ids(document: dict) -> list[str]:
    return [row.get("id") for row in document.get("sections") or [] if isinstance(row, dict)]


def test_frozen_fixture_renders_with_changes_section(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "frozen", fixture=beats_window_fixture())
    try:
        overrides = blank_overrides()
        overrides["entries"] = [
            {
                "kind": "feature",
                "feature": "st_deviation_j_point",
                "node": "ST_deviation_J_point_lead_V3",
                "lead": "V3",
                "beats": "all",
                "old": 0.2,
                "new": 1.0,
                "reason": "Rechecked against neighbours.",
                "by": "signal_check",
            }
        ]
        with state.write("freeze") as tx:
            frozen = {
                "schema_version": 1,
                "frozen": True,
                "pending": [],
                "reeval": {"signal_check": False, "trees": {}},
                "case": tx.current(CASE_STORE),
                "ledger": tx.current(LEDGER_STORE),
                "overrides": overrides,
                "facts": {},
            }
            tx.replace(FROZEN_STORE, frozen)
        snapshot = state.read()
        document = assemble_report_document(
            case=snapshot.payload(CASE_STORE),
            ledger=snapshot.payload(LEDGER_STORE),
            evidence=snapshot.payload(EVIDENCE_STORE),
            report_store=snapshot.payload(REPORT_STORE),
            graph=fixture.graph,
            config=load_package_config(),
            overrides=frozen["overrides"],
            run_dir=state.run_dir,
        )
        changes = next(row for row in document["sections"] if row["id"] == "changes_during_review")
        body = str(changes.get("body") or "")
        fold_text = " ".join(str(fold.get("body") or "") for fold in changes.get("folds") or [])
        shown = body + " " + fold_text
        assert "0.2" in shown and "1.0" in shown
        assert "Rechecked against neighbours" in shown
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_report_layout_reorders_in_one_place(monkeypatch, tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "layout", fixture=beats_window_fixture())
    try:
        shuffled = (
            ("header_note", "Header note"),
            ("changes_during_review", "Changes made during review"),
            ("technical_quality", "Technical quality"),
            ("findings", "Findings"),
            ("conclusion", "Conclusion"),
            ("within_normal_limits", "Within normal limits"),
            ("measurements", "Measurements"),
            ("not_assessed", "Not assessed"),
            ("considered_excluded", "Considered and excluded"),
        )
        monkeypatch.setattr(report_render, "REPORT_LAYOUT", shuffled)
        snapshot = state.read()
        with state.write("findings") as tx:
            report = thaw(tx.current(REPORT_STORE))
            report.setdefault("sections", {})["findings"] = {"markdown": "ST elevation."}
            tx.replace(REPORT_STORE, report)
        document = assemble_report_document(
            case=snapshot.payload(CASE_STORE),
            ledger=snapshot.payload(LEDGER_STORE),
            evidence=snapshot.payload(EVIDENCE_STORE),
            report_store=state.read().payload(REPORT_STORE),
            graph=fixture.graph,
            config=load_package_config(),
            overrides={"entries": []},
            run_dir=state.run_dir,
        )
        ids = _section_ids(document)
        assert ids.index("changes_during_review") < ids.index("technical_quality")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_wiki_targets_resolve_on_rendered_fixture(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "wiki", fixture=beats_window_fixture())
    try:
        snapshot = state.read()
        with state.write("sections") as tx:
            report = thaw(tx.current(REPORT_STORE))
            # Findings is code-derived (STA-475); the model-written Conclusion carries the widget.
            report.setdefault("sections", {})["conclusion"] = {
                "markdown": "QRS {{gauge feature=qrs_duration lead=V1}} [[STEMI]] [E1].",
            }
            tx.replace(REPORT_STORE, report)
        case = snapshot.payload(CASE_STORE)
        evidence = thaw(snapshot.payload(EVIDENCE_STORE))
        items = evidence.setdefault("items", {})
        items["E1"] = {"claim": "demo", "resolved": {}}
        document = assemble_report_document(
            case=case,
            ledger=snapshot.payload(LEDGER_STORE),
            evidence=evidence,
            report_store=state.read().payload(REPORT_STORE),
            graph=fixture.graph,
            config=load_package_config(),
            overrides={"entries": []},
            run_dir=state.run_dir,
        )
        errors = validate_document_wiki_targets(
            document,
            case=case,
            evidence=evidence,
            graph=fixture.graph,
        )
        assert errors == []
        findings = next(row for row in document["sections"] if row["id"] == "conclusion")
        assert findings["wiki"]["id"] == "conclusion"
        widget_wiki = findings["widgets"][0]["wiki"]
        assert widget_wiki["type"] == "feature"
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_view_report_includes_changes_section(tmp_path: Path):
    state, fixture = seed_zero_beat_run(tmp_path / "view", fixture=beats_window_fixture())
    try:
        payload = _loads(view_report(state, graph=fixture.graph, config=load_package_config()))
        assert any(item.get("id") == "changes_during_review" for item in payload["sections"])
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_render_changes_lists_rule_override():
    body = render_changes_during_review(
        {
            "entries": [
                {
                    "id": "e1",
                    "kind": "rule",
                    "rule": "stemi_rule",
                    "beats": "all",
                    "old": True,
                    "value": False,
                    "reason": "Paced beats; ST-T not readable.",
                    "by": "STEMI",
                }
            ],
            "effects": [
                {
                    "entry_ids": ["e1"],
                    "changed": [
                        {
                            "node": "stemi_rule",
                            "before": {"satisfied": True},
                            "after": {"satisfied": False},
                        }
                    ],
                }
            ],
        }
    )
    text = str(body["body"])
    assert "stemi_rule" in text
    assert "Paced beats" in text
    assert "True" in text or "true" in text
