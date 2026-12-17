"""STA-163: changed_result from the recorded math diff, not inferred."""

from __future__ import annotations

from pathlib import Path

from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call
from reasoning.qualifier_eval import run_qualifier_eval_phase
from reasoning.report_render import assemble_report_document, render_changes_during_review
from reasoning.run_overrides import load_overrides
from reasoning.run_state import (
    CASE_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    discard_reasoning_run_state,
)
from reasoning.signal_check import run_signal_check_phase
from reasoning.turn_loop import load_package_config
from tests.reasoning.test_qualifier_eval import (
    DX,
    Q_TEXT,
    _add_text,
    _base_graph,
    _case,
    _factory,
    _fired_rule,
    _state,
)
from tests.reasoning.test_signal_check import (
    QRS_NODE,
    QRS_RULE,
    ST_NODE,
    WIDE_QRS_ID,
    _rerun_window,
    _seed_window_run,
)


def _document(state, graph, overrides=None):
    snapshot = state.read()
    return assemble_report_document(
        case=snapshot.payload(CASE_STORE),
        ledger=snapshot.payload(LEDGER_STORE),
        evidence=snapshot.payload(EVIDENCE_STORE),
        report_store=snapshot.payload(REPORT_STORE),
        graph=graph,
        config=load_package_config(),
        overrides=overrides if overrides is not None else load_overrides(state),
        run_dir=state.run_dir,
    )


def _changes(document: dict) -> dict:
    return next(row for row in document["sections"] if row["id"] == "changes_during_review")


def test_fiducial_move_that_flips_a_rule_records_changed_result(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "fiducial", window)
    try:
        fake = ScriptedChatModel(
            responses=[
                ai_tool_call(
                    "move_fiducial",
                    {
                        "lead": "V1",
                        "beat": 0,
                        "fiducial": "R_offsets",
                        "sample": 470,
                        "reason": "R offset sits 30 samples too early; the J point is later.",
                    },
                    call_id="sc-move",
                ),
                ai_tool_call(
                    "finish_signal_check",
                    {"summary": "Moved R offset on V1 beat 0."},
                    call_id="sc-finish",
                ),
                ai_stop("Signal check finished."),
            ]
        )
        payload = run_signal_check_phase(state, llm=fake, graph=window.graph)
        assert payload["effects"]
        step = payload["effects"][0]
        nodes = {str(row.get("node") or "") for row in step.get("changed") or []}
        assert QRS_RULE in nodes or WIDE_QRS_ID in nodes
        document = _document(state, window.graph, payload)
        changes = _changes(document)
        assert changes["items"]
        item = changes["items"][0]
        assert item["kind"] == "fiducial"
        assert item["changed_result"] is True
        feature_ids = [
            str(target.get("id") or "")
            for target in item.get("wiki_targets") or []
            if target.get("type") == "feature"
        ]
        assert QRS_NODE in feature_ids
        assert "V1" not in feature_ids
        assert all(target.get("id") != "V1" for target in item.get("wiki_targets") or [])
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_qualifier_fact_that_flips_diagnosis_status_records_before_after(tmp_path: Path):
    graph = _base_graph()
    _add_text(graph)
    case = _case(graph)
    state = _state(tmp_path / "qualifier", case)
    try:
        run_qualifier_eval_phase(
            state,
            llm=_factory([], applies=False, reason="No habitus mention."),
            graph=graph,
            visualization=[_fired_rule()],
        )
        overrides = load_overrides(state)
        assert overrides["effects"]
        rendered = render_changes_during_review(
            overrides,
            case=state.read().payload(CASE_STORE),
            graph=graph,
        )
        items = list(rendered.get("items") or [])
        item = next(row for row in items if row.get("kind") == "qualifier")
        assert item["changed_result"] is True
        assert item.get("old") != item.get("new")
        assert item.get("old") is not None
        assert item.get("new") is not None
        document = _document(state, graph, overrides)
        _changes(document)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_feature_correction_without_rule_flip_goes_to_fold():
    rendered = render_changes_during_review(
        {
            "entries": [
                {
                    "id": "e1",
                    "kind": "feature",
                    "feature": "st_deviation_j_point",
                    "node": ST_NODE,
                    "lead": "V3",
                    "beats": "all",
                    "old": 0.2,
                    "new": 0.3,
                    "reason": "Rechecked against neighbours.",
                    "by": "signal_check",
                }
            ],
            "effects": [
                {
                    "entry_ids": ["e1"],
                    "changed": [
                        {
                            "node": ST_NODE,
                            "before": {"values": {"0": 0.2}},
                            "after": {"values": {"0": 0.3}},
                        }
                    ],
                }
            ],
        },
        case={"candidates": [{"id": "ST_Elevation"}], "reads": {"rules": {"st_rule": {"formula": f"{ST_NODE} >= 1"}}}},
    )
    assert rendered["items"] == []
    fold = rendered["folds"][0]
    assert fold["id"] == "other_recorded_corrections"
    assert fold["items"][0]["changed_result"] is False


def test_feature_correction_without_rule_flip_on_rerun(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "feature", window)
    try:
        fake = ScriptedChatModel(
            responses=[
                ai_tool_call(
                    "set_feature_value",
                    {
                        "feature": "st_deviation_j_point",
                        "lead": "V3",
                        "beats": "all",
                        "value": 0.3,
                        "reason": "Rechecked against neighbours; still below the cut-off.",
                    },
                    call_id="sc-feat",
                ),
                ai_tool_call(
                    "finish_signal_check",
                    {"summary": "ST in V3 rechecked; still below the cut-off."},
                    call_id="sc-finish",
                ),
                ai_stop("Signal check finished."),
            ]
        )
        payload = run_signal_check_phase(state, llm=fake, graph=window.graph)
        document = _document(state, window.graph, payload)
        changes = _changes(document)
        fold_items = []
        for fold in changes.get("folds") or []:
            fold_items.extend(fold.get("items") or [])
        item = next(row for row in fold_items if row.get("kind") == "feature")
        assert item.get("changed_result") is False
        assert not any(row.get("changed_result") is True for row in changes.get("items") or [])
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_old_run_without_effects_renders_in_fold_without_claim(tmp_path: Path):
    window = _rerun_window()
    state, _viz = _seed_window_run(tmp_path / "old", window)
    try:
        overrides = {
            "entries": [
                {
                    "kind": "fiducial",
                    "lead": "V1",
                    "beat": 0,
                    "fiducial": "R_offsets",
                    "old": 440,
                    "new": 470,
                    "reason": "J point is later.",
                    "by": "signal_check",
                },
                {
                    "kind": "feature",
                    "feature": "st_deviation_j_point",
                    "node": ST_NODE,
                    "lead": "V3",
                    "beats": "all",
                    "old": 0.2,
                    "new": 1.0,
                    "reason": "Rechecked against neighbours.",
                    "by": "signal_check",
                },
            ]
        }
        document = _document(state, window.graph, overrides)
        changes = _changes(document)
        assert changes["items"] == []
        fold = changes["folds"][0]
        assert fold["id"] == "other_recorded_corrections"
        assert fold["items"]
        for item in fold["items"]:
            assert "changed_result" not in item
    finally:
        discard_reasoning_run_state(state.run_dir)
