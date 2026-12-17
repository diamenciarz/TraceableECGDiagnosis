"""STA-201 / WK7: structured change rows and rule-card correction entry ids."""

from __future__ import annotations

from pathlib import Path

from reasoning.report_wiki import (
    change_block_items,
    correction_entry_ids_for_result,
)
from reasoning.run_overrides import effective_entries
from reasoning.run_state import CASE_STORE, FROZEN_STORE, discard_reasoning_run_state
from reasoning.wiki_pages import build_page
from tests.reasoning.test_signal_check import (
    AMP_RULE,
    QRS_NODE,
    QRS_RULE,
    _qrs_graph,
    _rerun_window,
    _seed_window_run,
)
from tests.reasoning.test_sta193_result_corrections import (
    JOINT_RULE,
    _amp_entry,
    _joint_graph,
    _qrs_entry,
)
from tests.reasoning.test_wiki_pages import _blocks_of, _wiki_graph


def _freeze_overrides(state, overrides: dict) -> None:
    with state.write("freeze") as tx:
        tx.replace(
            FROZEN_STORE,
            {
                "schema_version": 1,
                "frozen": True,
                "pending": [],
                "reeval": {"signal_check": False, "trees": {}},
                "case": state.read().payload(CASE_STORE),
                "ledger": {},
                "overrides": overrides,
                "facts": {},
            },
        )


def _rule_and_fiducial_payload() -> dict:
    return {
        "schema_version": 1,
        "entries": [
            {
                "id": "e1",
                "kind": "rule",
                "rule": QRS_RULE,
                "beats": "all",
                "old": False,
                "value": True,
                "reason": "Rule output rechecked.",
                "by": "signal_check",
            },
            {
                "id": "e2",
                "kind": "fiducial",
                "lead": "V1",
                "beat": 0,
                "fiducial": "R_offsets",
                "old": 440,
                "new": 470,
                "reason": "J point is later.",
                "by": "signal_check",
            },
        ],
        "effects": [
            {
                "entry_ids": ["e1"],
                "changed": [
                    {
                        "node": QRS_RULE,
                        "before": {"satisfied": False},
                        "after": {"satisfied": True},
                    }
                ],
            },
            {
                "entry_ids": ["e2"],
                "changed": [
                    {
                        "node": QRS_NODE,
                        "before": {"values": [80]},
                        "after": {"values": [140], "mean": 140, "n": 1, "unit": "ms"},
                    },
                    {
                        "node": QRS_RULE,
                        "before": {"satisfied": False},
                        "after": {"satisfied": True},
                    },
                ],
            },
        ],
        "summary": "",
        "finished": True,
        "reran": True,
    }


def test_changes_block_lists_rule_and_fiducial_rows():
    graph = _qrs_graph()
    case = {"candidates": [], "reads": {"rules": {}}}
    overrides = _rule_and_fiducial_payload()
    rows = change_block_items(overrides, case=case, graph=graph)
    assert [row["id"] for row in rows] == ["e1", "e2"]
    rule_row = rows[0]
    fiducial_row = rows[1]
    assert rule_row["kind"] == "rule"
    assert rule_row["target"] == QRS_RULE
    assert rule_row["old"] is False
    assert rule_row["new"] is True
    assert rule_row["reason"] == "Rule output rechecked."
    assert QRS_RULE in rule_row["affected"]
    assert rule_row.get("wiki", {}).get("type") == "rule"
    assert fiducial_row["kind"] == "fiducial"
    assert fiducial_row["target"] == "R_offsets"
    assert fiducial_row["old"] == 440
    assert fiducial_row["new"] == 470
    assert fiducial_row["reason"] == "J point is later."
    assert fiducial_row.get("signal", {}).get("type") == "signal"
    assert fiducial_row["signal"].get("lead") == "V1"
    assert fiducial_row["signal"].get("beat") == 0
    assert QRS_RULE in fiducial_row["affected"]


def test_fiducial_with_no_rule_change_still_gets_a_row():
    graph = _qrs_graph()
    overrides = {
        "entries": [
            {
                "id": "e9",
                "kind": "fiducial",
                "lead": "V1",
                "beat": 1,
                "fiducial": "R_onsets",
                "old": 400,
                "new": 405,
                "reason": "Onset is earlier.",
                "by": "signal_check",
            }
        ],
        "effects": [{"entry_ids": ["e9"], "changed": []}],
    }
    rows = change_block_items(overrides, case={}, graph=graph)
    assert [row["id"] for row in rows] == ["e9"]
    assert rows[0]["kind"] == "fiducial"
    assert rows[0]["affected"] == []
    assert correction_entry_ids_for_result(
        QRS_RULE,
        effective_entries(overrides["entries"]),
        effects=overrides["effects"],
        case={},
        graph=graph,
    ) == []


def test_no_run_gives_empty_changes_block():
    page = build_page("section", "changes_during_review", graph=_wiki_graph())
    blocks = _blocks_of(page, "changes")
    assert len(blocks) == 1
    assert blocks[0]["items"] == []


def test_wiki_section_page_has_text_and_structured_rows(tmp_path: Path):
    window = _rerun_window(graph=_qrs_graph())
    state, _viz = _seed_window_run(tmp_path / "wk7-rows", window)
    try:
        _freeze_overrides(state, _rule_and_fiducial_payload())
        page = build_page(
            "section",
            "changes_during_review",
            graph=window.graph,
            run_dir=state.run_dir,
        )
        assert _blocks_of(page, "text")
        rows = _blocks_of(page, "changes")[0]["items"]
        assert [row["id"] for row in rows] == ["e1", "e2"]
        assert {row["kind"] for row in rows} == {"rule", "fiducial"}
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_two_corrections_share_a_rule_entry_id_list():
    graph = _joint_graph()
    entries = [
        {**_qrs_entry(140.0), "id": "e1"},
        {**_amp_entry(2.5), "id": "e2"},
    ]
    effects = [
        {
            "entry_ids": ["e1", "e2"],
            "changed": [
                {
                    "node": JOINT_RULE,
                    "before": {"satisfied": False},
                    "after": {"satisfied": True},
                }
            ],
        }
    ]
    case = {"candidates": [], "reads": {"rules": {}}}
    assert correction_entry_ids_for_result(
        JOINT_RULE, entries, effects=effects, case=case, graph=graph
    ) == ["e1", "e2"]
    assert correction_entry_ids_for_result(
        AMP_RULE, entries, effects=effects, case=case, graph=graph
    ) == []


def test_indirect_fiducial_reaches_the_changed_rule(tmp_path: Path):
    window = _rerun_window(graph=_qrs_graph())
    state, _viz = _seed_window_run(tmp_path / "wk7-badge", window)
    try:
        overrides = {
            "schema_version": 1,
            "entries": [
                {
                    "id": "e2",
                    "kind": "fiducial",
                    "lead": "V1",
                    "beat": 0,
                    "fiducial": "R_offsets",
                    "old": 440,
                    "new": 470,
                    "reason": "J point is later.",
                    "by": "signal_check",
                }
            ],
            "effects": [
                {
                    "entry_ids": ["e2"],
                    "changed": [
                        {
                            "node": QRS_NODE,
                            "before": {"values": [80]},
                            "after": {"values": [140], "mean": 140, "n": 1, "unit": "ms"},
                        },
                        {
                            "node": QRS_RULE,
                            "before": {"satisfied": False},
                            "after": {"satisfied": True},
                        },
                    ],
                }
            ],
            "summary": "",
            "finished": True,
            "reran": True,
        }
        _freeze_overrides(state, overrides)
        page = build_page("rule", QRS_RULE, graph=window.graph, run_dir=state.run_dir)
        result_blocks = _blocks_of(page, "rule_result")
        assert result_blocks
        assert result_blocks[0]["correction_entry_ids"] == ["e2"]
        unchanged = build_page("rule", AMP_RULE, graph=window.graph, run_dir=state.run_dir)
        amp_blocks = _blocks_of(unchanged, "rule_result")
        assert amp_blocks
        assert amp_blocks[0].get("correction_entry_ids") == []
    finally:
        discard_reasoning_run_state(state.run_dir)
