"""STA-182 / U7: live rerun from frozen decisions; only touched trees reopen."""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.changes_tool import changes_since_last_run, make_changes_since_last_run_tool
from reasoning.freeze import save_frozen
from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, run_dry_v5
from reasoning.live_rerun import apply_live_rerun
from reasoning.preclose import STATUS_PRESENT
from reasoning.run_scope import clip_points_to_scope, save_run_scope
from reasoning.run_state import CASE_STORE, LEDGER_STORE, discard_reasoning_run_state
from reasoning.seed import seed_reasoning_run
from reasoning.turn_loop import load_package_config
from reasoning.worker_log import load_worker_index
from tests.reasoning.test_reasoning_workers import (
    CONDUCTION_ID,
    RHYTHM_ID,
    _beats,
    _linked_graph,
    _linked_visualization,
    _returning_model,
    _tree_wid,
)


def _seed(tmp_path: Path, name: str, visualization=None):
    run_dir = tmp_path / name
    graph = _linked_graph()
    state = seed_reasoning_run(
        run_dir,
        graph=graph,
        visualization=visualization or _linked_visualization(),
        beats=_beats(),
        labels={"patient_values": {"age": 60}},
        signal_id="uploaded:demo/workers",
        slot_range="all",
        config=load_package_config(),
        persist=True,
    )
    return state, graph


def _write_ledger(state, rows: dict) -> None:
    with state.write("test_ledger") as tx:
        ledger = tx.current(LEDGER_STORE)
        if not isinstance(ledger, dict):
            ledger = {"schema_version": 1, "rows": {}}
        stored = dict(ledger.get("rows") or {})
        stored.update(rows)
        ledger["rows"] = stored
        tx.replace(LEDGER_STORE, ledger)


def test_clip_points_to_click_time_scope():
    class Point:
        def __init__(self, r_peak: int) -> None:
            self.r_peak = r_peak

    kept = clip_points_to_scope([Point(5), Point(25), {"r_peak": 40}], [(0, 10), (30, 50)])
    assert [getattr(item, "r_peak", item.get("r_peak") if isinstance(item, dict) else None) for item in kept] == [5, 40]
    assert clip_points_to_scope([Point(5)], None)[0].r_peak == 5
    assert clip_points_to_scope([Point(5)], [])[0].r_peak == 5


def test_rerun_reopens_only_touched_trees(tmp_path: Path):
    previous, graph = _seed(tmp_path, "run_a")
    rhythm_reason = "Rhythm frozen from the first run."
    _write_ledger(
        previous,
        {
            RHYTHM_ID: {
                "status": STATUS_PRESENT,
                "decided_by": "agent",
                "evidence_ids": [],
                "missing_fields": [],
                "note": rhythm_reason,
            },
            CONDUCTION_ID: {
                "status": STATUS_PRESENT,
                "decided_by": "agent",
                "evidence_ids": [],
                "missing_fields": [],
                "note": "Conduction frozen from the first run.",
            },
        },
    )
    save_frozen(
        previous,
        {
            "frozen": True,
            "case": previous.read().payload(CASE_STORE),
            "ledger": previous.read().payload(LEDGER_STORE),
            "facts": {},
            "overrides": {},
        },
    )
    changed_viz = _linked_visualization()
    for row in changed_viz:
        if row.get("rule_name") == "cond_rule":
            row["value"] = [True] * 3
            row["satisfied"] = True
            for trace in row.get("triggered_symptoms") or []:
                trace["value"] = [160.0] * 3
    current, _graph = _seed(tmp_path, "run_b", visualization=changed_viz)
    save_run_scope(current.run_dir, {"rerun": True, "previous_run_id": "run_a", "covered_ranges": []})
    try:
        changes = apply_live_rerun(
            current,
            previous,
            llm=_returning_model(CONDUCTION_ID),
            graph=graph,
        )
        assert CONDUCTION_ID in changes["diagnoses"]
        assert RHYTHM_ID not in changes["diagnoses"]
        ledger = current.read().payload(LEDGER_STORE)
        rows = ledger.get("rows") or {}
        assert (rows.get(RHYTHM_ID) or {}).get("note") == rhythm_reason
        assert (rows.get(RHYTHM_ID) or {}).get("status") == STATUS_PRESENT
        index = load_worker_index(current.run_dir)
        worker_ids = {str(row.get("id") or "") for row in (index.get("workers") or []) if isinstance(row, dict)}
        assert _tree_wid(CONDUCTION_ID) in worker_ids
        assert _tree_wid(RHYTHM_ID) not in worker_ids
        assert RHYTHM_ID not in worker_ids
        payload = json.loads(changes_since_last_run(current))
        assert payload["diagnoses"] == changes["diagnoses"]
        assert payload["nodes"]
        tool = make_changes_since_last_run_tool(current)
        assert "{}" in (tool.description or "")
        listed = json.loads(tool.invoke({}))
        assert listed["diagnoses"] == changes["diagnoses"]

        fake = ScriptedChatModel(
            responses=[
                ai_tool_call("changes_since_last_run", {}, call_id="chg"),
                ai_stop("Noted."),
            ]
        )
        run_dry_v5(
            current,
            fake,
            via="loop",
            graph=graph,
            recording_id="uploaded:demo/workers",
            graph_label="graph",
            slot_range="all",
        )
        assert "changes_since_last_run" in (fake.captured_tool_names or [])
        human = ""
        if fake.captured_messages:
            for message in fake.captured_messages[0]:
                if type(message).__name__ == "HumanMessage" or getattr(message, "type", "") == "human":
                    human = str(getattr(message, "content", "") or "")
                    break
        assert "Changes since the previous run" in human
    finally:
        discard_reasoning_run_state(previous.run_dir)
        discard_reasoning_run_state(current.run_dir)
