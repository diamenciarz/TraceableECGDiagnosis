"""live-update-fixes: no false reopen on a 0-diff update, empty freezes are not baselines."""

from __future__ import annotations

from pathlib import Path

from reasoning.freeze import save_frozen
from reasoning.preclose import STATUS_OPEN
from reasoning.run_scope import load_changes_since_last_run, save_run_scope
from reasoning.run_state import (
    CASE_STORE,
    LEDGER_STORE,
    ReasoningRunState,
    discard_reasoning_run_state,
)
from tests.reasoning.test_reasoning_workers import _linked_visualization
from tests.reasoning.test_sta182_u7 import _seed, _write_ledger


def _decided_previous(tmp_path: Path):
    previous, graph = _seed(tmp_path, "run_a")
    rows = {
        str(c["id"]): {"status": "absent", "decided_by": "agent", "evidence_ids": [], "missing_fields": [], "note": "prior"}
        for c in previous.read().payload(CASE_STORE).get("candidates") or []
    }
    _write_ledger(previous, rows)
    save_frozen(
        previous,
        {"frozen": True, "case": previous.read().payload(CASE_STORE), "facts": {}, "overrides": {}},
    )
    previous.persist(label="test")
    return previous, graph, rows


def _stale_copy(previous: ReasoningRunState) -> ReasoningRunState:
    """A registry peek that never saw the completed freeze: blank stores, same run folder."""
    return ReasoningRunState(previous.run_dir)


def _open_ids(state) -> list[str]:
    rows = (state.read().payload(LEDGER_STORE) or {}).get("rows") or {}
    return sorted(k for k, v in rows.items() if str((v or {}).get("status") or STATUS_OPEN) == STATUS_OPEN)


def test_zero_diff_update_reopens_no_tree_even_from_a_stale_previous(tmp_path, monkeypatch):
    import reasoning.live_rerun as live

    previous, graph, _rows = _decided_previous(tmp_path)
    current, _ = _seed(tmp_path, "run_b", visualization=_linked_visualization())
    save_run_scope(current.run_dir, {"rerun": True, "previous_run_id": "run_a", "covered_ranges": []})
    started: list[str] = []
    monkeypatch.setattr(live, "run_worker", lambda state, dx, **kw: started.append(dx))
    try:
        changes = live.apply_live_rerun(current, _stale_copy(previous), llm=object(), graph=graph)
        assert changes["diagnoses"] == [] and changes["nodes"] == []
        assert started == []
        assert _open_ids(current) == []
        assert load_changes_since_last_run(current.run_dir)["diagnoses"] == []
    finally:
        discard_reasoning_run_state(previous.run_dir)
        discard_reasoning_run_state(current.run_dir)


def test_empty_first_freeze_is_not_the_baseline_the_completed_freeze_is(tmp_path):
    from reasoning.live_rerun import usable_previous

    previous, _graph, _rows = _decided_previous(tmp_path)
    stale = _stale_copy(previous)
    try:
        state, frozen, case = usable_previous(stale)
        assert frozen["case"] is not None and frozen["frozen"]
        assert case and case.get("candidates")
        assert state is not stale
    finally:
        discard_reasoning_run_state(previous.run_dir)


def test_no_populated_baseline_reopens_nothing_on_the_empty_comparison(tmp_path, monkeypatch):
    import reasoning.live_rerun as live

    empty = ReasoningRunState(tmp_path / "ghost")
    current, graph = _seed(tmp_path, "run_b")
    started: list[str] = []
    monkeypatch.setattr(live, "run_worker", lambda state, dx, **kw: started.append(dx))
    try:
        changes = live.apply_live_rerun(current, empty, llm=object(), graph=graph, previous_run_id="s/V3")
        assert changes["diagnoses"] == [] and started == []
        assert changes["previous_run_id"] == "s/V3"
    finally:
        discard_reasoning_run_state(current.run_dir)


def test_stale_previous_with_one_real_flip_reopens_only_that_tree(tmp_path, monkeypatch):
    import reasoning.live_rerun as live

    previous, graph, _rows = _decided_previous(tmp_path)
    flipped = _linked_visualization()
    for row in flipped:
        if row.get("rule_name") == "cond_rule":
            row["value"] = [True] * 3
            row["satisfied"] = True
            for trace in row.get("triggered_symptoms") or []:
                trace["value"] = [160.0] * 3
    current, _ = _seed(tmp_path, "run_b", visualization=flipped)
    save_run_scope(current.run_dir, {"rerun": True, "previous_run_id": "run_a", "covered_ranges": []})
    started: list[str] = []
    monkeypatch.setattr(live, "run_worker", lambda state, dx, **kw: started.append(dx))
    try:
        changes = live.apply_live_rerun(current, _stale_copy(previous), llm=object(), graph=graph)
        assert 0 < len(changes["diagnoses"]) < 6  # six candidates in the fixture
        assert sorted(started) == sorted(changes["diagnoses"])
        assert _open_ids(current) == sorted(changes["diagnoses"])
    finally:
        discard_reasoning_run_state(previous.run_dir)
        discard_reasoning_run_state(current.run_dir)


def test_untouched_open_rows_are_closed_touched_ones_stay_open(tmp_path):
    from reasoning.live_rerun import _close_untouched_rows

    previous, _graph, rows = _decided_previous(tmp_path)
    current, _ = _seed(tmp_path, "run_b")
    ids = sorted(rows)
    opened = {i: {"status": STATUS_OPEN, "decided_by": None, "evidence_ids": [], "missing_fields": [], "note": ""} for i in ids}
    _write_ledger(current, opened)
    try:
        _close_untouched_rows(current, previous, [ids[0]])
        assert _open_ids(current) == [ids[0]]
        restored = (current.read().payload(LEDGER_STORE)["rows"])[ids[1]]
        assert restored["status"] == "absent" and restored["note"] == "prior"
    finally:
        discard_reasoning_run_state(previous.run_dir)
        discard_reasoning_run_state(current.run_dir)
