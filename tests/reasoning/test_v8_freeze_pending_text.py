"""RL4: a refused freeze says what clears each pending item.

The measured lead called ``freeze_values`` 24 times and got the same pending
list each time, with nothing telling it what to do about it. Only the text of
the result changes: the pending set is exactly what ``pending_items`` returns.
"""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.freeze import (
    freeze_values,
    mark_signal_check_pending,
    mark_tree_reeval,
    pending_items,
    reeval_pending,
)
from reasoning.lead_tools import worker_status
from reasoning.run_state import discard_reasoning_run_state
from reasoning.worker_log import record_worker_event
from tests.reasoning.test_tree_overrides import _seed_override_run


def _pending(result: str) -> list[dict]:
    payload = json.loads(result)
    assert payload["frozen"] is False
    return payload["pending"]


def test_pending_tree_says_wait_for_workers_starts_the_re_run(tmp_path: Path) -> None:
    state, window = _seed_override_run(tmp_path / "tree")
    try:
        record_worker_event(state.run_dir, "tree:Alpha", "started", {"diagnosis": "Alpha"})
        record_worker_event(state.run_dir, "tree:Alpha", "result", {"verdict": "present"})
        mark_tree_reeval(state, ["Alpha"])

        items = _pending(freeze_values(state))

        (row,) = [item for item in items if item["kind"] == "tree"]
        assert row["id"] == "Alpha"
        assert "tree Alpha was marked for re-evaluation" in row["clears"]
        assert "wait_for_workers starts the re-run" in row["clears"]
        # The pending set itself is unchanged.
        assert [(i["kind"], i["id"]) for i in items] == [
            (i["kind"], i["id"]) for i in reeval_pending(state)
        ]
        # worker_status lists the same pending items with the same text.
        listed = json.loads(worker_status(state, window.graph))["pending"]
        assert listed == items
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_pending_signal_check_says_what_returns_it(tmp_path: Path) -> None:
    state, _window = _seed_override_run(tmp_path / "signal")
    try:
        mark_signal_check_pending(state, True)

        items = _pending(freeze_values(state))

        (row,) = [item for item in items if item["kind"] == "signal_check"]
        assert "signal check was resumed" in row["clears"]
        assert "wait_for_workers returns it" in row["clears"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_open_row_says_to_decide_it(tmp_path: Path) -> None:
    state, _window = _seed_override_run(tmp_path / "open")
    try:
        pending = pending_items(state)
        undecided = [item for item in pending if item["kind"] == "undecided"]
        assert undecided, "the seeded run must have an open row"

        items = _pending(freeze_values(state))

        rows = [item for item in items if item["kind"] == "undecided"]
        assert [r["id"] for r in rows] == [u["id"] for u in undecided]
        for row in rows:
            assert f"row {row['id']} is still open" in row["clears"]
            assert "decide it" in row["clears"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_every_pending_item_has_a_clears_line(tmp_path: Path) -> None:
    state, _window = _seed_override_run(tmp_path / "all")
    try:
        mark_signal_check_pending(state, True)
        record_worker_event(state.run_dir, "tree:Alpha", "started", {"diagnosis": "Alpha"})
        record_worker_event(state.run_dir, "tree:Alpha", "result", {"verdict": "present"})
        mark_tree_reeval(state, ["Alpha"])

        for item in _pending(freeze_values(state)):
            assert item["clears"].strip(), item
    finally:
        discard_reasoning_run_state(state.run_dir)
