"""STA-339: V7 cost rows/events tag worker_kind; readers fall back from role."""

from __future__ import annotations

from graph_building.cost import RunCostCallback

from dataclasses import fields
from pathlib import Path

from ecgpipeline.step_records import cost_rows
from reasoning.harness import (
    LONG_QT_ID,
    ScriptedChatModel,
    ai_stop,
    ai_tool_call,
    seed_zero_beat_run,
)
from reasoning.run_state import discard_reasoning_run_state
from reasoning.turn_loop import load_package_config
from reasoning.workers import TREE_SPEC, run_worker
from run_records.money import cost_row_role


def _tree_script():
    return [
        ai_tool_call(
            "return_result",
            {
                "verdict": "undetermined",
                "reasoning": "Long_QT stays open because age is missing.",
                "concerns": [],
                "report_snippet": "QT cannot be settled on this window.",
            },
            call_id="ret-Long_QT",
        ),
        ai_stop("Returned."),
    ]


def _read_cost(run_dir: Path) -> list[dict]:
    return cost_rows(run_dir)


def test_cost_row_role_matches_reader_precedence() -> None:
    assert cost_row_role({"worker_kind": "tree", "role": "worker"}) == "tree"
    assert cost_row_role({"worker_kind": "qualifier_eval"}) == "qualifier_eval"
    assert cost_row_role({"role": "lead"}) == "lead"


def test_worker_kind_only_row_groups_by_actor() -> None:
    rows = [
        {
            "worker_kind": "tree",
            "parent_id": "V7",
            "prompt_tokens": 120,
            "completion_tokens": 10,
            "cost_usd": 0.01,
        },
        {
            "role": "worker",
            "parent_id": "V6",
            "prompt_tokens": 80,
            "completion_tokens": 5,
            "cost_usd": 0.02,
        },
    ]
    buckets: dict[str, list[int]] = {}
    for row in rows:
        key = cost_row_role(row) or "unknown"
        buckets.setdefault(key, []).append(int(row["prompt_tokens"]))
    assert buckets["tree"] == [120]
    assert buckets["worker"] == [80]


def test_v7_tree_cost_rows_use_worker_kind_not_role(tmp_path: Path) -> None:
    state, fixture = seed_zero_beat_run(tmp_path / "v7", config=load_package_config("V8"))
    try:
        llm = ScriptedChatModel(responses=_tree_script())
        # Booked like a real model: by the per-call writer at call end (STA-469).
        llm.callbacks = [RunCostCallback(state.run_dir, "scripted-fake", step_ledger=True)]
        run_worker(
            state,
            LONG_QT_ID,
            llm=llm,
            graph=fixture.graph,
            agent_name="V8",
            config=load_package_config("V8"),
        )
        worker_rows = [
            row
            for row in _read_cost(state.run_dir)
            if str(row.get("agent_id") or "").startswith("tree:")
        ]
        assert worker_rows, "expected at least one tree worker cost row"
        for row in worker_rows:
            assert row.get("worker_kind") == "tree"
            assert "role" not in row
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_v8_started_payload_folded_into_task_message() -> None:
    assert TREE_SPEC.task_message.started_payload is not None
    assert {item.name for item in fields(TREE_SPEC)} == {
        "name",
        "prompt",
        "skills",
        "tools",
        "output",
        "task_message",
        "include_shared_case",
        "before_resume",
        "after_resume",
    }
