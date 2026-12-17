"""Synthetic run folders for run_metrics (no real run data)."""

from __future__ import annotations

from tests.helpers.step_fixtures import write_builder_cost_rows, write_builder_lead_rows

import json
from pathlib import Path

from graph_building.run_metrics import compute_run_metrics, lead_tool_success, worker_tool_success


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_lead_pairs_by_call_id_and_marks_missing_results(tmp_path: Path) -> None:
    rows = [
        {"kind": "tool_call", "name": "list_files", "turn": 0, "checkpoint_index": 0, "call_id": "c1"},
        {"kind": "tool_result", "name": "list_files", "turn": 0, "checkpoint_index": 0, "call_id": "c1", "body": "ok"},
        {"kind": "tool_call", "name": "ask_sections", "turn": 1, "checkpoint_index": 0, "call_id": "c2"},
        {"kind": "tool_result", "name": "ask_sections", "turn": 1, "checkpoint_index": 0, "call_id": "c2", "body": "Error: bad"},
        {"kind": "tool_call", "name": "save_graph", "turn": 2, "checkpoint_index": 0, "call_id": "c3"},
    ]
    stats = lead_tool_success(rows)
    assert stats.attempts == 3
    assert stats.successes == 1
    assert stats.by_tool["list_files"] == [True]
    assert stats.by_tool["ask_sections"] == [False]
    assert stats.by_tool["save_graph"] == [False]


def test_lead_pairs_legacy_turn_and_name_fifo(tmp_path: Path) -> None:
    rows = [
        {"kind": "tool_call", "name": "feedback", "turn": 0, "checkpoint_index": 0},
        {"kind": "tool_call", "name": "feedback", "turn": 0, "checkpoint_index": 0},
        {"kind": "tool_result", "name": "feedback", "turn": 0, "checkpoint_index": 0, "body": "saved"},
        {"kind": "tool_result", "name": "feedback", "turn": 0, "checkpoint_index": 0, "body": "Error: nope"},
    ]
    stats = lead_tool_success(rows)
    assert stats.attempts == 2
    assert stats.successes == 1


def test_worker_submit_finding_verdicts(tmp_path: Path) -> None:
    events = [
        {"event": "tool_call", "worker_id": "worker-001", "tool": "submit_finding", "turn": 0, "checkpoint_index": 0},
        {"event": "tool", "worker_id": "worker-001", "tool": "submit_finding", "turn": 0, "checkpoint_index": 0, "verdict": "accepted"},
        {"event": "tool_call", "worker_id": "worker-001", "tool": "submit_finding", "turn": 1, "checkpoint_index": 0},
        {"event": "tool", "worker_id": "worker-001", "tool": "submit_finding", "turn": 1, "checkpoint_index": 0, "verdict": "code_reject"},
        {"event": "tool_call", "worker_id": "worker-001", "tool": "finalize", "turn": 2, "checkpoint_index": 0},
        {"event": "tool", "worker_id": "worker-001", "tool": "finalize", "turn": 2, "checkpoint_index": 0, "result_summary": "done"},
    ]
    stats = worker_tool_success(events)
    assert stats.attempts == 3
    assert stats.successes == 2


def test_compute_run_metrics_fixture(tmp_path: Path) -> None:
    run = tmp_path / "run_fixture"
    run.mkdir()
    write_builder_lead_rows(
        run,
        [
            {
                "kind": "tool_call",
                "name": "ask_sections",
                "turn": 0,
                "checkpoint_index": 0,
                "body": {"requests": [{"section_id": "Book/V1/1", "questions": ["q"]}]},
            },
            {
                "kind": "tool_result",
                "name": "ask_sections",
                "turn": 0,
                "checkpoint_index": 0,
                "body": "queued",
            },
            {
                "kind": "tool_call",
                "name": "finish_section",
                "turn": 1,
                "checkpoint_index": 0,
                "body": {"section_id": "Book/V1/2"},
            },
            {
                "kind": "tool_result",
                "name": "finish_section",
                "turn": 1,
                "checkpoint_index": 0,
                "body": "Finished Book/V1/2",
            },
        ],
    )
    _write_jsonl(
        run / "workers.jsonl",
        [
            {
                "event": "queued",
                "worker_id": "worker-001",
                "section_id": "Book/V1/1",
                "turn": 0,
                "checkpoint_index": 0,
            },
            {
                "event": "tool_call",
                "worker_id": "worker-001",
                "tool": "submit_finding",
                "turn": 0,
                "checkpoint_index": 0,
            },
            {
                "event": "tool",
                "worker_id": "worker-001",
                "tool": "submit_finding",
                "turn": 0,
                "checkpoint_index": 0,
                "verdict": "accepted",
            },
        ],
    )
    write_builder_cost_rows(
        run,
        [
            {
                "role": "builder",
                "prompt_tokens": 100,
                "cached_tokens": 40,
                "usd": 0.01,
                "turn": 0,
                "checkpoint_index": 0,
            },
            {
                "role": "worker",
                "prompt_tokens": 50,
                "cached_tokens": 0,
                "usd": 0.005,
                "turn": 0,
                "checkpoint_index": 0,
            },
        ],
    )
    (run / "section_ledger.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sections": {
                    "Book/V1/1": {"status": "in_progress", "revisit_count": 0, "visits": []},
                    "Book/V1/2": {
                        "status": "done",
                        "revisit_count": 1,
                        "visits": [{"kind": "revisit", "visit_id": "v1"}],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (run / "eval_scope.json").write_text(
        json.dumps({"allowed_section_ids": ["Book/V1/1"]}),
        encoding="utf-8",
    )
    (run / "run_log.jsonl").write_text(
        json.dumps(
            {
                "event": "skill_loaded",
                "skill": "default_build",
                "turn": 0,
                "call_id": "c-skill",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    metrics = compute_run_metrics(run)
    assert metrics["lead_first_try"]["successes"] == 2
    assert metrics["worker_first_try"]["successes"] == 1
    assert metrics["sections"]["touched_count"] == 2
    assert metrics["sections"]["done"] == 1
    assert metrics["sections"]["revisits"] == 1
    assert metrics["scope"]["available"] is True
    assert metrics["scope"]["outside_section_touches"] == 1
    assert metrics["skill_loaded"][0]["skill"] == "default_build"
    assert metrics["cost"]["total_usd"] == 0.015
    assert metrics["cost"]["cache_share_overall"] == round(40 / 150, 4)
    assert metrics["closed_sections_per_usd"] == round(1 / 0.015, 4)
