"""STA-328: cost_usd-only cost.jsonl rows must match legacy usd reads everywhere."""

from __future__ import annotations

from tests.helpers.step_fixtures import write_builder_cost_rows

import json
from pathlib import Path

import pytest

from app.evaluation_cost import JobBudget, budget_blocks, load_rows, summarize_rows
from ecgpipeline.llm_cost import with_provider_usd
from graph_building.cost import CostLimitReached, load_cost_series
from graph_building.workers import attach_worker_costs
from run_records.money import row_cost_usd, sum_row_cost_usd


def _legacy_row(usd: float, *, agent_id: str = "worker-1") -> dict:
    return {
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "usd": usd,
        "usd_source": "provider",
        "agent_id": agent_id,
        "checkpoint_index": 0,
        "turn": 0,
        "role": "worker",
        "parent_id": "V5",
    }


def _modern_row(usd: float, *, agent_id: str = "worker-1") -> dict:
    row = _legacy_row(usd, agent_id=agent_id)
    row.pop("usd")
    row["cost_usd"] = usd
    return row


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_evaluation_budget_spent_matches_legacy_and_modern(tmp_path: Path) -> None:
    legacy_dir = tmp_path / "legacy"
    modern_dir = tmp_path / "modern"
    _write_rows(legacy_dir / "cost.jsonl", [_legacy_row(0.12), _legacy_row(0.08)])
    _write_rows(modern_dir / "cost.jsonl", [_modern_row(0.12), _modern_row(0.08)])

    legacy_spent = summarize_rows(load_rows(legacy_dir))
    modern_spent = summarize_rows(load_rows(modern_dir))
    assert legacy_spent["usd"] == pytest.approx(0.20)
    assert modern_spent == legacy_spent
    assert budget_blocks(legacy_spent, 0.25) is False
    assert budget_blocks(modern_spent, 0.25) is False
    assert budget_blocks(modern_spent, 0.19) is True


def test_evaluation_budget_guard_blocks_when_cost_usd_rows_exceed_limit(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    row = {}
    with_provider_usd(row, 0.10)
    _write_rows(eval_dir / "cost.jsonl", [row])
    budget = JobBudget(0.09, run_path=eval_dir)
    with pytest.raises(CostLimitReached):
        budget.begin_call()


def test_load_cost_series_totals_match_legacy_and_modern(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy"
    modern = tmp_path / "modern"
    write_builder_cost_rows(legacy, [_legacy_row(0.11), _legacy_row(0.04, agent_id="worker-2")])
    write_builder_cost_rows(modern, [_modern_row(0.11), _modern_row(0.04, agent_id="worker-2")])

    legacy_rows = load_cost_series(legacy)
    modern_rows = load_cost_series(modern)
    assert sum_row_cost_usd(legacy_rows) == pytest.approx(0.15)
    assert sum_row_cost_usd(modern_rows) == pytest.approx(0.15)
    assert [row.get("usd") for row in modern_rows] == [row.get("usd") for row in legacy_rows]
    assert [row_cost_usd(row) for row in modern_rows] == [row_cost_usd(row) for row in legacy_rows]


def test_reasoning_run_budget_blocks_on_cost_usd_rows(tmp_path: Path) -> None:
    from app.evaluation_cost import reasoning_run_budget, raise_if_spent

    run_dir = tmp_path / "run"
    _write_rows(run_dir / "cost.jsonl", [_modern_row(2.5)])
    with reasoning_run_budget(run_dir):
        with pytest.raises(CostLimitReached):
            raise_if_spent()


def test_cost_breakdown_total_matches_legacy_and_modern(tmp_path: Path) -> None:
    from graph_building.cost import cost_breakdowns

    write_builder_cost_rows(tmp_path / "legacy", [_legacy_row(0.2)])
    write_builder_cost_rows(tmp_path / "modern", [_modern_row(0.2)])
    legacy = cost_breakdowns(load_cost_series(tmp_path / "legacy"))
    modern = cost_breakdowns(load_cost_series(tmp_path / "modern"))
    assert legacy["total_usd"] == pytest.approx(0.2)
    assert modern["total_usd"] == legacy["total_usd"]


def test_worker_cost_attachment_matches_legacy_and_modern(tmp_path: Path) -> None:
    workers = [{"id": "worker-1", "prompt_tokens": 0, "completion_tokens": 0}]
    write_builder_cost_rows(tmp_path / "legacy", [_legacy_row(0.03)])
    write_builder_cost_rows(tmp_path / "modern", [_modern_row(0.03)])
    legacy_rows = load_cost_series(tmp_path / "legacy")
    modern_rows = load_cost_series(tmp_path / "modern")

    legacy_workers = attach_worker_costs([dict(w) for w in workers], legacy_rows)
    modern_workers = attach_worker_costs([dict(w) for w in workers], modern_rows)
    assert legacy_workers[0]["usd"] == pytest.approx(0.03)
    assert modern_workers[0]["usd"] == legacy_workers[0]["usd"]


def test_reasoning_run_cost_api_payload_matches_legacy_and_modern(tmp_path: Path) -> None:
    from app.reasoning_service import _cost_for_run

    def _lead_row(usd: float) -> dict:
        return {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "usd": usd,
            "usd_source": "provider",
            "checkpoint_index": 0,
            "turn": 0,
        }

    def _lead_modern(usd: float) -> dict:
        row = _lead_row(usd)
        row.pop("usd")
        row["cost_usd"] = usd
        return row

    legacy_dir = tmp_path / "legacy"
    modern_dir = tmp_path / "modern"
    from tests.helpers.step_fixtures import write_cost_rows

    write_cost_rows(legacy_dir, [_lead_row(0.2)])
    write_cost_rows(modern_dir, [_lead_modern(0.2)])

    history = {"checkpoints": []}
    legacy = _cost_for_run(legacy_dir, history)
    modern = _cost_for_run(modern_dir, history)
    assert legacy["total_usd"] == pytest.approx(0.2)
    assert modern["total_usd"] == legacy["total_usd"]
    assert len(legacy["points"]) == 1
    assert legacy["points"][0].get("usd") == pytest.approx(0.2)
    assert modern["points"][0].get("usd") == legacy["points"][0].get("usd")


def test_subagents_payload_worker_usd_matches_legacy_and_modern(tmp_path: Path) -> None:
    from graph_building.workers import subagents_payload

    for label in ("legacy", "modern"):
        run_dir = tmp_path / label
        run_dir.mkdir()
        (run_dir / "workers.jsonl").write_text(
            json.dumps(
                {
                    "event": "started",
                    "worker_id": "worker-1",
                    "checkpoint_index": 0,
                    "turn": 0,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
    write_builder_cost_rows(tmp_path / "legacy", [_legacy_row(0.04)])
    write_builder_cost_rows(tmp_path / "modern", [_modern_row(0.04)])

    legacy_rows = load_cost_series(tmp_path / "legacy")
    modern_rows = load_cost_series(tmp_path / "modern")
    legacy_payload = subagents_payload(tmp_path / "legacy", legacy_rows)
    modern_payload = subagents_payload(tmp_path / "modern", modern_rows)
    assert legacy_payload["workers"][0]["usd"] == pytest.approx(0.04)
    assert modern_payload["workers"][0]["usd"] == legacy_payload["workers"][0]["usd"]
