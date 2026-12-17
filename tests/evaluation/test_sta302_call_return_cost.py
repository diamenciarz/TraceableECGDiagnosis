"""STA-302: job budget sees each paid call's cost when that call returns."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.evaluation_cost import (
    CostLimitReached,
    bind_paid_llm,
    cost_context,
    job_budget,
    load_rows,
    raise_if_spent,
    summarize_rows,
)
from graph_building.cost import (
    EvaluationCostHook,
    RunCostCallback,
    append_cost_row,
    evaluation_cost_hook,
)
from reasoning.harness import ScriptedChatModel

CALL_USD = 0.10


def _provider_row(usd: float = CALL_USD) -> dict[str, Any]:
    return {
        "model": "fake-rs",
        "category": "completion",
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "usd": usd,
        "usd_source": "provider",
        "usd_known": True,
    }


def _llm_end_response(*, cost: float) -> SimpleNamespace:
    token_usage = {
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "cost": cost,
    }
    message = SimpleNamespace(
        tool_calls=[],
        usage_metadata={"input_tokens": 1, "output_tokens": 1},
        response_metadata={"token_usage": token_usage},
    )
    return SimpleNamespace(
        llm_output={"token_usage": token_usage},
        generations=[[SimpleNamespace(message=message)]],
    )


def _scripted(cost: float = CALL_USD, n: int = 12) -> ScriptedChatModel:
    return ScriptedChatModel(
        responses=[
            AIMessage(
                content="ok",
                response_metadata={
                    "token_usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "cost": cost,
                    }
                },
            )
            for _ in range(n)
        ]
    )


def test_budget_sees_each_run_log_cost_when_the_call_returns(tmp_path) -> None:
    """Former cell-end path: costs went to the reasoning run log, then copied later."""
    run_dir = tmp_path / "reason"
    eval_dir = tmp_path / "eval"
    run_dir.mkdir()
    eval_dir.mkdir()
    started_after_limit = 0
    recorded = 0
    with job_budget(0.25, run_path=eval_dir):
        with cost_context(eval_dir, phase="reasoning", cell_key="cell-1"):
            for _ in range(5):
                try:
                    raise_if_spent()
                except CostLimitReached:
                    started_after_limit += 1
                    continue
                append_cost_row(run_dir, _provider_row())
                recorded += 1

    total = summarize_rows(load_rows(eval_dir)).get("usd")
    assert recorded == 3
    assert started_after_limit == 2
    assert total == pytest.approx(0.30)
    assert len(load_rows(eval_dir)) == 3


def test_callback_blocks_the_next_call_once_the_limit_is_reached(tmp_path) -> None:
    run_dir = tmp_path / "reason"
    eval_dir = tmp_path / "eval"
    run_dir.mkdir()
    eval_dir.mkdir()
    callback = RunCostCallback(run_dir, "fake-rs")
    with job_budget(0.15, run_path=eval_dir) as budget:
        with cost_context(eval_dir, phase="reasoning", cell_key="cell-1"):
            callback.on_llm_start({}, [])
            callback.on_llm_end(_llm_end_response(cost=CALL_USD))
            callback.on_llm_start({}, [])
            callback.on_llm_end(_llm_end_response(cost=CALL_USD))
            raised = False
            try:
                callback.on_llm_start({}, [])
            except CostLimitReached:
                raised = True
            peak = budget.peak_in_flight

    assert raised
    assert summarize_rows(load_rows(eval_dir)).get("usd") == pytest.approx(0.20)
    assert peak == 1
    assert budget.in_flight == 0


def test_bound_wrapper_and_run_log_count_each_call_once(tmp_path) -> None:
    run_dir = tmp_path / "reason"
    eval_dir = tmp_path / "eval"
    run_dir.mkdir()
    eval_dir.mkdir()
    model = _scripted()
    callback = RunCostCallback(run_dir, "fake-rs")
    model.callbacks = [callback]
    with job_budget(10, run_path=eval_dir):
        with cost_context(eval_dir, phase="reasoning", cell_key="cell-1"):
            llm = bind_paid_llm(model)
            llm.invoke([HumanMessage(content="one")])
            llm.invoke([HumanMessage(content="two")])
            llm.invoke([HumanMessage(content="three")])

    rows = load_rows(eval_dir)
    assert len(rows) == 3
    assert summarize_rows(rows).get("usd") == pytest.approx(3 * CALL_USD)
    assert model.cursor == 3


def test_graph_building_cost_has_no_app_import() -> None:
    import ast
    from pathlib import Path

    source_path = Path(__file__).resolve().parents[2] / "src" / "graph_building" / "cost.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "app" or alias.name.startswith("app."):
                    imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "app" or node.module.startswith("app."):
                imported.append(node.module)
    assert imported == []


def test_no_hook_leaves_kb_build_cost_path_unchanged(tmp_path) -> None:
    run_dir = tmp_path / "reason"
    eval_dir = tmp_path / "eval"
    run_dir.mkdir()
    eval_dir.mkdir()
    callback = RunCostCallback(run_dir, "fake-rs")
    callback.on_llm_start({}, [])
    callback.on_llm_end(_llm_end_response(cost=CALL_USD))
    append_cost_row(run_dir, _provider_row())
    assert not (eval_dir / "cost.jsonl").exists()
    from graph_building.cost import load_cost_series

    assert len(load_cost_series(run_dir)) == 2


def test_active_hook_mirror_failure_raises(tmp_path) -> None:
    run_dir = tmp_path / "reason"
    run_dir.mkdir()

    def boom(_row: Any, _source_run: Any) -> None:
        raise RuntimeError("mirror failed")

    hook = EvaluationCostHook(begin=lambda: True, end=lambda: None, mirror=boom)
    with evaluation_cost_hook(hook):
        with pytest.raises(RuntimeError, match="mirror failed"):
            append_cost_row(run_dir, _provider_row())


def test_active_hook_begin_failure_raises(tmp_path) -> None:
    run_dir = tmp_path / "reason"
    run_dir.mkdir()
    callback = RunCostCallback(run_dir, "fake-rs")

    def boom() -> bool:
        raise RuntimeError("begin failed")

    hook = EvaluationCostHook(begin=boom, end=lambda: None, mirror=lambda *_args: None)
    with evaluation_cost_hook(hook):
        with pytest.raises(RuntimeError, match="begin failed"):
            callback.on_llm_start({}, [])


