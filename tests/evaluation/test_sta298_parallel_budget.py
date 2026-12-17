"""STA-298: cost bound with parallel workers is one call per worker in flight."""

from __future__ import annotations

import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.evaluation_cost import (
    CostLimitReached,
    JobBudget,
    bind_paid_llm,
    cost_context,
    emit_usage,
    job_budget,
    load_rows,
    summarize_rows,
)

CALL_USD = 0.10
N_WORKERS = 4


class CountingLLM:
    """Fixed-cost stub. Optional barrier holds every invoke until N workers arrive."""

    def __init__(self, usd: float, *, barrier: threading.Barrier | None = None) -> None:
        self.usd = usd
        self.barrier = barrier
        self.calls = 0
        self._lock = threading.Lock()

    def invoke(self, _messages: Any) -> AIMessage:
        with self._lock:
            self.calls += 1
        if self.barrier is not None:
            self.barrier.wait(timeout=5)
        return AIMessage(
            content="ok",
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "cost": self.usd,
                }
            },
        )


def _submit(pool: ThreadPoolExecutor, fn: Any) -> Any:
    ctx = contextvars.copy_context()
    return pool.submit(ctx.run, fn)


def _invoke(llm: Any) -> None:
    llm.invoke([HumanMessage(content="paid")])


def test_parallel_workers_overshoot_at_most_n_times_largest_call(tmp_path) -> None:
    largest = CALL_USD
    limit = CALL_USD
    barrier = threading.Barrier(N_WORKERS)
    inner = CountingLLM(largest, barrier=barrier)
    started_after_limit = 0

    with job_budget(limit, run_path=tmp_path) as budget:
        with cost_context(tmp_path, phase="reasoning"):
            llm = bind_paid_llm(inner)
            with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
                futs = [_submit(pool, lambda: _invoke(llm)) for _ in range(N_WORKERS)]
                for fut in futs:
                    fut.result(timeout=5)

            def extra() -> None:
                nonlocal started_after_limit
                try:
                    _invoke(llm)
                    started_after_limit += 1
                except CostLimitReached:
                    pass

            with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
                extras = [_submit(pool, extra) for _ in range(N_WORKERS)]
                for fut in extras:
                    fut.result(timeout=5)

            peak = budget.peak_in_flight

    total = summarize_rows(load_rows(tmp_path)).get("usd") or 0.0
    assert inner.calls == N_WORKERS
    assert started_after_limit == 0
    assert total >= limit
    assert total - limit <= N_WORKERS * largest + 1e-9
    assert peak == N_WORKERS
    assert budget.in_flight == 0


def test_sequential_calls_overshoot_at_most_one_call(tmp_path) -> None:
    inner = CountingLLM(CALL_USD)
    limit = 0.15
    with job_budget(limit, run_path=tmp_path) as budget:
        with cost_context(tmp_path, phase="rules"):
            llm = bind_paid_llm(inner)
            _invoke(llm)
            _invoke(llm)
            raised = False
            try:
                _invoke(llm)
            except CostLimitReached:
                raised = True
            peak = budget.peak_in_flight

    assert raised
    assert inner.calls == 2
    total = summarize_rows(load_rows(tmp_path)).get("usd") or 0.0
    assert total >= limit
    assert total - limit <= CALL_USD + 1e-9
    assert peak == 1


def test_remaining_is_zero_when_spend_is_unknown(tmp_path) -> None:
    (tmp_path / "cost.jsonl").write_text(
        '{"phase":"reasoning","usd_known":false,"usd_source":"missing"}\n',
        encoding="utf-8",
    )
    budget = JobBudget(1.0, run_path=tmp_path)
    spent = budget.spent()
    assert spent["usd_known"] is False
    assert spent["usd"] is None
    assert spent["calls"] == 1
    assert budget.remaining() == 0.0
    assert budget.blocks() is True


def test_remaining_is_zero_when_spend_meets_the_limit(tmp_path) -> None:
    with cost_context(tmp_path, phase="reasoning"):
        emit_usage(usd=1.5, model="m", prompt_tokens=1, completion_tokens=1, run_path=tmp_path)
    budget = JobBudget(1.0, run_path=tmp_path)
    spent = budget.spent()
    assert spent["usd_known"] is True
    assert spent["usd"] == pytest.approx(1.5)
    assert spent["calls"] == 1
    assert budget.remaining() == 0.0
    assert budget.blocks() is True
