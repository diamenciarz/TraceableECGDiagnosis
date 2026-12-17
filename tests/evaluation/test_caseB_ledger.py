"""Case B item 2: one job ledger, one row per paid call, keyed by ``call_id``.

Real ``job_budget`` / ``bind_paid_llm`` / ``RunCostCallback`` / ``WorkerPool`` /
``worker_wait`` fan-out thread. Only the provider is faked (a scripted chat model
that returns usage with a cost, and an ``httpx`` mock transport for the 429).
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

from agent_harness.errors import WorkerErrorPolicy
from agent_harness.worker_pool import WorkerPool
from app.evaluation_cost import (
    CostLimitReached,
    bind_paid_llm,
    cost_context,
    job_budget,
    load_rows,
    summarize_rows,
)
from ecgpipeline import step_records
from ecgpipeline.llm_resilience import ResilientChatOpenAI
from graph_building.cost import RunCostCallback
from reasoning.worker_wait import join_open_workers, start_open_workers_background
from tests.helpers.ledger_reconcile import reconcile

CALL_USD = 0.10
NO_PRICES: dict[str, Any] = {}


class PaidChat(BaseChatModel):
    """Scripted chat model: every call answers with usage and a fixed cost."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    usd: float = CALL_USD
    on_call: Any = None

    @property
    def _llm_type(self) -> str:
        return "scripted-paid"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        del stop, run_manager, kwargs
        if self.on_call is not None:
            self.on_call(str(messages[-1].content))
        usage = {"prompt_tokens": 3, "completion_tokens": 2, "cost": self.usd}
        message = AIMessage(content="ok", response_metadata={"token_usage": usage})
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": usage},
        )


def _call(llm: Any, text: str = "paid") -> None:
    llm.invoke([HumanMessage(content=text)])


def _ledger_rows(job_dir: Path) -> list[dict[str, Any]]:
    return [row for row in load_rows(job_dir) if row.get("kind") != "retry"]


def _callback_llm(job_dir: Path, name: str, **fields: Any) -> Any:
    work = job_dir / "work" / name
    work.mkdir(parents=True, exist_ok=True)
    callback = RunCostCallback(work, "scripted-paid")
    return bind_paid_llm(PaidChat(callbacks=[callback], **fields))


# --- 2b: one row per call, keyed by call_id ---------------------------------


def test_parallel_calls_one_row_each(tmp_path: Path) -> None:
    """Forced race: both calls take the same row-count snapshot, A's row lands first.

    On master ``_close_paid_result`` skipped B's row because the shared line
    count had moved (``if _row_count(captured) == before``).
    """
    barrier = threading.Barrier(2, timeout=10)
    a_done = threading.Event()

    def on_call(text: str) -> None:
        barrier.wait()
        if text == "B":
            assert a_done.wait(timeout=10)

    with job_budget(None, run_path=tmp_path, prices=NO_PRICES, unlimited=True) as budget:
        with cost_context(tmp_path, phase="reasoning"):
            llm = bind_paid_llm(PaidChat(on_call=on_call))
            errors: list[BaseException] = []

            def run(text: str) -> None:
                try:
                    _call(llm, text)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
                finally:
                    if text == "A":
                        a_done.set()

            import contextvars

            threads = [
                threading.Thread(target=contextvars.copy_context().run, args=(run, text))
                for text in ("A", "B")
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=20)
    assert not errors, errors
    rows = _ledger_rows(tmp_path)
    assert len(rows) == 2
    ids = [row["call_id"] for row in rows]
    assert len(set(ids)) == 2 and all(len(item) == 32 for item in ids)
    assert budget.duplicates_dropped == 0
    assert abs(summarize_rows(rows)["usd"] - 2 * CALL_USD) < 1e-9


def test_callback_is_the_one_writer_and_ledger_reconciles(tmp_path: Path) -> None:
    """With ``RunCostCallback`` bound the row is written once, by the callback."""
    barrier = threading.Barrier(2, timeout=10)
    with job_budget(None, run_path=tmp_path, prices=NO_PRICES, unlimited=True) as budget:
        with cost_context(tmp_path, phase="reasoning"):
            llm_a = _callback_llm(tmp_path, "a", on_call=lambda _t: barrier.wait())
            llm_b = _callback_llm(tmp_path, "b", on_call=lambda _t: barrier.wait())
            import contextvars

            threads = [
                threading.Thread(target=contextvars.copy_context().run, args=(_call, llm))
                for llm in (llm_a, llm_b)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=20)
    assert len(_ledger_rows(tmp_path)) == 2
    assert budget.duplicates_dropped == 0
    result = reconcile(tmp_path, [tmp_path / "work"])
    assert result.clean, result.report()
    assert result.ledger_calls == result.work_calls == 2


def test_forty_calls_on_a_real_pool_write_forty_rows(tmp_path: Path) -> None:
    with job_budget(None, run_path=tmp_path, prices=NO_PRICES, unlimited=True) as budget:
        with cost_context(tmp_path, phase="reasoning"):
            llm = _callback_llm(tmp_path, "pool")
            with WorkerPool(start_width=16, max_width=16) as pool:
                futures = [pool.submit(_call, llm, f"job-{index}") for index in range(40)]
                for future in futures:
                    future.result(timeout=30)
    rows = _ledger_rows(tmp_path)
    assert len(rows) == 40
    assert len({row["call_id"] for row in rows}) == 40
    assert budget.duplicates_dropped == 0
    assert abs(summarize_rows(rows)["usd"] - 40 * CALL_USD) < 1e-6


# --- 2c: the fan-out thread keeps the job context ---------------------------


def test_fanout_thread_writes_ledger_row(tmp_path: Path) -> None:
    """A paid call inside the real ``worker_wait`` fan-out thread reaches the job ledger.

    The model is built inside the thread, as a tree worker does. On master that
    thread started with an empty context: no budget, no sink, no cost hook, so
    no ledger row.
    """
    run_dir = tmp_path / "reasoning"
    run_dir.mkdir()
    ctx = SimpleNamespace(state=SimpleNamespace(run_dir=run_dir))

    def fan_out(_ctx: Any) -> None:
        _call(_callback_llm(tmp_path, "tree"))

    with job_budget(None, run_path=tmp_path, prices=NO_PRICES, unlimited=True):
        with cost_context(tmp_path, phase="reasoning"):
            start_open_workers_background(ctx, fan_out)
            join_open_workers(run_dir)
    rows = _ledger_rows(tmp_path)
    assert len(rows) == 1, rows
    assert reconcile(tmp_path, [tmp_path / "work"]).clean


# --- 2d: retries get rows ---------------------------------------------------


def _openai_ok() -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "openai/gpt-test",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.05},
    }


def test_retry_rows(tmp_path: Path) -> None:
    """429 with ``Retry-After: 2`` once, then success: one retry row, one cost row."""
    sent = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        sent["n"] += 1
        if sent["n"] == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "2"},
                json={"error": {"message": "rate limited", "code": 429}},
            )
        return httpx.Response(200, json=_openai_ok())

    sleeps: list[float] = []
    policy = WorkerErrorPolicy(sleep=sleeps.append)
    work = tmp_path / "work" / "retry"
    work.mkdir(parents=True)
    prices = {
        "fetched_at": "2026-12-02T00:00:00+00:00",
        "openai/gpt-test": {"p_in": 0.0, "p_out": 0.0, "max_completion_tokens": 64},
    }
    llm = ResilientChatOpenAI(
        model="openai/gpt-test",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
        callbacks=[RunCostCallback(work, "openai/gpt-test")],
    )
    policy.bind(llm)
    with job_budget(1.0, run_path=tmp_path, prices=prices):
        with cost_context(tmp_path, phase="reasoning"):
            bound = bind_paid_llm(llm)
            _call(bound)

    assert sent["n"] == 2
    assert sleeps == [2.0]
    rows = load_rows(tmp_path)
    retries = [row for row in rows if row.get("kind") == "retry"]
    assert len(retries) == 1, rows
    retry = retries[0]
    assert retry["status_code"] == 429
    assert retry["reason"] == "http_429"
    assert retry["retry_after_s"] == 2.0
    assert retry["attempt"] == 1
    assert retry["usd"] == 0 and retry["call_id"]
    cost_rows = [row for row in rows if row.get("category") == "completion"]
    assert len(cost_rows) == 1, rows
    assert retry["call_id"] == cost_rows[0]["call_id"]


# --- the cap holds on the complete total ------------------------------------


def test_limit_enforced_on_complete_total(tmp_path: Path) -> None:
    total_calls = 40
    limit = 0.6 * total_calls * CALL_USD
    width = 16
    refused = 0
    lock = threading.Lock()

    def one(llm: Any, index: int) -> None:
        nonlocal refused
        try:
            _call(llm, f"job-{index}")
        except CostLimitReached:
            with lock:
                refused += 1

    with job_budget(limit, run_path=tmp_path, prices=NO_PRICES) as budget:
        with cost_context(tmp_path, phase="reasoning"):
            llm = _callback_llm(tmp_path, "limit")
            with WorkerPool(start_width=width, max_width=width) as pool:
                futures = [pool.submit(one, llm, index) for index in range(total_calls)]
                for future in futures:
                    future.result(timeout=30)
    spent = summarize_rows(_ledger_rows(tmp_path))["usd"]
    # At most one call per pool slot is between its admission check and its row
    # when the limit is crossed; those are the only ones that may overshoot.
    assert refused > 0
    assert spent >= limit - 1e-9
    assert spent <= limit + width * CALL_USD + 1e-9
    assert len(_ledger_rows(tmp_path)) == total_calls - refused
    assert budget.duplicates_dropped == 0


# --- reconcile over a real reasoning run ------------------------------------


def test_ledger_reconciles_with_work_dirs(tmp_path: Path, monkeypatch) -> None:
    """Real reasoning run, 3 scripted tree workers behind ``RunCostCallback``."""
    from reasoning.harness import ScriptedChatModel, ai_stop, ai_tool_call, run_dry_v5
    from reasoning.run_state import discard_reasoning_run_state
    from tests.reasoning.test_sta360_wait_for_workers import _DX
    from tests.reasoning.test_sta370_worker_stall import (
        ReportLead,
        _patch_open_workers,
        _seed_three,
        _v7_config,
    )

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    state, graph = _seed_three(tmp_path / "run")

    def factory(item: str):
        diagnosis = str(item)
        return ScriptedChatModel(
            callbacks=[RunCostCallback(state.run_dir, "scripted-fake")],
            responses=[
                ai_tool_call(
                    "return_result",
                    {
                        "verdict": "undetermined",
                        "reasoning": f"{diagnosis} stays open because age is missing.",
                        "concerns": [],
                        "report_snippet": f"{diagnosis} is undetermined.",
                    },
                    call_id=f"ret-{diagnosis}",
                ),
                ai_stop("done"),
            ]
        )

    lead = ReportLead(responses=[AIMessage(content="unused")])
    _patch_open_workers(monkeypatch, factory)
    try:
        with job_budget(None, run_path=job_dir, prices=NO_PRICES, unlimited=True) as budget:
            with cost_context(job_dir, phase="reasoning"):
                run_dry_v5(
                    state,
                    lead,
                    via="execute",
                    agent_name="V8",
                    config=_v7_config(),
                    graph=graph,
                    recording_id="uploaded:demo/caseB-ledger",
                )
        rows = _ledger_rows(job_dir)
        workers = {row.get("agent_id") for row in step_records.cost_rows(state.run_dir)}
        state_dir = state.run_dir
        result = reconcile(job_dir, [state.run_dir])
    finally:
        discard_reasoning_run_state(state.run_dir)
    assert len(_DX) == 3
    assert rows, "the run wrote no ledger rows"
    assert result.work_calls >= len(_DX), result.report()
    # The run's own calls are model_call rows of its step records (item 8: no per-run cost.jsonl).
    tree_rows = [row for row in step_records.cost_rows(state_dir) if str(row.get("agent_id") or "").startswith("tree:")]
    assert len(tree_rows) >= len(_DX)
    assert all(row.get("call_id") for row in tree_rows), tree_rows
    assert result.missing == [], result.report()
    assert result.extra == [], result.report()
    assert result.duplicates == [], result.report()
    assert budget.duplicates_dropped == 0
    assert any(str(item or "").startswith("tree:") for item in workers), workers
