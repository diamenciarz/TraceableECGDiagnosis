"""STA-469: one provider call is one ledger row (AC1-AC4).

Real producer path: the evaluation budget and cost sink the job installs
(``job_budget`` + ``cost_context``), ``bind_paid_llm`` on the model, and the real
workers (signal check through ``LeadWorker``, a tree worker kind, the condition judge,
the lead's ``RunCostCallback``). Only the provider call is scripted.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Sequence

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import ConfigDict

from app.evaluation_cost import bind_paid_llm, cost_context, job_budget, load_rows
from ecgpipeline import step_records
from graph_building.cost import RunCostCallback
from reasoning.harness import ai_stop, ai_tool_call, seed_zero_beat_run
from reasoning.lead_worker import STATUS_FINISHED, LeadWorker, WorkerKind, WorkerOutcome
from reasoning.run_state import discard_reasoning_run_state
from reasoning.signal_check import SIGNAL_CHECK_KIND
from run_records.context import bound_agent

PRICES = {"fetched_at": "2026-12-02T00:00:00+00:00"}
USD = 0.0123


class Scripted(BaseChatModel):
    """The provider: serves ``responses`` in order, every call with distinct usage."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    responses: list[Any]
    cursor: int = 0
    lock: Any = None

    @property
    def _llm_type(self) -> str:
        return "scripted-469"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        del stop, run_manager, kwargs
        with self.lock:
            index = min(self.cursor, len(self.responses) - 1)
            self.cursor += 1
        message = self.responses[index]
        n = index + 1
        usage = {
            "prompt_tokens": 1000 + n,
            "completion_tokens": 10 + n,
            "cost": USD,
            "prompt_tokens_details": {"cached_tokens": 100 * n + 5, "cache_write_tokens": 7 * n},
        }
        message = message.model_copy(update={"response_metadata": {"token_usage": usage}})
        return ChatResult(generations=[ChatGeneration(message=message)], llm_output={"token_usage": usage})

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "Scripted":
        del tools, kwargs
        return self

    def with_config(self, config=None, **kwargs):
        del config, kwargs
        return self


def _scripted(messages: list[Any]) -> Scripted:
    return Scripted(responses=messages, lock=threading.Lock())


def _layout(tmp_path: Path) -> tuple[Path, Path]:
    """``<attempt>`` holds the job ledger; the reasoning run lives in ``<attempt>/work``."""
    attempt = tmp_path / "attempt"
    (attempt / "work").mkdir(parents=True)
    return attempt, attempt / "work" / "reasoning"


def _ledger(attempt: Path) -> list[dict[str, Any]]:
    return [row for row in load_rows(attempt) if row.get("kind") != "retry"]


def _step_calls(attempt: Path, step_id: str) -> list[dict[str, Any]]:
    return [
        item
        for item in step_records.load_records(attempt / "work" / "reasoning", step_id)
        if item.get("kind") == "model_call"
    ]


def _expected_usage(n: int) -> dict[str, int]:
    return {
        "prompt_tokens": 1000 + n,
        "completion_tokens": 10 + n,
        "cached_tokens": 100 * n + 5,
        "cache_write_tokens": 7 * n,
    }


def _assert_ledger_usage(rows: list[dict[str, Any]], agent_id: str | None = None) -> None:
    """Every row carries the cache fields and the agent id from the scripted provider usage."""
    by_prompt = {row["prompt_tokens"]: row for row in rows}
    for n in range(1, len(rows) + 1):
        row = by_prompt[1000 + n]
        want = _expected_usage(n)
        assert row.get("cached_tokens") == want["cached_tokens"], row
        assert row.get("cache_write_tokens") == want["cache_write_tokens"], row
        assert row.get("agent_id"), row
        if agent_id is not None:
            assert row["agent_id"] == agent_id, row


def _fake_kind(name: str, role: str = "worker") -> WorkerKind:
    def make_tools(_state, holder, **_):
        @tool("look")
        def look(note: str) -> str:
            """Look at something."""
            return f"saw {note}"

        @tool("finish")
        def finish(note: str) -> str:
            """Finish this worker."""
            holder["kind"] = "result"
            holder["payload"] = {"note": note}
            return note

        return [look, finish]

    def parse(holder, *, item, worker_id, wave, worker, **_):
        del wave, worker
        if holder.get("kind") != "result":
            return None
        return WorkerOutcome(diagnosis=str(item), worker_id=worker_id, status=STATUS_FINISHED, argument="ok")

    return WorkerKind(
        name=name,
        prompt_file="worker",
        skill_names=(),
        role=role,
        system_id=f"{name}-system",
        make_tools=make_tools,
        own_message=lambda _s, item, **_: HumanMessage(content=f"item={item}", id=f"{name}-own"),
        build_prefix=lambda _s, **_: [
            SystemMessage(content="You are a fake worker.", id=f"{name}-sys"),
            HumanMessage(content="shared", id=f"{name}-case"),
        ],
        parse_outcome=parse,
        started_payload=lambda item, **_: {"diagnosis": str(item)},
        worker_id_for=lambda item: f"{name}:{item}",
        no_result_error=f"{name} returned no result",
    )


def test_signal_check_four_calls_four_rows(tmp_path: Path) -> None:
    """AC1: master gives 8 ledger rows and 8 model_calls (4 real + 4 flush copies)."""
    attempt, run_dir = _layout(tmp_path)
    state, _ = seed_zero_beat_run(run_dir)
    llm = _scripted(
        [
            ai_tool_call("inspect_beat_signal", {}, call_id="sc-1"),
            ai_tool_call("inspect_beat_signal", {}, call_id="sc-2"),
            ai_tool_call("finish_signal_check", {"summary": "No suspicious features."}, call_id="sc-3"),
            ai_stop("Signal check finished."),
        ]
    )
    try:
        with job_budget(5.0, run_path=attempt, prices=PRICES):
            with cost_context(attempt, phase="reasoning", signal_id="demo/sig"):
                bound = bind_paid_llm(llm)
                outcome = LeadWorker(state, SIGNAL_CHECK_KIND, bound, "scripted-469").start("signal_check")
        assert outcome.status == STATUS_FINISHED
        rows = _ledger(attempt)
        calls = _step_calls(attempt, "signal_check")
        assert len(rows) == 4, [(r["call_id"][:8], r["prompt_tokens"]) for r in rows]
        assert len(calls) == 4, [(c["call_id"][:8], c["prompt_tokens"]) for c in calls]
        assert sorted(r["call_id"] for r in rows) == sorted(c["call_id"] for c in calls)
        finished = [i for i in step_records.load_records(run_dir, "signal_check") if i.get("kind") == "finished"][-1]
        assert abs(sum(float(r["cost_usd"]) for r in rows) - float(finished["cost_usd"])) < 1e-9
        assert abs(sum(float(r["cost_usd"]) for r in rows) - 4 * USD) < 1e-9
        _assert_ledger_usage(rows)
        for call in calls:
            n = call["prompt_tokens"] - 1000
            assert call["response_sha256"], call
            assert call["cached_tokens"] == _expected_usage(n)["cached_tokens"]
        assert all(len(r["response_sha256"]) == 64 for r in rows)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_tree_worker_n_calls_n_rows(tmp_path: Path) -> None:
    """AC2: one tree worker, N scripted calls, N rows (callback-less model, gate is the writer)."""
    attempt, run_dir = _layout(tmp_path)
    state, _ = seed_zero_beat_run(run_dir)
    llm = _scripted(
        [
            ai_tool_call("look", {"note": "a"}, call_id="t-1"),
            ai_tool_call("finish", {"note": "done"}, call_id="t-2"),
            ai_stop("done"),
        ]
    )
    try:
        with job_budget(5.0, run_path=attempt, prices=PRICES):
            with cost_context(attempt, phase="reasoning", signal_id="demo/sig"):
                bound = bind_paid_llm(llm)
                outcome = LeadWorker(state, _fake_kind("tree"), bound, "scripted-469").start("alpha")
        assert outcome.status == STATUS_FINISHED
        rows = _ledger(attempt)
        calls = _step_calls(attempt, "tree:alpha")
        assert len(rows) == 3 and len(calls) == 3
        assert sorted(r["call_id"] for r in rows) == sorted(c["call_id"] for c in calls)
        assert {r["agent_id"] for r in rows} == {"tree:alpha"}
        _assert_ledger_usage(rows, "tree:alpha")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_tree_worker_with_run_cost_callback_still_n_rows(tmp_path: Path) -> None:
    """AC2 with the callback attached: still one row per call id, with the cache fields."""
    attempt, run_dir = _layout(tmp_path)
    state, _ = seed_zero_beat_run(run_dir)
    llm = _scripted(
        [
            ai_tool_call("look", {"note": "a"}, call_id="t-1"),
            ai_tool_call("finish", {"note": "done"}, call_id="t-2"),
            ai_stop("done"),
        ]
    )
    llm.callbacks = [RunCostCallback(run_dir, "scripted-469")]
    try:
        with job_budget(5.0, run_path=attempt, prices=PRICES):
            with cost_context(attempt, phase="reasoning", signal_id="demo/sig"):
                bound = bind_paid_llm(llm)
                outcome = LeadWorker(state, _fake_kind("tree"), bound, "scripted-469").start("alpha")
        assert outcome.status == STATUS_FINISHED
        rows = _ledger(attempt)
        calls = _step_calls(attempt, "tree:alpha")
        assert len(rows) == 3 and len(calls) == 3
        assert sorted(r["call_id"] for r in rows) == sorted(c["call_id"] for c in calls)
        _assert_ledger_usage(rows, "tree:alpha")
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_lead_rows_keep_their_context(tmp_path: Path) -> None:
    """AC2 + AC3: the lead's rows carry turn, agent_id, checkpoint_index, tool_names, ts_start, cache fields."""
    attempt, run_dir = _layout(tmp_path)
    state, _ = seed_zero_beat_run(run_dir)
    llm = _scripted([ai_tool_call("look", {"note": "a"}, call_id="l-1"), ai_stop("done")])
    llm.callbacks = [RunCostCallback(run_dir, "scripted-469", None, step_ledger=True)]
    progress = type("P", (), {"turn": 3, "checkpoint_index": 2, "last_file_name": "", "begin_turn": lambda self: None})()
    llm.callbacks[0].progress_logger = progress
    try:
        with job_budget(5.0, run_path=attempt, prices=PRICES):
            with cost_context(attempt, phase="reasoning", signal_id="demo/sig"):
                bound = bind_paid_llm(llm)
                with bound_agent(run_dir, agent_id="V9", role="lead"):
                    bound.invoke([HumanMessage(content="one")])
                    bound.invoke([HumanMessage(content="two")])
        rows = _ledger(attempt)
        assert len(rows) == 2, rows
        assert len({r["call_id"] for r in rows}) == 2
        for row in rows:
            for key in ("turn", "agent_id", "checkpoint_index", "ts_start", "tool_names", "cached_tokens", "cache_write_tokens"):
                assert key in row, (key, row)
            assert row["agent_id"] == "V9" and row["turn"] == 3 and row["checkpoint_index"] == 2
        assert [r["tool_names"] for r in rows] == [["look"], []]
        _assert_ledger_usage(rows, "V9")
        calls = _step_calls(attempt, "lead")
        assert sorted(c["call_id"] for c in calls) == sorted(r["call_id"] for r in rows)
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_judge_one_call_one_row_no_lc_run_id(tmp_path: Path) -> None:
    """AC2 + AC4: one judge, one call: one ledger row and one step row, no ``lc_run-`` id, cached tokens kept."""
    from tests.reasoning.test_caseB_qualifier_judge import _answer
    from tests.reasoning.test_qualifier_eval import Q_TEXT
    from reasoning.qualifier_eval import run_qualifier_eval_phase
    from tests.reasoning.test_caseB_qualifier_judge import _setup, _fired_rule

    attempt, _ = _layout(tmp_path)
    graph, state = _setup(attempt / "work", [Q_TEXT])
    model = _scripted([_answer("applies", "Judged.", ["doc:referral_note"])])
    try:
        with job_budget(5.0, run_path=attempt, prices=PRICES):
            with cost_context(attempt, phase="judge", signal_id="demo/sig"):
                run_qualifier_eval_phase(
                    state,
                    llm=lambda qid: bind_paid_llm(model),
                    graph=graph,
                    visualization=[_fired_rule()],
                    config=None,
                )
        rows = _ledger(attempt)
        assert len(rows) == 1, rows
        assert not str(rows[0]["call_id"]).startswith("lc_run"), rows
        steps = list(step_records.steps_root(state.run_dir).glob("*/record.jsonl"))
        step_calls = [
            json.loads(line)
            for path in steps
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("kind") == "model_call"
        ]
        assert len(step_calls) == 1, step_calls
        assert step_calls[0]["call_id"] == rows[0]["call_id"]
        assert not str(step_calls[0]["call_id"]).startswith("lc_run")
        _assert_ledger_usage(rows)
        assert rows[0]["cached_tokens"] == _expected_usage(1)["cached_tokens"]
    finally:
        discard_reasoning_run_state(state.run_dir)


def test_response_sha256_is_the_hash_of_the_response_text() -> None:
    from ecgpipeline.llm_cost import response_text_sha256

    assert response_text_sha256("abc") == hashlib.sha256(b"abc").hexdigest()
    assert response_text_sha256("") == hashlib.sha256(b"").hexdigest()
