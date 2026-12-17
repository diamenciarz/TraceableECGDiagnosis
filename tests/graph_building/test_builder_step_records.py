"""A standalone graph-builder run keeps its calls and the lead's turns as step records.

``<run_dir>/work/steps/<step_id>/record.jsonl`` is the one writer: no ``cost.jsonl`` and no
``execution_log.jsonl`` in the run folder. B2's share of a build is computed from the step
records, so they must carry the calls, tokens and USD the old ``cost.jsonl`` carried.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import pytest

from ecgpipeline import step_records
from graph_building.continuation import copy_continuation_artifacts
from graph_building.cost import RunCostCallback, cost_breakdowns, load_cost_series, record_embedding_cost
from graph_building.progress import RunProgressLogger, history_outline, read_execution_rows
from graph_building.run_state import discard_run_state
from graph_building.workers import running_subagent
from run_records.context import bound_agent
from run_records.money import row_cost_usd


@dataclass(frozen=True)
class Call:
    """One scripted model call: what the provider reported for it."""

    agent_id: str
    role: str
    prompt: int
    completion: int
    reasoning: int
    cached: int
    cache_write: int
    cost: float | None
    parent_id: str | None = None
    tools: tuple[str, ...] = ()


LEAD = ("V8", "builder", None)
W1 = ("worker-1", "worker", "V8")
W2 = ("worker-2", "worker", "V8")

# The step each agent's calls land in, and the expected totals are written down here from the
# scripted calls themselves, never read back from the step records.
SCRIPT = (
    Call(*LEAD[:2], 1200, 80, 30, 900, 100, 0.0123, tools=("get_section",)),
    Call(*LEAD[:2], 2400, 120, 0, 1800, 0, 0.0211, tools=("define_ecg_node", "get_section")),
    Call(*W1[:2], 310, 40, 12, 0, 0, 0.0007, parent_id="V8"),
    Call(*W1[:2], 450, 25, 0, 200, 50, 0.0009, parent_id="V8"),
    Call(*W2[:2], 275, 31, 5, 0, 0, None, parent_id="V8"),
    Call(*LEAD[:2], 3600, 200, 64, 3000, 0, 0.0304),
)
EMBEDDING_PROMPT = 50
EMBEDDING_COST = 0.00005


def _response(call: Call) -> SimpleNamespace:
    token_usage: dict = {
        "prompt_tokens": call.prompt,
        "completion_tokens": call.completion,
        "prompt_tokens_details": {"cached_tokens": call.cached, "cache_write_tokens": call.cache_write},
    }
    if call.cost is not None:
        token_usage["cost"] = call.cost
    message = SimpleNamespace(
        tool_calls=[{"name": name} for name in call.tools],
        usage_metadata={
            "input_tokens": call.prompt,
            "output_tokens": call.completion,
            "output_token_details": {"reasoning": call.reasoning},
        },
        response_metadata={},
    )
    return SimpleNamespace(llm_output={"token_usage": token_usage}, generations=[[SimpleNamespace(message=message)]])


class _Embedder:
    model = "scripted/embedding"

    def __init__(self) -> None:
        self.last_usage = {"prompt_tokens": EMBEDDING_PROMPT, "cost": EMBEDDING_COST}


def run_scripted_builder(run: Path) -> None:
    """A standalone builder run: lead turns through the progress logger, workers, one embedding."""
    run.mkdir(parents=True, exist_ok=True)
    logger = RunProgressLogger(run, print_to_stdout=False, agent_id="V8", role="builder")
    callback = RunCostCallback(run, "scripted/model", logger, context_length=128_000)
    logger.on_system("SYSTEM PROMPT")
    logger.on_task("TASK TEXT")
    turn = 0
    for agent_id, group in groupby(SCRIPT, key=lambda item: item.agent_id):
        calls = list(group)
        if calls[0].role == "builder":
            for call in calls:
                with bound_agent(run, agent_id=agent_id, role="builder"):
                    callback.on_chat_model_start({}, [])
                    logger.on_thought(f"thinking {turn}")
                    if call.tools:
                        logger.on_tool_start(call.tools[0], {"n": turn}, call_id=f"call-{turn}")
                        logger.on_tool_end(call.tools[0], "ok", call_id=f"call-{turn}")
                    callback.on_llm_end(_response(call))
                turn += 1
            continue
        # a spawned worker: the id is the one ``running_subagent`` assigns, so its events are in workers.jsonl
        with running_subagent(run, role="worker", parent_id="V8") as worker_id:
            assert worker_id == agent_id
            for call in calls:
                callback.on_chat_model_start({}, [])
                callback.on_llm_end(_response(call))
    with bound_agent(run, agent_id="V8", role="builder"):
        assert record_embedding_cost(_Embedder()) is not None
    discard_run_state(run)


def _step_of(call: Call) -> str:
    return "lead" if call.role == "builder" else call.agent_id


@pytest.fixture()
def run(tmp_path: Path) -> Path:
    path = tmp_path / "run_standalone"
    run_scripted_builder(path)
    return path


def test_standalone_run_writes_no_cost_or_execution_log_and_keeps_its_steps(run: Path) -> None:
    assert not (run / "cost.jsonl").exists()
    assert not (run / "execution_log.jsonl").exists()
    assert not list(run.rglob("cost.jsonl")) and not list(run.rglob("execution_log.jsonl"))
    steps = run / "work" / "steps"
    assert sorted(path.name for path in steps.iterdir()) == ["lead", "worker-1", "worker-2"]
    assert step_records.list_steps(run / "work") == ["lead", "worker-1", "worker-2"]
    # the lead's step: its transcript-free turn rows and every one of its model calls, one record file
    lead = step_records.load_records(run / "work", "lead")
    assert lead[0]["kind"] == "started"
    kinds = [row["kind"] for row in lead]
    assert kinds.count("model_call") == 4  # 3 lead calls + the embedding it paid for
    turn_kinds = [row["kind"] for row in read_execution_rows(run)]
    assert turn_kinds[:2] == ["system", "task"]
    assert turn_kinds.count("tool_call") == 2 and turn_kinds.count("tool_result") == 2
    assert turn_kinds.count("thought") == 3
    outline = history_outline(read_execution_rows(run))
    assert [item["turn_count"] for item in outline["checkpoints"]] == [3]
    # every model call of the run is in exactly one step, with its ledger-shaped row
    every = step_records.cost_rows(run / "work")
    assert len(every) == len(SCRIPT) + 1
    assert len({row["call_id"] for row in every}) == len(every)


def test_step_records_sum_to_what_cost_jsonl_carried_per_step_and_in_total(run: Path) -> None:
    """B2's share of a build is computed from these records: calls, tokens and USD, per step and in total."""
    scripted = list(SCRIPT) + [
        Call("V8", "builder", EMBEDDING_PROMPT, 0, 0, 0, 0, EMBEDDING_COST),
    ]
    expected: dict[str, dict] = {}
    for call in scripted:
        body = expected.setdefault(
            _step_of(call),
            {"calls": 0, "prompt": 0, "completion": 0, "reasoning": 0, "cached": 0, "cache_write": 0, "costs": []},
        )
        body["calls"] += 1
        body["prompt"] += call.prompt
        body["completion"] += call.completion
        body["reasoning"] += call.reasoning
        body["cached"] += call.cached
        body["cache_write"] += call.cache_write
        body["costs"].append(call.cost)

    work = run / "work"
    total = {key: 0 for key in ("calls", "prompt", "completion", "reasoning", "cached", "cache_write")}
    total_usd = 0.0
    for step_id, want in expected.items():
        got = step_records.summarize_calls(work, step_id)
        assert got["n_model_calls"] == want["calls"], step_id
        assert got["prompt_tokens"] == want["prompt"], step_id
        assert got["completion_tokens"] == want["completion"], step_id
        assert got["reasoning_tokens"] == want["reasoning"], step_id
        assert got["cached_tokens"] == want["cached"], step_id
        assert got["cache_write_tokens"] == want["cache_write"], step_id
        if any(cost is None for cost in want["costs"]):
            assert got["cost_usd"] is None or got["cost_usd"] == pytest.approx(
                sum(cost for cost in want["costs"] if cost is not None)
            )
        else:
            assert got["cost_usd"] == pytest.approx(sum(want["costs"])), step_id
        for key in total:
            total[key] += want[key]
        total_usd += sum(cost for cost in want["costs"] if cost is not None)
    assert set(expected) == set(step_records.list_steps(work))

    # the timing table (the run-history view's per-step line) agrees step by step
    table = {row["step_id"]: row for row in step_records.timing_table(work)}
    for step_id, want in expected.items():
        assert table[step_id]["n_model_calls"] == want["calls"]

    # totals over every step record
    every = [
        item
        for step_id in step_records.list_steps(work)
        for item in step_records.load_records(work, step_id)
        if item.get("kind") == "model_call"
    ]
    assert len(every) == total["calls"]
    assert sum(item["prompt_tokens"] for item in every) == total["prompt"]
    assert sum(item["completion_tokens"] for item in every) == total["completion"]
    assert sum(item["reasoning_tokens"] for item in every) == total["reasoning"]
    assert sum(item["cached_tokens"] for item in every) == total["cached"]
    assert sum(item["cache_write_tokens"] for item in every) == total["cache_write"]
    assert sum(item.get("cost_usd") or 0.0 for item in every) == pytest.approx(total_usd)

    # the rows the old ``cost.jsonl`` held: one per call, same fields, same values, in call order
    rows = step_records.cost_rows(work)
    assert len(rows) == len(scripted)
    for row, call in zip(rows, scripted, strict=True):
        assert row["agent_id"] == call.agent_id
        assert row["prompt_tokens"] == call.prompt
        assert row["completion_tokens"] == call.completion
        assert row["reasoning_tokens"] == call.reasoning
        assert row["cached_tokens"] == call.cached
        assert row["cache_write_tokens"] == call.cache_write
        assert row_cost_usd(row) == (pytest.approx(call.cost) if call.cost is not None else None)
        assert row["call_id"]
        assert row["model"]
    assert [row["tool_names"] for row in rows[:2]] == [["get_section"], ["define_ecg_node", "get_section"]]
    assert rows[-1]["category"] == "embedding" and rows[-1]["kind"] == "embedding"
    assert {row["call_id"] for row in rows} == {item["call_id"] for item in every}

    # and the build-window totals the viewer shows are the same sums
    breakdown = cost_breakdowns(load_cost_series(run))
    assert breakdown["prompt_tokens"] == total["prompt"]
    assert breakdown["completion_tokens"] == total["completion"]
    assert breakdown["cost_known"] is False  # one scripted call carries no provider cost
    known = [row for row in rows if row_cost_usd(row) is not None]
    assert sum(row_cost_usd(row) for row in known) == pytest.approx(total_usd)


def test_all_costs_known_run_totals_to_the_scripted_usd(tmp_path: Path) -> None:
    """With every call priced the viewer's total is exactly the scripted sum."""
    run = tmp_path / "priced"
    run.mkdir()
    logger = RunProgressLogger(run, print_to_stdout=False, agent_id="V8", role="builder")
    callback = RunCostCallback(run, "scripted/model", logger)
    priced = [call for call in SCRIPT if call.cost is not None]
    with bound_agent(run, agent_id="V8", role="builder"):
        for call in priced:
            callback.on_chat_model_start({}, [])
            callback.on_llm_end(_response(call))
    breakdown = cost_breakdowns(load_cost_series(run))
    assert breakdown["cost_known"] is True
    assert breakdown["total_usd"] == pytest.approx(sum(call.cost for call in priced))
    assert breakdown["prompt_tokens"] == sum(call.prompt for call in priced)
    assert breakdown["completion_tokens"] == sum(call.completion for call in priced)
    discard_run_state(run)


def test_continue_and_fork_carry_the_step_records_not_the_old_files(run: Path, tmp_path: Path) -> None:
    child = tmp_path / "run_forked"
    copied = copy_continuation_artifacts(run, child, skip=("messages.json",), status="forked")
    assert "work/steps" in copied
    assert not (child / "cost.jsonl").exists() and not (child / "execution_log.jsonl").exists()
    for step_id in ("lead", "worker-1", "worker-2"):
        source = step_records.record_path(run / "work", step_id)
        assert step_records.record_path(child / "work", step_id).read_bytes() == source.read_bytes()
    # the child reads the parent's calls and turns as its own history, and the lead's cursor resumes
    assert step_records.cost_rows(child / "work") == step_records.cost_rows(run / "work")
    assert read_execution_rows(child) == read_execution_rows(run)
    resumed = RunProgressLogger(child, print_to_stdout=False, agent_id="V8", role="builder")
    assert resumed.turn == 2 and resumed.checkpoint_index == 0
    assert len([row for row in step_records.load_records(child / "work", "lead") if row["kind"] == "started"]) == 1
    # the child's new calls extend its copy, never the parent's
    callback = RunCostCallback(child, "scripted/model", resumed)
    with bound_agent(child, agent_id="V8", role="builder"):
        callback.on_chat_model_start({}, [])
        callback.on_llm_end(_response(SCRIPT[0]))
    assert len(step_records.cost_rows(child / "work")) == len(step_records.cost_rows(run / "work")) + 1
    discard_run_state(child)


def test_continue_into_a_folder_without_step_records_copies_nothing(tmp_path: Path) -> None:
    """An old run on disk with no ``work/steps`` shows no history and no cost; nothing reads its old files."""
    old = tmp_path / "old_run"
    old.mkdir()
    (old / "cost.jsonl").write_text('{"prompt_tokens": 5, "usd": 0.1}\n', encoding="utf-8")
    (old / "execution_log.jsonl").write_text(
        '{"kind": "thought", "checkpoint_index": 0, "turn": 0}\n', encoding="utf-8"
    )
    assert load_cost_series(old) == []
    assert read_execution_rows(old) == []
    child = tmp_path / "child"
    copy_continuation_artifacts(old, child)
    assert not (child / "work").exists()
    shutil.rmtree(child)
