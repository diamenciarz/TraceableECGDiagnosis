"""Subagent grouping, status, queue, and cost aggregation from synthetic logs."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from graph_building.cost import RunCostCallback, align_cost_turns, cost_breakdowns, load_cost_series
from graph_building.lead_worker import ask_sections, format_worker_id
from graph_building.progress import RunProgressLogger
from graph_building.workers import (
    dispatch_turn,
    fold_cache_hits,
    fold_worker_events,
    group_workers_by_turn,
    is_subagent_role,
    is_subagent_row,
    last_execution_turn,
    load_worker_events,
    record_worker_event,
    subagents_payload,
)
from graph_building import progress as progress_mod
from run_records.context import bound_agent
from tests.graph_building.test_lead_worker import SID, _lookup, _record
from types import SimpleNamespace


def _event(worker_id: str, event: str, **fields: object) -> dict:
    row = {"event": event, "worker_id": worker_id, "role": "worker", "parent_id": "lead"}
    row.update(fields)
    return row


def _write_events(run: Path, events: list[dict]) -> None:
    for event in events:
        record_worker_event(run, event)


def _cost_row(*, usd: float, prompt: int, completion: int, **fields: object) -> dict:
    row = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "usd": usd,
        "usd_source": "provider",
    }
    row.update(fields)
    return row


def test_fold_groups_workers_by_lead_turn_and_queue_count(tmp_path: Path):
    events = [
        _event("worker-1", "queued", checkpoint_index=0, turn=2, section_id="Book/V1/1"),
        _event("worker-2", "queued", checkpoint_index=0, turn=2, section_id="Book/V1/2"),
        _event("worker-3", "queued", checkpoint_index=0, turn=3, section_id="Book/V1/3"),
        _event("worker-1", "started", checkpoint_index=0, turn=2, section_id="Book/V1/1"),
            _event(
                "worker-1",
                "tool_call",
                tool="submit_finding",
                arguments={"claim": "A zedq token."},
                call_id="c-find-1",
            ),
            _event(
                "worker-1",
                "tool",
                tool="submit_finding",
                result_summary="Accepted worker-001/f1.",
                verdict="accepted",
                call_id="c-find-1",
            ),
        _event("worker-1", "finished", checkpoint_index=0, turn=2),
        _event("worker-2", "started", checkpoint_index=0, turn=2),
        _event("worker-3", "queued", checkpoint_index=0, turn=3),
    ]
    workers = fold_worker_events(events)
    by_id = {row["id"]: row for row in workers}
    assert by_id["worker-1"]["status"] == "finished"
    assert by_id["worker-2"]["status"] == "running"
    assert by_id["worker-3"]["status"] == "queued"
    assert by_id["worker-3"]["queue_position"] == 1
    assert by_id["worker-1"]["queue_position"] is None
    _write_events(tmp_path, events)
    payload = subagents_payload(tmp_path)
    assert payload["queue_count"] == 1
    assert payload["cache_hits"] == []
    groups = group_workers_by_turn(payload["workers"])
    assert [group["turn"] for group in groups] == [2, 3]
    assert [row["id"] for row in groups[0]["workers"]] == ["worker-1", "worker-2"]
    assert [row["id"] for row in groups[1]["workers"]] == ["worker-3"]
    tools = by_id["worker-1"]["tool_calls"]
    assert tools[0]["tool"] == "submit_finding"
    assert tools[0]["status"] == "done"
    assert tools[0]["verdict"] == "accepted"
    assert tools[0]["call_id"] == "c-find-1"


def test_cache_hit_events_are_not_worker_rows():
    events = [
        _event("worker-1", "finished", checkpoint_index=0, turn=1, section_id="Book/V1/1"),
        {
            "event": "cache_hit",
            "section_id": "Book/V1/1",
            "question": "What criterion does this section state?",
            "checkpoint_index": 0,
            "turn": 1,
            "parent_id": "lead",
            "role": "lead",
        },
    ]
    workers = fold_worker_events(events)
    assert [row["id"] for row in workers] == ["worker-1"]
    hits = fold_cache_hits(events)
    assert hits == [
        {
            "section_id": "Book/V1/1",
            "question": "What criterion does this section state?",
            "checkpoint_index": 0,
            "turn": 1,
        }
    ]


def test_fold_keeps_failed_and_stopped_status():
    workers = fold_worker_events(
        [
            _event("worker-4", "started", checkpoint_index=1, turn=0),
            _event("worker-4", "failed", error="boom"),
            _event("worker-5", "queued", checkpoint_index=1, turn=0),
            _event("worker-5", "stopped"),
        ]
    )
    by_id = {row["id"]: row for row in workers}
    assert by_id["worker-4"]["status"] == "failed"
    assert by_id["worker-4"]["error"] == "boom"
    assert by_id["worker-5"]["status"] == "stopped"
    assert all(row["status"] != "queued" for row in workers)


def test_live_tool_stays_running_until_result():
    workers = fold_worker_events(
        [
            _event("worker-6", "started", checkpoint_index=0, turn=1),
            _event("worker-6", "tool_call", tool="submit_finding", arguments={"claim": "A zedq token."}),
        ]
    )
    assert workers[0]["status"] == "running"
    assert workers[0]["tool_calls"][0]["status"] == "running"
    assert workers[0]["tool_calls"][0]["tool"] == "submit_finding"


def test_cost_split_lead_plus_workers_equals_total_without_double_count(tmp_path: Path):
    rows = [
        _cost_row(usd=0.10, prompt=100, completion=10, role="lead", agent_id="V5", checkpoint_index=0, turn=2),
        _cost_row(
            usd=0.04,
            prompt=40,
            completion=4,
            role="worker",
            parent_id="V5",
            agent_id="worker-1",
            checkpoint_index=0,
            turn=2,
        ),
        _cost_row(
            usd=0.06,
            prompt=60,
            completion=6,
            role="worker",
            parent_id="V5",
            agent_id="worker-2",
            checkpoint_index=0,
            turn=2,
        ),
        _cost_row(usd=0.05, prompt=50, completion=5, role="lead", agent_id="V5", checkpoint_index=0, turn=3),
    ]
    breakdown = cost_breakdowns(rows)
    assert breakdown["cost_known"] is True
    assert breakdown["total_usd"] == 0.25
    assert breakdown["lead_usd"] == 0.15
    assert breakdown["subagents_usd"] == 0.10
    assert breakdown["lead_usd"] + breakdown["subagents_usd"] == breakdown["total_usd"]
    assert breakdown["lead_prompt_tokens"] + breakdown["subagents_prompt_tokens"] == breakdown["prompt_tokens"]
    assert breakdown["lead_completion_tokens"] + breakdown["subagents_completion_tokens"] == breakdown["completion_tokens"]
    assert breakdown["by_turn_subagents"] == [
        {
            "checkpoint_index": 0,
            "turn": 2,
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "usd": 0.10,
        }
    ]
    tagged = [row for row in rows if is_subagent_row(row)]
    untagged = [row for row in rows if not is_subagent_row(row)]
    assert len(tagged) + len(untagged) == len(rows)
    assert {row["agent_id"] for row in tagged} == {"worker-1", "worker-2"}
    _write_events(
        tmp_path,
        [
            _event("worker-1", "finished", checkpoint_index=0, turn=2),
            _event("worker-2", "finished", checkpoint_index=0, turn=2),
        ],
    )
    payload = subagents_payload(tmp_path, rows)
    by_id = {row["id"]: row for row in payload["workers"]}
    assert by_id["worker-1"]["usd"] == 0.04
    assert by_id["worker-2"]["usd"] == 0.06
    worker_usd = sum(row["usd"] or 0 for row in payload["workers"])
    assert worker_usd == breakdown["subagents_usd"]
    assert worker_usd + breakdown["lead_usd"] == breakdown["total_usd"]


def test_untagged_legacy_rows_count_as_lead_once():
    rows = [
        _cost_row(usd=0.2, prompt=10, completion=1),
        _cost_row(usd=0.3, prompt=20, completion=2),
    ]
    breakdown = cost_breakdowns(rows)
    assert breakdown["lead_usd"] == 0.5
    assert breakdown["subagents_usd"] == 0.0
    assert breakdown["total_usd"] == 0.5
    assert not any(is_subagent_row(row) for row in rows)


def test_align_cost_turns_does_not_zip_worker_rows_onto_lead_slots():
    points = [
        {"prompt_tokens": 10, "role": "worker", "parent_id": "lead", "agent_id": "worker-1"},
        {"prompt_tokens": 20},
    ]
    outline = {"checkpoints": [{"index": 0, "name": "Current", "turn_count": 1}]}
    aligned = align_cost_turns(points, outline)
    assert "checkpoint_index" not in aligned[0]
    assert aligned[1]["checkpoint_index"] == 0
    assert aligned[1]["turn"] == 0


def test_worker_llm_does_not_advance_lead_turn(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    callback = RunCostCallback(tmp_path, "openai/gpt-test", logger)

    def response():
        message = SimpleNamespace(tool_calls=[], usage_metadata={}, response_metadata={})
        return SimpleNamespace(
            llm_output={"token_usage": {"prompt_tokens": 8, "completion_tokens": 2, "cost": 0.01}},
            generations=[[SimpleNamespace(message=message)]],
        )

    logger.begin_turn()
    callback.on_chat_model_start({}, [])
    callback.on_llm_end(response())
    lead_turn = logger.turn
    with bound_agent(
        tmp_path,
        agent_id="worker-1",
        parent_id="V5",
        role="worker",
        checkpoint_index=0,
        turn=lead_turn,
    ):
        callback.on_chat_model_start({}, [])
        callback.on_llm_end(response())
    assert logger.turn == lead_turn
    rows = load_cost_series(tmp_path)
    assert rows[0].get("role") != "worker"
    assert rows[1]["agent_id"] == "worker-1"
    assert rows[1]["role"] == "worker"
    assert rows[1]["parent_id"] == "V5"
    assert rows[1]["turn"] == lead_turn
    breakdown = cost_breakdowns(rows)
    assert breakdown["lead_usd"] + breakdown["subagents_usd"] == breakdown["total_usd"]


def test_ask_sections_writes_worker_lifecycle(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})

    def runner(**kwargs):
        tools = {item.name: item for item in kwargs["tools"]}
        tools["finalize"].invoke(
            {
                "digest": "Nothing in this section.",
                "answers": {kwargs["questions"][0]: "not_found_here"},
            }
        )

    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    for _ in range(4):
        logger.begin_turn()
    logger.on_tool_start(
        "ask_sections",
        {"requests": [{"section_id": f"book/v9/{index}"} for index in range(200)]},
        call_id="ask-1",
    )
    token = progress_mod._CURRENT_TOOL_CALL.set("ask-1")
    try:
        with bound_agent(tmp_path, agent_id="lead-1", role="lead"):
            raw = ask_sections(
                tmp_path,
                [{"section_id": SID, "questions": ["What criterion does this section state?"]}],
                lookup=lookup,
                worker_runner=runner,
                graph=None,
            )
    finally:
        progress_mod._CURRENT_TOOL_CALL.reset(token)
    result = json.loads(raw)
    assert result["results"][0]["ok"] is True
    payload = subagents_payload(tmp_path)
    assert payload["queue_count"] == 0
    assert len(payload["workers"]) == 1
    worker = payload["workers"][0]
    assert worker["id"] == format_worker_id(1)
    assert worker["status"] == "finished"
    assert worker["checkpoint_index"] == 0
    assert worker["turn"] == 3
    assert worker.get("parent_call_id") == "ask-1"
    assert any(call["tool"] == "finalize" for call in worker["tool_calls"])
    events = load_worker_events(tmp_path)
    lifecycle = [event for event in events if event.get("event") in {"queued", "started", "finished"}]
    assert lifecycle
    assert all(event.get("parent_call_id") == "ask-1" for event in lifecycle)


def test_dispatch_turn_reads_huge_log_when_contextvar_is_missing(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    for _ in range(4):
        logger.begin_turn()
    logger.on_thought("Dispatch the zedq sections next.")
    logger.on_tool_start(
        "ask_sections",
        {"requests": [{"section_id": f"book/v9/{index}"} for index in range(200)]},
    )
    token = progress_mod._CURRENT_TURN.set(None)
    try:
        assert last_execution_turn(tmp_path) == (0, 3)
        with ThreadPoolExecutor(max_workers=1) as pool:
            checkpoint, turn = pool.submit(dispatch_turn, tmp_path).result(timeout=5)
        assert (checkpoint, turn) == (0, 3)
    finally:
        progress_mod._CURRENT_TURN.reset(token)


def test_parallel_calls_of_one_tool_keep_their_own_results():
    from graph_building.workers import fold_worker_events

    base = {"worker_id": "worker-001"}
    a = {"claim": "A", "quotes": ["qa"]}
    b = {"claim": "B", "quotes": ["qb"]}
    events = [
        {**base, "event": "started"},
        {**base, "event": "tool_call", "tool": "submit_finding", "arguments": a, "call_id": "c-a"},
        {**base, "event": "tool_call", "tool": "submit_finding", "arguments": b, "call_id": "c-b"},
        {**base, "event": "tool", "tool": "submit_finding", "arguments": {**b, "relation": ""},
         "result_summary": "Error: claim: not supported. " + "x" * 300, "call_id": "c-b"},
        {**base, "event": "tool", "tool": "submit_finding", "arguments": {**a, "relation": ""},
         "result_summary": "Accepted worker-001/f1.", "call_id": "c-a"},
    ]
    calls = fold_worker_events(events)[0]["tool_calls"]
    assert [c["arguments"]["claim"] for c in calls] == ["A", "B"]
    assert calls[0]["call_id"] == "c-a"
    assert calls[0]["result_summary"] == "Accepted worker-001/f1."
    assert calls[1]["call_id"] == "c-b"
    assert calls[1]["result_summary"].startswith("Error: claim")


def test_subagent_role_is_lead_unless_named_or_parented():
    """Lead roles stay lead even with a parent id; unknown roles follow parent_id."""
    assert is_subagent_role("lead") is False
    assert is_subagent_role("builder", parent_id="someone") is False
    assert is_subagent_role("worker") is True
    assert is_subagent_role("finding_check") is True
    assert is_subagent_role(None) is False
    assert is_subagent_role("", parent_id="") is False
    assert is_subagent_role("custom", parent_id="lead") is True
    assert is_subagent_row(None) is False
    assert is_subagent_row({"role": "lead"}) is False
    assert is_subagent_row({"role": "worker"}) is True
    assert is_subagent_row({"parent_id": "lead"}) is True


def test_error_results_are_not_cut_off():
    from graph_building.workers import _summary

    error = "Error: claim: not supported. " + "y" * 400 + ". Allowed: quotes that support the claim, then retry."
    assert _summary(error) == error
    assert _summary("z" * 400).endswith("…")
