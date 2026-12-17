import json

from tests.helpers.step_fixtures import builder_cost_rows
from graph_building.cost import RunCostCallback, align_cost_turns
from graph_building.progress import RunProgressLogger
from graph_building.run_metadata import note_run_finished, note_run_started, run_runtime, write_manifest
from graph_building.turn_context import reconstruct_turn_context


def _response(prompt: int = 1000, completion: int = 40):
    from types import SimpleNamespace

    token_usage = {"prompt_tokens": prompt, "completion_tokens": completion, "cost": 0.1}
    message = SimpleNamespace(tool_calls=[], usage_metadata={}, response_metadata={})
    return SimpleNamespace(
        llm_output={"token_usage": token_usage},
        generations=[[SimpleNamespace(message=message)]],
    )


def test_cost_callback_stamps_turn_and_context_length(tmp_path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    callback = RunCostCallback(tmp_path, "openai/gpt-test", logger, context_length=128000)
    callback.on_chat_model_start({}, [])
    logger.on_thought("plan the tree")
    callback.on_llm_end(_response(prompt=2500))
    row = builder_cost_rows(tmp_path)[0]
    assert row["checkpoint_index"] == 0
    assert row["turn"] == 0
    assert row["prompt_tokens"] == 2500
    assert row["context_length"] == 128000


def test_align_cost_turns_zips_old_rows():
    points = [{"prompt_tokens": 10}, {"prompt_tokens": 20}]
    outline = {"checkpoints": [{"index": 0, "name": "Current", "turn_count": 2}]}
    aligned = align_cost_turns(points, outline)
    assert [(row["checkpoint_index"], row["turn"]) for row in aligned] == [(0, 0), (0, 1)]


def test_task_snapshot_follows_task_tools_through_the_selected_turn():
    def added(task_id: str, title: str, status: str = "open", notes: str = "") -> str:
        return json.dumps({
            "id": task_id,
            "title": title,
            "status": status,
            "notes": notes,
        })

    rows = [
        {
            "kind": "tool_call",
            "checkpoint_index": 0,
            "turn": 1,
            "name": "add_task",
            "body": {"title": "encode RCA", "notes": "read it"},
        },
        {
            "kind": "tool_call",
            "checkpoint_index": 0,
            "turn": 1,
            "name": "add_task",
            "body": {"title": "bad", "assignee": "nobody"},
        },
        {
            "kind": "tool_result",
            "checkpoint_index": 0,
            "turn": 1,
            "name": "add_task",
            "body": added("t1", "encode RCA", notes="read it"),
        },
        {
            "kind": "tool_result",
            "checkpoint_index": 0,
            "turn": 1,
            "name": "add_task",
            "body": "Error: assignee must be one of ('orchestrator', 'research', 'graph', 'audit').",
        },
        {
            "kind": "tool_call",
            "checkpoint_index": 0,
            "turn": 1,
            "name": "list_tasks",
            "body": {},
        },
        {
            "kind": "tool_result",
            "checkpoint_index": 0,
            "turn": 1,
            "name": "list_tasks",
            "body": "[]",
        },
        {
            "kind": "tool_call",
            "checkpoint_index": 0,
            "turn": 2,
            "name": "update_task",
            "body": {"task_id": "t1", "status": "in_progress"},
        },
        {
            "kind": "tool_result",
            "checkpoint_index": 0,
            "turn": 2,
            "name": "update_task",
            "body": added("t1", "encode RCA", status="in_progress", notes="read it"),
        },
        {
            "kind": "tool_call",
            "checkpoint_index": 0,
            "turn": 3,
            "name": "complete_task",
            "body": {"task_id": "t1", "notes": "finished"},
        },
        {
            "kind": "tool_result",
            "checkpoint_index": 0,
            "turn": 3,
            "name": "complete_task",
            "body": added("t1", "encode RCA", status="done", notes="finished"),
        },
        {
            "kind": "tool_call",
            "checkpoint_index": 1,
            "turn": 0,
            "name": "add_task",
            "body": {"title": "later"},
        },
        {
            "kind": "tool_result",
            "checkpoint_index": 1,
            "turn": 0,
            "name": "add_task",
            "body": added("t2", "later"),
        },
    ]
    before = reconstruct_turn_context(rows, checkpoint=0, turn=0)
    assert before["tasks"] == []
    opened = reconstruct_turn_context(rows, checkpoint=0, turn=1)
    assert opened["tasks"] == [{
        "id": "t1",
        "title": "encode RCA",
        "status": "open",
        "notes": "read it",
    }]
    started = reconstruct_turn_context(rows, checkpoint=0, turn=2)
    assert started["tasks"][0]["status"] == "in_progress"
    finished = reconstruct_turn_context(rows, checkpoint=0, turn=3)
    assert finished["tasks"] == [{
        "id": "t1",
        "title": "encode RCA",
        "status": "done",
        "notes": "finished",
    }]
    later = reconstruct_turn_context(rows, checkpoint=1, turn=0)
    assert [task["id"] for task in later["tasks"]] == ["t1", "t2"]

    inflight = reconstruct_turn_context(
        rows[:1] + [{
            "kind": "tool_call",
            "checkpoint_index": 0,
            "turn": 4,
            "name": "update_task",
            "body": {"task_id": "t1", "status": "in_progress", "notes": "reading"},
        }],
        checkpoint=0,
        turn=4,
    )
    assert inflight["tasks"] == [{
        "id": "t1",
        "title": "encode RCA",
        "status": "in_progress",
        "notes": "reading",
    }]


def test_run_timer_accumulates_when_the_run_stops(tmp_path):
    write_manifest(tmp_path, "V2", {"model_name": "test"}, "running")
    note_run_started(tmp_path)
    alive = lambda _path: True
    dead = lambda _path: False
    running = run_runtime(tmp_path, process_alive=alive)
    assert running["running"] is True
    assert running["elapsed_s"] >= 0
    note_run_finished(tmp_path)
    stopped = run_runtime(tmp_path, process_alive=dead)
    assert stopped["running"] is False
    assert stopped["elapsed_s"] >= 0
    again = run_runtime(tmp_path, process_alive=dead)
    note_run_finished(tmp_path)
    assert run_runtime(tmp_path, process_alive=dead)["elapsed_s"] == again["elapsed_s"]
