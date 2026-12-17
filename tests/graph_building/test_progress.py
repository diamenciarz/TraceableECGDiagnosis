"""Execution log schema, thoughts with tools, outline, and history windows."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from graph_building.progress import (
    TURN_BUCKET,
    RunProgressLogger,
    history_outline,
    history_window,
    message_text,
    read_execution_rows,
    thought_text,
)
from graph_building.streaming import run_agent_streaming


class FakeMessage:
    def __init__(
        self,
        *,
        type: str = "ai",
        content: str = "",
        tool_calls: list | None = None,
        name: str = "tool",
        additional_kwargs: dict | None = None,
        id: str | None = None,
        tool_call_id: str | None = None,
    ):
        self.type = type
        self.content = content
        self.tool_calls = tool_calls or []
        self.name = name
        self.additional_kwargs = additional_kwargs or {}
        self.id = id
        self.tool_call_id = tool_call_id


class FakeAgent:
    def __init__(self, updates: list):
        self.updates = updates

    def stream(self, _state, stream_mode="updates"):
        yield from self.updates


def _rows(run: Path) -> list[dict]:
    return read_execution_rows(run)


def test_logger_writes_thought_with_tools_on_one_turn(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    logger.begin_turn()
    logger.on_thought("I'll open the RCA sections next.")
    logger.on_tool_start("get_section", {"source_id": "Book/V1/1"}, call_id="c-get")
    logger.on_tool_end("get_section", "section body", call_id="c-get")
    logger.on_checkpoint("dx_rca", tmp_path / "checkpoints" / "0001_dx_rca")
    logger.on_thought("Continue with the next tree.")
    rows = _rows(tmp_path)
    assert [row["kind"] for row in rows] == [
        "thought",
        "tool_call",
        "tool_result",
        "checkpoint",
        "thought",
    ]
    assert all(row.get("turn") == 0 for row in rows if row["kind"] != "checkpoint")
    assert rows[0]["checkpoint_index"] == 0
    assert rows[-1]["checkpoint_index"] == 1
    assert rows[-1]["turn"] == 0
    assert "event_type" not in rows[0]
    assert "document_focus" not in {row["kind"] for row in rows}


def test_outline_names_unnamed_span_current(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    logger.on_thought("start")
    logger.on_checkpoint("dx_rca", tmp_path / "ck")
    outline = history_outline(_rows(tmp_path))
    assert outline["checkpoints"][0]["name"] == "dx_rca"
    assert outline["checkpoints"][0]["turn_count"] == 1
    assert outline["checkpoints"][1]["name"] == "Current"
    assert outline["checkpoints"][1]["turn_count"] == 0


def test_outline_current_before_first_checkpoint(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    logger.on_thought("planning")
    logger.on_tool_start("list_files", {})
    outline = history_outline(_rows(tmp_path))
    assert outline == {
        "checkpoints": [{
            "index": 0,
            "name": "Current",
            "turn_count": 1,
            "tools": {"list_files": [0]},
        }],
    }


def test_outline_records_each_tool_turn(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    logger.on_tool_start("get_section", {"source_id": "Book/V1/0"}, call_id="c-get")
    logger.on_tool_end("get_section", "section", call_id="c-get")
    logger.begin_turn()
    logger.on_tool_start("feedback", {"capabilities": "a", "repeatability": "b", "context": "c"}, call_id="c-fb")
    logger.on_tool_end("feedback", "saved", call_id="c-fb")
    outline = history_outline(_rows(tmp_path))
    assert outline["checkpoints"][0]["tools"] == {
        "feedback": [1],
        "get_section": [0],
    }


def test_history_window_skips_checkpoint_and_clamps_bucket(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    for _ in range(3):
        logger.begin_turn()
        logger.on_thought("tick")
    logger.on_checkpoint("a", tmp_path / "a")
    logger.on_thought("after")
    window = history_window(_rows(tmp_path), 0, 0, 100)
    assert [row["turn"] for row in window["turns"]] == [0, 1, 2]
    assert all(item["kind"] == "thought" for turn in window["turns"] for item in turn["items"])
    later = history_window(_rows(tmp_path), 1, 0, 100)
    assert later["turns"][0]["items"][0]["body"] == "after"
    clamped = history_window(_rows(tmp_path), 0, 0, TURN_BUCKET + 50)
    assert [row["turn"] for row in clamped["turns"]] == [0, 1, 2]


def test_message_text_reads_reasoning_fields():
    class Msg:
        content = [{"type": "text", "text": "visible"}]
        additional_kwargs = {"reasoning_content": "hidden chain"}

    assert "visible" in message_text(Msg())
    assert "hidden chain" in message_text(Msg())


def test_message_text_reads_langchain_reasoning_blocks():
    class Msg:
        content = [{"type": "reasoning", "reasoning": "plan the RCA tree"}]
        content_blocks = [{"type": "reasoning", "reasoning": "plan the RCA tree"}]
        additional_kwargs = {}

    assert message_text(Msg()) == "plan the RCA tree"


def test_thought_text_drops_index_only_stubs():
    assert thought_text("[#260]") is None
    assert thought_text("[#2 offloaded thought]") is None
    assert thought_text("[#260] I'll read RCA.") == "I'll read RCA."
    assert thought_text("I'll read RCA.") == "I'll read RCA."


def test_logger_skips_index_only_thoughts(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    logger.on_thought("[#260]")
    logger.on_thought("[#260] Keep this.")
    rows = _rows(tmp_path)
    assert [row["kind"] for row in rows] == ["thought"]
    assert rows[0]["body"] == "Keep this."


def test_history_window_hides_index_only_thoughts(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    logger.begin_turn()
    logger._append("thought", title="Thought", body="[#260]")
    logger.on_tool_start("locate_quote_tool", {"source_id": "Book/V1/1"})
    window = history_window(_rows(tmp_path), 0, 0, 100)
    kinds = [item["kind"] for item in window["turns"][0]["items"]]
    assert kinds == ["tool_call"]


def test_streaming_skips_restamped_empty_thought(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    first = FakeMessage(
        id="ai-1",
        content="",
        tool_calls=[{"name": "get_section", "args": {"source_id": "Book/V1/1"}, "id": "c-get"}],
    )
    restamp = FakeMessage(
        id="ai-1",
        content="[#260]",
        tool_calls=[{"name": "get_section", "args": {"source_id": "Book/V1/1"}, "id": "c-get"}],
    )
    agent = FakeAgent(
        [
            {"model": {"messages": [first]}},
            {"middleware": {"messages": [restamp]}},
            {
                "tools": {
                    "messages": [
                        FakeMessage(
                            type="tool",
                            name="get_section",
                            content="section body",
                            id="tool-1",
                            tool_call_id="c-get",
                        )
                    ],
                }
            },
        ]
    )
    run_agent_streaming(agent, "task", logger)
    rows = _rows(tmp_path)
    assert [row["kind"] for row in rows] == ["tool_call", "tool_result"]


def test_llm_start_and_stream_share_one_turn(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    logger.begin_llm_turn()
    assert logger.consume_llm_turn() == 0
    logger.on_thought("plan")
    logger.begin_llm_turn()
    assert logger.consume_llm_turn() == 1
    logger.on_thought("next")
    rows = _rows(tmp_path)
    assert [row["turn"] for row in rows] == [0, 1]


def test_streaming_logs_thought_when_the_same_message_calls_tools(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    agent = FakeAgent(
        [
            {
                "model": {
                    "messages": [
                        FakeMessage(
                            content="I'll read RCA next.",
                            tool_calls=[
                                {"name": "get_section", "args": {"source_id": "Book/V1/1"}, "id": "c-get"},
                            ],
                        )
                    ]
                }
            },
            {
                "tools": {
                    "messages": [
                        FakeMessage(type="tool", name="get_section", content="section body", tool_call_id="c-get"),
                    ]
                }
            },
        ]
    )
    run_agent_streaming(agent, "task", logger)
    rows = _rows(tmp_path)
    assert [row["kind"] for row in rows] == ["thought", "tool_call", "tool_result"]
    assert {row["turn"] for row in rows} == {0}
    assert rows[0]["body"] == "I'll read RCA next."
    assert rows[1]["name"] == "get_section"
    assert rows[1]["call_id"] == "c-get"
    assert rows[2]["body"] == "section body"
    assert rows[2]["call_id"] == "c-get"


def test_concurrent_tool_results_and_checkpoint_keep_whole_lines(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    logger.begin_turn()
    errors: list[BaseException] = []

    def results(index: int) -> None:
        try:
            for step in range(20):
                logger.on_tool_end(f"show_subtree_{index}", f"body-{index}-{step}")
        except BaseException as exc:
            errors.append(exc)

    def checkpoint() -> None:
        try:
            logger.on_checkpoint("dx_mi", tmp_path / "checkpoints" / "0001_dx_mi")
        except BaseException as exc:
            errors.append(exc)

    workers = [threading.Thread(target=results, args=(index,)) for index in range(4)]
    workers.append(threading.Thread(target=checkpoint))
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert errors == []
    rows = _rows(tmp_path)
    assert len(rows) == 81
    assert sum(row["kind"] == "checkpoint" for row in rows) == 1
    assert {row["body"] for row in rows if row["kind"] == "tool_result"} == {
        f"body-{index}-{step}" for index in range(4) for step in range(20)
    }


def test_progress_logger_restores_turn_cursor(tmp_path: Path):
    first = RunProgressLogger(tmp_path, print_to_stdout=False)
    first.on_thought("plan")
    first.on_checkpoint("dx_stemi", tmp_path / "checkpoints" / "0001_dx_stemi")
    first.on_thought("next tree")
    second = RunProgressLogger(tmp_path, print_to_stdout=False)
    assert second.checkpoint_index == 1
    assert second.turn == 0
    second.on_thought("resume")
    rows = _rows(tmp_path)
    resume = [row for row in rows if row.get("body") == "resume"][0]
    assert resume["checkpoint_index"] == 1
    assert resume["turn"] == 1


def test_streaming_skips_human_messages(tmp_path: Path):
    logger = RunProgressLogger(tmp_path, print_to_stdout=False)
    agent = FakeAgent(
        [
            {
                "model": {
                    "messages": [
                        FakeMessage(type="human", content="Build the RCA tree."),
                        FakeMessage(content="On it."),
                    ]
                }
            }
        ]
    )
    run_agent_streaming(agent, "task", logger)
    rows = _rows(tmp_path)
    assert [row["kind"] for row in rows] == ["thought"]
    assert rows[0]["body"] == "On it."


def test_parallel_same_tool_results_keep_their_own_arguments(tmp_path: Path):
    from run_records.log import read_run_log

    logger = RunProgressLogger(tmp_path, print_to_stdout=False, agent_id="lead", role="lead")
    logger.begin_turn()
    calls = [
        ("c-a", {"section_id": "Pkg/V1/1"}, "Finished Pkg/V1/1. Status is done."),
        ("c-b", {"section_id": "Pkg/V1/2"}, "Finished Pkg/V1/2. Status is done."),
        ("c-c", {"section_id": "Pkg/V1/3"}, "Finished Pkg/V1/3. Status is done."),
    ]
    for call_id, arguments, _result in calls:
        logger.on_tool_start("finish_section", arguments, call_id=call_id)

    barrier = threading.Barrier(3)
    errors: list[BaseException] = []

    def finish(call_id: str, result: str, delay: float) -> None:
        try:
            barrier.wait(timeout=2)
            time.sleep(delay)
            logger.on_tool_end("finish_section", result, call_id=call_id)
        except BaseException as exc:
            errors.append(exc)

    # C finishes first, then A, then B — same tool name, out of order.
    workers = [
        threading.Thread(target=finish, args=("c-c", calls[2][2], 0.01)),
        threading.Thread(target=finish, args=("c-a", calls[0][2], 0.04)),
        threading.Thread(target=finish, args=("c-b", calls[1][2], 0.07)),
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert errors == []
    execution = _rows(tmp_path)
    results = [row for row in execution if row["kind"] == "tool_result"]
    starts = [row for row in execution if row["kind"] == "tool_call"]
    assert {row["call_id"] for row in starts} == {"c-a", "c-b", "c-c"}
    assert {row["call_id"] for row in results} == {"c-a", "c-b", "c-c"}
    logged = read_run_log(tmp_path)
    by_id = {row["call_id"]: row for row in logged}
    assert set(by_id) == {"c-a", "c-b", "c-c"}
    for call_id, arguments, result in calls:
        assert by_id[call_id]["arguments"] == arguments
        assert by_id[call_id]["result_summary"] == result
        assert by_id[call_id]["tool"] == "finish_section"


def test_track_tool_call_stamps_the_running_id(tmp_path: Path):
    from graph_building.progress import current_tool_call_id, track_tool_call
    from run_records.log import read_run_log

    logger = RunProgressLogger(tmp_path, print_to_stdout=False, agent_id="lead", role="lead")
    logger.on_tool_start("finish_section", {"section_id": "Pkg/V1/1"}, call_id="c-wrap")
    seen: list[str | None] = []

    class Request:
        tool_call = {"id": "c-wrap", "name": "finish_section", "args": {"section_id": "Pkg/V1/1"}}

    def handler(_request):
        seen.append(current_tool_call_id())
        return "Finished Pkg/V1/1. Status is done."

    track_tool_call(Request(), handler, run_path=tmp_path)
    logger.on_tool_end("finish_section", "Finished Pkg/V1/1. Status is done.", call_id="c-wrap")
    assert seen == ["c-wrap"]
    logged = read_run_log(tmp_path)
    assert logged[0]["call_id"] == "c-wrap"
    assert logged[0]["started_at"]
    assert logged[0]["ended_at"]
