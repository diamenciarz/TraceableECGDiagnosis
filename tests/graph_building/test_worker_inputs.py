"""Worker started events and cache hits record lead inputs for the Subagents panel."""

from __future__ import annotations

import json
from pathlib import Path

from graph_building.lead_worker import ask_sections, finish_section
from graph_building.section_ledger import start_section
from graph_building.workers import load_worker_events, subagents_payload

from tests.graph_building.test_lead_worker import (
    BODY,
    NODE,
    SID,
    _lookup,
    _not_found_runner,
    _record,
    _zedq_graph,
)


def _started_inputs(tmp_path: Path) -> dict:
    for event in load_worker_events(tmp_path):
        if event.get("event") == "started" and event.get("inputs"):
            return event["inputs"]
    raise AssertionError("no started event with inputs")


def test_first_visit_started_event_records_inputs(tmp_path: Path):
    lookup = _lookup({SID: _record(SID, heading="Criteria chapter")})
    question = "What criterion does this section state?"
    runner = _not_found_runner()

    ask_sections(
        tmp_path,
        [{"section_id": SID, "questions": [question]}],
        lookup=lookup,
        worker_runner=runner,
        graph=None,
    )
    inputs = _started_inputs(tmp_path)
    assert inputs["visit_kind"] == "first_visit"
    assert inputs["section_id"] == SID
    assert inputs["section_title"] == "Criteria chapter"
    assert inputs["revisit_reason"] == ""
    assert inputs["questions"] == [
        {"question": question, "node_ids": []},
    ]
    assert BODY not in json.dumps(inputs)


def test_revisit_started_event_records_reason_and_inputs(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    first_q = "What criterion does this section state?"
    runner = _not_found_runner(digest="Nothing here.")

    ask_sections(
        tmp_path,
        [{"section_id": SID, "questions": [first_q]}],
        lookup=lookup,
        worker_runner=runner,
        graph=None,
    )
    finish_section(tmp_path, SID, [], "")
    reason = "A later edition may differ."
    second_q = "What exception was added?"
    ask_sections(
        tmp_path,
        [
            {
                "section_id": SID,
                "reason": reason,
                "questions": [second_q],
            }
        ],
        lookup=lookup,
        worker_runner=runner,
        graph=None,
    )
    events = [event for event in load_worker_events(tmp_path) if event.get("event") == "started"]
    inputs = events[-1]["inputs"]
    assert inputs["visit_kind"] == "revisit"
    assert inputs["revisit_reason"] == reason
    assert inputs["questions"][0]["question"] == second_q


def test_continue_started_event_records_open_questions(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    open_a = "What is the first open item?"
    open_b = "What is the second open item?"
    start_section(tmp_path, SID, [open_a, open_b], lookup)

    answered: list[str] = []

    def runner(**kwargs):
        answered.append(kwargs["questions"][0])
        return _not_found_runner()(**kwargs)

    ask_sections(
        tmp_path,
        [{"section_id": SID, "questions": [open_a]}],
        lookup=lookup,
        worker_runner=runner,
        graph=None,
    )
    assert answered == [open_a]

    ask_sections(
        tmp_path,
        [{"section_id": SID}],
        lookup=lookup,
        worker_runner=runner,
        graph=None,
    )
    events = [event for event in load_worker_events(tmp_path) if event.get("event") == "started"]
    inputs = events[-1]["inputs"]
    assert inputs["visit_kind"] == "continue"
    assert inputs["questions"] == [{"question": open_b, "node_ids": []}]
    assert answered == [open_a, open_b]


def test_inputs_include_node_names_when_graph_is_available(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    graph = _zedq_graph()
    question = "What does this add to the stored node?"

    def runner(**kwargs):
        return _not_found_runner()(**kwargs)

    ask_sections(
        tmp_path,
        [
            {
                "section_id": SID,
                "questions": [
                    {
                        "question": question,
                        "node_ids": [NODE],
                    }
                ],
            }
        ],
        lookup=lookup,
        worker_runner=runner,
        graph=graph,
    )
    inputs = _started_inputs(tmp_path)
    row = inputs["questions"][0]
    assert "context" not in row
    assert row["node_ids"] == [NODE]
    assert row["node_names"] == {NODE: "Zedqnode Pattern"}


def test_repeat_ask_starts_a_second_worker_with_a_thread(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What criterion does this section state?"
    runner = _not_found_runner()

    ask_sections(
        tmp_path,
        [{"section_id": SID, "questions": [question]}],
        lookup=lookup,
        worker_runner=runner,
        graph=None,
    )
    ask_sections(
        tmp_path,
        [{"section_id": SID, "questions": [question]}],
        lookup=lookup,
        worker_runner=runner,
        graph=None,
    )
    payload = subagents_payload(tmp_path)
    assert payload["cache_hits"] == []
    workers = payload["workers"]
    assert len(workers) == 2
    assert all(row.get("has_thread") for row in workers)
