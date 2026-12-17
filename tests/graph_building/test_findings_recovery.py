"""STA-74: findings recovery, section states, read_findings, and clearing stubs.

Fake workers only; no LLM calls and no copyrighted source text.
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from graph_building.context_editing import ContextEditingMiddleware, clear_old_tool_pairs
from graph_building.context_offload import _offload_stub, cleared_tool_stub
from graph_building.lead_worker import (
    DEFAULT_QUESTION,
    ask_sections,
    decide_finding,
    fail_section,
    finish_section,
    format_worker_id,
    namespaced_finding_id,
    read_findings,
)
from graph_building.run_state import FINDINGS_STORE, store_payload
from graph_building.section_ledger import (
    CURRENT_SECTION_CAP,
    choose_current_section_ids,
    load_ledger,
    read_entry,
    render_ledger_view,
    render_open_work,
)
from tests.graph_building.test_context_editing import _apply, _call, _cost
from tests.graph_building.test_lead_worker import (
    CLAIM,
    NODE,
    QUOTE,
    SID,
    SID_B,
    _accepted_id,
    _accepting_judge,
    _conflict_runner,
    _lookup,
    _not_found_runner,
    _question_request,
    _record,
    _seed_findings,
    _span,
    _tools,
    _zedq_graph,
)


def _calls_runner(calls: list[str], inner=None):
    run = inner or _not_found_runner()

    def runner(**kwargs):
        calls.append(kwargs["section_id"])
        return run(**kwargs)

    return runner


def _follow_up_runner(digest: str = "A follow-up finding."):
    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        finding_id = _accepted_id(
            tools["submit_finding"].invoke(
                {"claim": "The section names a follow-up token.", "quotes": [QUOTE]}
            )
        )
        tools["finalize"].invoke(
            {
                "digest": digest,
                "answers": {kwargs["questions"][0]: [finding_id]},
            }
        )

    return runner


def test_ledger_stores_finding_ids_and_view_shows_decision(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What criterion does this section state?"
    raw = ask_sections(
        tmp_path,
        [_question_request(SID, question, [NODE])],
        lookup=lookup,
        worker_runner=_conflict_runner(),
        graph=_zedq_graph(),
        finding_judge=_accepting_judge,
    )
    payload = json.loads(raw)
    finding_id = payload["results"][0]["findings"][0]["id"]
    entry = load_ledger(tmp_path)["sections"][SID]["questions"][0]
    assert entry["finding_ids"] == [finding_id]
    assert entry.get("finding") in {"", None}
    view = render_ledger_view(tmp_path)
    assert "Ledger:" in view
    assert "book:" in view
    assert "undecided=1" in view
    work = render_open_work(tmp_path)
    assert f"{finding_id}: {CLAIM} [undecided]" in work
    assert decide_finding(tmp_path, finding_id, "created", "zedq_pattern").startswith("Decided")
    view = render_ledger_view(tmp_path)
    assert "created=1" in view
    assert "undecided=0" in view
    detailed = json.loads(read_entry(tmp_path, SID))
    assert detailed["finding_lines"] == [f"{finding_id}: {CLAIM} [created]"]


def test_read_findings_by_section_and_ids(tmp_path: Path):
    first = namespaced_finding_id(format_worker_id(1), "f1")
    second = namespaced_finding_id(format_worker_id(1), "f2")
    other = namespaced_finding_id(format_worker_id(2), "f1")
    _seed_findings(
        tmp_path,
        [
            {"id": first, "section_id": SID, "spans": [_span()], "statement": CLAIM},
            {"id": second, "section_id": SID, "spans": [_span()], "decision": "rejected"},
            {"id": other, "section_id": SID_B, "spans": [_span(section_id=SID_B)]},
        ],
    )
    by_section = json.loads(read_findings(tmp_path, section_id=SID))
    ids = [row["id"] for row in by_section["findings"]]
    assert first in ids
    assert second in ids
    assert other not in ids
    row = next(item for item in by_section["findings"] if item["id"] == first)
    assert row["statement"] == CLAIM
    assert row["decision"] == "undecided"
    assert "quote_preview" not in row
    assert "spans" not in row
    assert '"start"' not in json.dumps(by_section)
    by_ids = json.loads(read_findings(tmp_path, ids=[second]))
    assert [item["id"] for item in by_ids["findings"]] == [second]
    assert by_ids["findings"][0]["decision"] == "rejected"
    unknown = read_findings(tmp_path, ids=[namespaced_finding_id(format_worker_id(1), "f99")])
    assert unknown.startswith("Error:")
    assert first in unknown
    assert other not in unknown
    empty = read_findings(tmp_path)
    assert empty.startswith("Error:")
    assert "section_id" in empty


def test_undecided_block_uses_findings_json_and_caps(tmp_path: Path):
    from graph_building.paths import SECTION_LEDGER_FILENAME

    rows = []
    sections: dict[str, dict] = {}
    extra = 2
    for index in range(CURRENT_SECTION_CAP + extra):
        section_id = f"book/v9/{index + 1}"
        sections[section_id] = {
            "status": "in_progress",
            "questions": [{"question": "What is recorded?", "answer": "found", "finding_ids": []}],
            "open_conflicts": [],
        }
        for finding_index in range(3):
            rows.append(
                {
                    "id": namespaced_finding_id(format_worker_id(index + 1), f"f{finding_index + 1}"),
                    "section_id": section_id,
                    "spans": [_span()],
                    "statement": f"token-{index}-{finding_index}",
                }
            )
    decided = namespaced_finding_id(format_worker_id(1), "f1")
    rows[0]["decision"] = "created"
    _seed_findings(tmp_path, rows)
    from graph_building.run_state import LEDGER_STORE, replace_store

    replace_store(tmp_path, LEDGER_STORE, {"schema_version": 1, "sections": sections})
    chosen = choose_current_section_ids(tmp_path)
    assert chosen[0] == "book/v9/1"
    assert len(chosen) == CURRENT_SECTION_CAP
    work = render_open_work(tmp_path)
    assert "Current sections:" in work
    assert decided not in work
    assert "token-0-1" in work
    assert f"book/v9/{CURRENT_SECTION_CAP + extra}" not in work.split("Blocking closure:")[0]
    assert "Ready to finish: none." in work


def test_failed_section_reopens_with_no_questions_and_starts_a_fresh_worker(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What criterion does this section state?"
    calls: list[str] = []
    first = json.loads(
        ask_sections(
            tmp_path,
            [_question_request(SID, question, [NODE])],
            lookup=lookup,
            worker_runner=_calls_runner(calls, _conflict_runner()),
            graph=_zedq_graph(),
            finding_judge=_accepting_judge,
        )
    )
    assert first["results"][0]["ok"] is True
    finding_id = first["results"][0]["findings"][0]["id"]
    failed = fail_section(tmp_path, SID, "findings left context", lookup)
    assert failed.startswith("Failed")
    assert f"Rejected 1 undecided finding: {finding_id}." in failed
    stored = store_payload(tmp_path, FINDINGS_STORE)
    assert stored["findings"][finding_id]["decision"] == "rejected"
    assert load_ledger(tmp_path)["sections"][SID]["status"] == "failed"
    reopened = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID}],
            lookup=lookup,
            worker_runner=_calls_runner(calls, _conflict_runner()),
            graph=_zedq_graph(),
            finding_judge=_accepting_judge,
        )
    )
    assert reopened["results"][0]["ok"] is True
    assert "cached" not in reopened["results"][0]
    assert calls == [SID, SID]
    assert load_ledger(tmp_path)["sections"][SID]["status"] == "in_progress"
    same = json.loads(
        ask_sections(
            tmp_path,
            [_question_request(SID, question, [NODE])],
            lookup=lookup,
            worker_runner=_calls_runner(calls, _conflict_runner()),
            graph=_zedq_graph(),
            finding_judge=_accepting_judge,
        )
    )
    assert "cached" not in same["results"][0]
    assert calls == [SID, SID, SID]


def test_follow_up_question_while_in_progress(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    first_q = "What criterion does this section state?"
    follow_q = "What exception does this section state?"
    calls: list[str] = []
    opened = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID, "questions": [first_q]}],
            lookup=lookup,
            worker_runner=_calls_runner(calls, _not_found_runner()),
            graph=None,
        )
    )
    assert opened["results"][0]["ok"] is True
    assert load_ledger(tmp_path)["sections"][SID]["status"] == "in_progress"
    follow = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID, "questions": [follow_q]}],
            lookup=lookup,
            worker_runner=_calls_runner(calls, _follow_up_runner()),
            graph=None,
            finding_judge=_accepting_judge,
        )
    )
    assert follow["results"][0]["ok"] is True
    assert calls == [SID, SID]
    questions = load_ledger(tmp_path)["sections"][SID]["questions"]
    assert [row["question"] for row in questions] == [first_q, follow_q]
    assert questions[0]["answer"] == "not_found_here"
    assert questions[1]["answer"] == "found"
    assert questions[1]["finding_ids"]


def test_in_progress_all_answered_returns_stored_findings_and_finish_note(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What criterion does this section state?"
    calls: list[str] = []
    ask_sections(
        tmp_path,
        [{"section_id": SID, "questions": [question]}],
        lookup=lookup,
        worker_runner=_calls_runner(calls),
        graph=None,
    )
    again = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID}],
            lookup=lookup,
            worker_runner=_calls_runner(calls),
            graph=None,
        )
    )
    assert again["results"][0]["ok"] is True
    assert "cached" not in again["results"][0]
    assert "finish_sections" in again["results"][0]["note"]
    assert calls == [SID]


def test_omitted_questions_on_first_visit_start_a_worker(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    calls: list[str] = []
    raw = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID}],
            lookup=lookup,
            worker_runner=_calls_runner(calls),
            graph=None,
        )
    )
    assert raw["results"][0]["ok"] is True
    assert "cached" not in raw["results"][0]
    assert calls == [SID]
    entry = load_ledger(tmp_path)["sections"][SID]
    assert entry["status"] == "in_progress"
    assert entry["questions"][0]["question"] == DEFAULT_QUESTION
    assert entry["questions"][0]["answer"] == "not_found_here"


def test_reopened_uncached_section_records_answers(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What criterion does this section state?"
    from graph_building.section_ledger import fail_section as ledger_fail
    from graph_building.section_ledger import start_section

    assert start_section(tmp_path, SID, [question], lookup).startswith("Started")
    assert ledger_fail(tmp_path, SID, "gave up", lookup).startswith("Failed")
    assert load_ledger(tmp_path)["sections"][SID]["status"] == "failed"
    calls: list[str] = []
    raw = json.loads(
        ask_sections(
            tmp_path,
            [_question_request(SID, question, [NODE])],
            lookup=lookup,
            worker_runner=_calls_runner(calls, _conflict_runner()),
            graph=_zedq_graph(),
            finding_judge=_accepting_judge,
        )
    )
    assert raw["results"][0]["ok"] is True
    assert calls == [SID]
    entry = load_ledger(tmp_path)["sections"][SID]
    assert entry["status"] == "in_progress"
    assert entry["questions"][0]["answer"] == "found"
    assert entry["questions"][0]["finding_ids"]


def test_finish_section_reject_rest_and_scoped_unknown_id(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What criterion does this section state?"
    opened = json.loads(
        ask_sections(
            tmp_path,
            [_question_request(SID, question, [NODE])],
            lookup=lookup,
            worker_runner=_conflict_runner(),
            graph=_zedq_graph(),
            finding_judge=_accepting_judge,
        )
    )
    assert opened["results"][0]["ok"] is True
    finding_id = opened["results"][0]["findings"][0]["id"]
    refused = finish_section(tmp_path, SID)
    assert CLAIM in refused
    assert "finish_sections" in refused
    finished = finish_section(tmp_path, SID, reject_rest=True)
    assert finished.startswith("Finished")
    assert f"Rejected 1 undecided finding: {finding_id}." in finished
    stored = store_payload(tmp_path, FINDINGS_STORE)
    assert stored["findings"][finding_id]["decision"] == "rejected"
    other = namespaced_finding_id(format_worker_id(2), "f1")
    _seed_findings(
        tmp_path,
        [
            {"id": finding_id, "section_id": SID, "spans": [_span()], "decision": "rejected"},
            {"id": other, "section_id": SID_B, "spans": [_span(section_id=SID_B)]},
        ],
    )
    unknown = namespaced_finding_id(format_worker_id(1), "f99")
    message = decide_finding(tmp_path, unknown, "rejected", reason="A label list, not a criterion.")
    assert message.startswith("Error:")
    assert finding_id in message
    assert other not in message


def test_clearing_stub_names_section_finding_ids_and_read_findings():
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    content = json.dumps(
        {
            "results": [
                {
                    "section_id": SID,
                    "ok": True,
                    "findings": [{"id": finding_id, "statement": CLAIM}],
                }
            ]
        }
    )
    stub = cleared_tool_stub("ask_sections", content)
    assert stub.startswith("Cleared ask_sections result for")
    assert SID in stub
    assert finding_id in stub
    assert "read_findings" in stub
    messages = [
        SystemMessage(content="sys"),
        HumanMessage(content="task"),
        AIMessage(
            content="",
            id="ai-ask",
            tool_calls=[_call("ask-1", "ask_sections")],
        ),
        ToolMessage(content=content, id="tm-ask", tool_call_id="ask-1", name="ask_sections"),
        AIMessage(content="", id="ai-later", tool_calls=[_call("later", "search")]),
        ToolMessage(content="later-body", id="tm-later", tool_call_id="later", name="search"),
    ]
    kept, removed = clear_old_tool_pairs(messages, keep_pairs=1, stub=True)
    assert removed == ["ask-1"]
    stub_message = next(
        message for message in kept if isinstance(message, ToolMessage) and message.tool_call_id == "ask-1"
    )
    assert SID in stub_message.content
    assert finding_id in stub_message.content
    assert "read_findings" in stub_message.content
    later = next(
        message for message in kept if isinstance(message, ToolMessage) and message.tool_call_id == "later"
    )
    assert later.content == "later-body"
    offloaded = _offload_stub(
        ToolMessage(content=content, id="tm", tool_call_id="ask-1", name="ask_sections"),
        7,
    )
    assert offloaded.startswith("[#7 offloaded]")
    assert SID in offloaded
    assert finding_id in offloaded
    assert "read_findings" in offloaded


def test_open_work_is_injected_every_turn(tmp_path: Path):
    _cost(tmp_path, 10)
    middleware = ContextEditingMiddleware(tmp_path)
    original = [HumanMessage(content="TASK-SENTINEL", id="task")]
    messages = _apply(middleware.before_model({"messages": original}), original)
    work = next(message for message in messages if getattr(message, "id", None) == "builder-state")
    assert "Current sections" in work.content


def test_cleared_stubs_are_opt_in_for_v5(tmp_path: Path):
    assert ContextEditingMiddleware(tmp_path).stub_cleared is False
    assert ContextEditingMiddleware(tmp_path, stub_cleared=True).stub_cleared is True
    v5_run = Path("data/graph_building/agents/V5/run.py").read_text(encoding="utf-8")
    v4_run = Path("data/graph_building/agents/V4/run.py").read_text(encoding="utf-8")
    assert "stub_cleared=True" in v5_run
    assert "stub_cleared" not in v4_run
