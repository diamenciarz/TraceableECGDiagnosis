"""Section ledger: status, digest, questions, revisits, conflict pointers, forks."""

from __future__ import annotations

import json
from pathlib import Path

from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.continuation import ARTIFACTS, copy_continuation_artifacts
from graph_building.corpus import SourceCatalog
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from graph_building.context_editing import estimate_tokens
from graph_building.paths import FINDINGS_FILENAME, SECTION_LEDGER_FILENAME
from graph_building.run_state import (
    FINDINGS_STORE,
    LEDGER_STORE,
    NODE_HISTORY_STORE,
    RunState,
    discard_run_state,
    persist_run,
    replace_store,
    store_payload,
)
from kb.quote_spans import SectionRecord
from graph_building.runner import apply_fork
from graph_building.section_ledger import (
    CURRENT_SECTION_CAP,
    FINDING_LIMIT,
    HANDOFF_LINE_LIMIT,
    add_closed_section_nodes,
    choose_current_section_ids,
    get_ledger_tools,
    last_graph_write_line,
    latest_handoff,
    load_ledger,
    ready_to_finish_section_ids,
    render_handoff,
    render_ledger_view,
    render_open_work,
    write_handoff,
)
from run_records.context import bound_agent
from run_records.log import read_run_log

S1 = "Pkg/V1/1"
S2 = "Pkg/V1/2"
TEXT_A = "alpha marker is present in the first section."
TEXT_B = "beta marker is present in the second section."
REASON = "the later section is the one kept for this node"


def _lookup(known: set[str]):
    def lookup(section_id: str):
        if section_id in known:
            return {"text": "synthetic section"}
        return None

    return lookup


def _tools(tmp_path: Path, known: set[str] | None = None):
    items = get_ledger_tools(tmp_path, lookup=_lookup(known or {S1, S2}))
    return {item.name: item for item in items}


def _entry(tmp_path: Path, section_id: str) -> dict:
    sections = load_ledger(tmp_path)["sections"]
    return sections[section_id]


def _revisits(tmp_path: Path) -> list[dict]:
    return [row for row in read_run_log(tmp_path) if row.get("event") == "revisit"]


def test_status_digest_duplicate_question_and_revisit(tmp_path: Path):
    tools = _tools(tmp_path)
    unknown = tools["start_section"].invoke(
        {"section_id": "Pkg/missing", "questions": ["What is recorded?"]}
    )
    assert unknown.startswith("Error:")
    assert "Pkg/missing" in unknown
    assert "Allowed:" in unknown
    assert "ask_sections" in unknown

    started = tools["start_section"].invoke(
        {"section_id": S1, "questions": ["What is recorded?"]}
    )
    assert "in_progress" in started
    assert _entry(tmp_path, S1)["status"] == "in_progress"

    repeated = tools["record_answers"].invoke(
        {
            "section_id": S1,
            "answers": [
                {
                    "question": "what   is recorded?",
                    "answer": "found",
                    "finding": "A short finding.",
                },
                {
                    "question": "What is recorded?",
                    "answer": "not_found_here",
                },
            ],
        }
    )
    assert repeated.startswith("Error:")
    assert "already" in repeated
    assert _entry(tmp_path, S1)["questions"][0]["answer"] == ""

    answered = tools["record_answers"].invoke(
        {
            "section_id": S1,
            "answers": [
                {
                    "question": "  what   IS   recorded? ",
                    "answer": "found",
                    "finding": "A short finding.",
                }
            ],
        }
    )
    assert answered.startswith("Recorded")
    assert _entry(tmp_path, S1)["status"] == "in_progress"
    assert _entry(tmp_path, S1)["questions"][0]["answer"] == "found"

    again = tools["record_answers"].invoke(
        {
            "section_id": S1,
            "answers": [
                {"question": "What is recorded?", "answer": "not_found_here"},
            ],
        }
    )
    assert again.startswith("Error:")
    assert "already asked" in again

    conflict = tools["record_conflict"].invoke(
        {"section_id": S1, "summary": "Two statements differ.", "node_id": "dx_alpha"}
    )
    assert conflict.startswith("Recorded")
    assert _entry(tmp_path, S1)["status"] == "in_progress"

    too_long = json.loads(
        tools["finish_sections"].invoke(
            {
                "items": [
                    {
                        "section_id": S1,
                        "node_ids": ["dx_alpha"],
                        "digest": "one\ntwo\nthree",
                    }
                ]
            }
        )
    )
    assert too_long["results"][0]["ok"] is False
    assert "digest" in too_long["results"][0]["error"]
    assert "at most two" in too_long["results"][0]["error"]
    assert _entry(tmp_path, S1)["status"] == "in_progress"
    assert _entry(tmp_path, S1)["digest"] == ""

    done = json.loads(
        tools["finish_sections"].invoke(
            {
                "items": [
                    {
                        "section_id": S1,
                        "node_ids": ["dx_alpha"],
                        "digest": "First line.\nSecond line.",
                    }
                ]
            }
        )
    )
    assert done["results"][0]["ok"] is True
    assert "done" in done["results"][0]["message"]
    entry = _entry(tmp_path, S1)
    assert entry["status"] == "done"
    assert entry["digest"] == "First line.\nSecond line."
    assert entry["node_ids"] == ["dx_alpha"]
    view = render_ledger_view(tmp_path)
    assert view.splitlines()[0] == "Ledger:"
    assert view.splitlines()[1].startswith("Pkg: sections done=1 in_progress=0 failed=0")
    assert "undecided=" in view
    assert "First line" not in view

    failed = json.loads(
        tools["fail_sections"].invoke({"items": [{"section_id": S1, "reason": "too late"}]})
    )
    assert failed["results"][0]["ok"] is False
    assert _entry(tmp_path, S1)["status"] == "done"

    missing_reason = tools["revisit_section"].invoke(
        {"section_id": S1, "reason": "  ", "questions": ["What changed?"]}
    )
    assert missing_reason.startswith("Error:")
    assert "reason" in missing_reason
    assert _entry(tmp_path, S1)["revisit_count"] == 0
    assert _revisits(tmp_path) == []

    missing_questions = tools["revisit_section"].invoke(
        {"section_id": S1, "reason": "A later pass.", "questions": []}
    )
    assert missing_questions.startswith("Error:")
    assert "question" in missing_questions
    assert _revisits(tmp_path) == []

    duplicate = tools["revisit_section"].invoke(
        {
            "section_id": S1,
            "reason": "A later pass.",
            "questions": ["WHAT is recorded?"],
        }
    )
    assert duplicate.startswith("Error:")
    assert "already asked" in duplicate
    assert _entry(tmp_path, S1)["status"] == "done"
    assert _revisits(tmp_path) == []

    with bound_agent(tmp_path, agent_id="builder-v4", role="builder"):
        opened = tools["revisit_section"].invoke(
            {
                "section_id": S1,
                "reason": "A later pass found a new question.",
                "questions": ["What changed?"],
            }
        )
    assert "in_progress" in opened
    assert _entry(tmp_path, S1)["revisit_count"] == 1
    kinds = [visit["kind"] for visit in _entry(tmp_path, S1)["visits"]]
    assert kinds == ["first_ask", "finish", "revisit"]
    assert _entry(tmp_path, S1)["ask_count"] == 2
    logged = _revisits(tmp_path)
    assert len(logged) == 1
    assert logged[0]["agent_id"] == "builder-v4"
    assert logged[0]["section_id"] == S1
    assert logged[0]["reason"] == "A later pass found a new question."
    assert logged[0]["questions"] == ["What changed?"]
    assert "role" not in json.dumps(_entry(tmp_path, S1))

    tools["finish_sections"].invoke(
        {
            "items": [
                {"section_id": S1, "node_ids": ["dx_alpha"], "digest": "Updated line."}
            ]
        }
    )
    caller = tools["revisit_section"].invoke(
        {
            "section_id": S1,
            "reason": "The caller named an agent.",
            "questions": ["What remains open?"],
            "agent_id": "caller-9",
        }
    )
    assert "in_progress" in caller
    assert _revisits(tmp_path)[-1]["agent_id"] == "caller-9"
    assert _entry(tmp_path, S1)["revisit_count"] == 2
    assert [visit["kind"] for visit in _entry(tmp_path, S1)["visits"]] == [
        "first_ask",
        "finish",
        "revisit",
        "finish",
        "revisit",
    ]


def test_done_only_through_finish(tmp_path: Path):
    tools = _tools(tmp_path)
    tools["start_section"].invoke({"section_id": S1, "questions": ["What is recorded?"]})
    tools["record_answers"].invoke(
        {
            "section_id": S1,
            "answers": [{"question": "What is recorded?", "answer": "not_found_here"}],
        }
    )
    tools["record_conflict"].invoke({"section_id": S1, "summary": "Still open."})
    assert _entry(tmp_path, S1)["status"] == "in_progress"
    tools["fail_sections"].invoke(
        {"items": [{"section_id": S1, "reason": "Could not finish."}]}
    )
    assert _entry(tmp_path, S1)["status"] == "failed"
    restarted = tools["start_section"].invoke(
        {"section_id": S1, "questions": ["What is recorded?"]}
    )
    assert restarted.startswith("Error:")
    assert "already asked" in restarted
    tools["start_section"].invoke({"section_id": S1, "questions": ["What else is there?"]})
    assert _entry(tmp_path, S1)["status"] == "in_progress"
    tools["finish_sections"].invoke(
        {
            "items": [
                {"section_id": S1, "node_ids": [], "digest": "Nothing to store."}
            ]
        }
    )
    assert _entry(tmp_path, S1)["status"] == "done"


def test_add_closed_section_nodes_unions_on_done_and_skips_in_progress(tmp_path: Path):
    tools = _tools(tmp_path)
    tools["start_section"].invoke({"section_id": S1, "questions": ["What is recorded?"]})
    assert add_closed_section_nodes(tmp_path, S1, ["dx_alpha"]) is None
    assert _entry(tmp_path, S1)["node_ids"] == []
    tools["finish_sections"].invoke(
        {
            "items": [
                {"section_id": S1, "node_ids": [], "digest": "Nothing to store."}
            ]
        }
    )
    first = add_closed_section_nodes(tmp_path, S1, ["dx_alpha"])
    assert first == "Updated closed section Pkg/V1/1. Nodes: dx_alpha."
    assert _entry(tmp_path, S1)["node_ids"] == ["dx_alpha"]
    again = add_closed_section_nodes(tmp_path, S1, ["dx_alpha", "dx_beta"])
    assert again == "Updated closed section Pkg/V1/1. Nodes: dx_alpha, dx_beta."
    assert _entry(tmp_path, S1)["node_ids"] == ["dx_alpha", "dx_beta"]
    assert add_closed_section_nodes(tmp_path, "Pkg/missing", ["dx_alpha"]) is None


def test_conflict_pointer_on_resolve_and_not_on_noop(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "graph_building.node_history.git_snapshot",
        lambda: {"commit": "abc123", "dirty": False},
    )
    texts: dict[str, str] = {}

    def lookup(section_id: str):
        body = texts.get(section_id)
        if body is None:
            return None
        return SectionRecord(section_id=section_id, text=body, source_version="2018")

    kg = GraphBuilder()
    kg.set_persist_quotes(False)
    kg.set_section_record_lookup(lookup)
    texts[S1] = TEXT_A
    message = kg.define_diagnosis_node(
        "dx_alpha",
        "old criterion",
        [S1],
        quote={
            "text": TEXT_A,
            "source_id": "Guideline",
            "source_version": "2018",
            "section_id": S1,
            "section": "Synthetic",
            "start": 0,
            "end": len(TEXT_A),
            "span_kind": "verbatim",
        },
        Name="Alpha",
    )
    assert message.startswith("Diagnosis"), message
    texts[S2] = TEXT_B
    history = NodeHistoryLog(tmp_path, agent_name="ShouldNotAppear")
    history.bind_sections(lookup)
    graph_tools = {item.name: item for item in get_history_graph_tools(kg, history, tmp_path)}
    ledger = _tools(tmp_path)
    for section_id in (S1, S2):
        assert not ledger["start_section"].invoke(
            {"section_id": section_id, "questions": ["What does this section state?"]}
        ).startswith("Error:")
    ledger["record_conflict"].invoke(
        {"section_id": S1, "summary": "Two statements differ.", "node_id": "dx_alpha"}
    )
    ledger["record_conflict"].invoke(
        {"section_id": S1, "summary": "Another node is untouched.", "node_id": "dx_other"}
    )
    quotes = [
        {
            "text": TEXT_A,
            "source_id": "Guideline",
            "source_version": "2018",
            "section_id": S1,
            "section": "Synthetic",
            "start": 0,
            "end": len(TEXT_A),
            "span_kind": "verbatim",
        },
        {
            "text": TEXT_B,
            "source_id": "Companion",
            "source_version": "2018",
            "section_id": S2,
            "section": "Synthetic",
            "start": 0,
            "end": len(TEXT_B),
            "span_kind": "verbatim",
        },
    ]
    rejected = graph_tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": quotes,
            "outcome": {"kind": "rejected"},
            "reason": REASON,
        }
    )
    assert rejected.startswith("No change")
    assert history.entries() == []
    assert _entry(tmp_path, S1)["conflict_pointers"] == []
    assert len(_entry(tmp_path, S1)["open_conflicts"]) == 2

    kept = graph_tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": quotes,
            "outcome": {"kind": "one_kept", "criterion": "kept marker", "quote_index": 0},
            "reason": REASON,
        }
    )
    assert not kept.startswith("Error:"), kept
    assert not kept.startswith("No change"), kept
    assert history.entries()[0]["entry_id"] == "h1"
    for section_id in (S1, S2):
        pointers = _entry(tmp_path, section_id)["conflict_pointers"]
        assert pointers == [{"entry_id": "h1", "node_id": "dx_alpha"}]
    open_nodes = {item["node_id"] for item in _entry(tmp_path, S1)["open_conflicts"]}
    assert open_nodes == {"dx_other"}
    from graph_building.section_ledger import read_entry

    detailed = json.loads(read_entry(tmp_path, S1))
    assert detailed["conflict_pointers"] == [{"entry_id": "h1", "node_id": "dx_alpha"}]
    assert "ShouldNotAppear" not in json.dumps(store_payload(tmp_path, NODE_HISTORY_STORE))

    noop = graph_tools["resolve_conflict"].invoke(
        {
            "node_id": "dx_alpha",
            "quotes": quotes,
            "outcome": {"kind": "one_kept", "criterion": "kept marker", "quote_index": 0},
            "reason": REASON,
        }
    )
    assert noop.startswith("No change")
    assert len(history.entries()) == 1
    for section_id in (S1, S2):
        assert _entry(tmp_path, section_id)["conflict_pointers"] == [
            {"entry_id": "h1", "node_id": "dx_alpha"}
        ]


def test_fork_copies_the_ledger(tmp_path: Path):
    parent = tmp_path / "runs" / "parent"
    parent.mkdir(parents=True)
    graph = GraphBuilder()
    state = RunState.load(parent)
    state.attach_graph(graph)
    ledger = {
        "schema_version": 1,
        "sections": {S1: {"section_id": S1, "status": "done", "digest": "Kept."}},
    }
    replace_store(parent, LEDGER_STORE, ledger)
    persist_run(parent, label="seed")
    discard_run_state(parent)
    assert str(SECTION_LEDGER_FILENAME) in set(ARTIFACTS.values())

    copied = tmp_path / "copied"
    copy_continuation_artifacts(parent, copied, skip=("messages.json",), status="forked")
    assert not (copied / SECTION_LEDGER_FILENAME).exists()
    assert store_payload(copied, LEDGER_STORE)["sections"][S1]["status"] == "done"
    discard_run_state(copied)

    child = tmp_path / "runs" / "child"
    child.mkdir()
    child_graph = GraphBuilder()
    checkpoints = CheckpointManager(
        run_path=child,
        kg_builder=child_graph,
        memory_file=child / "memory.json",
        agent_name="V4",
    )
    apply_fork(
        child_graph,
        checkpoints,
        "parent",
        child,
        catalog=SourceCatalog(documents_root=tmp_path, files=[]),
        runs_dir=tmp_path / "runs",
    )
    assert not (child / SECTION_LEDGER_FILENAME).exists()
    assert load_ledger(child)["sections"][S1]["status"] == "done"
    discard_run_state(child)


def test_write_handoff_rejects_empty_fields_and_stores_a_sequence(tmp_path: Path):
    assert latest_handoff(tmp_path) is None
    assert "write_handoff" in _tools(tmp_path)

    missing_plan = write_handoff(tmp_path, "", "Finish the section.", ["none"])
    assert missing_plan.startswith("Error:")
    assert "plan" in missing_plan
    assert "Allowed:" in missing_plan
    blank_plan = write_handoff(tmp_path, "   ", "Finish the section.", ["none"])
    assert blank_plan.startswith("Error:")
    assert "plan" in blank_plan

    missing_step = write_handoff(tmp_path, "Keep this plan.", "", ["none"])
    assert missing_step.startswith("Error:")
    assert "next_step" in missing_step
    assert "Allowed:" in missing_step
    blank_step = write_handoff(tmp_path, "Keep this plan.", "  ", ["none"])
    assert blank_step.startswith("Error:")
    assert "next_step" in blank_step

    missing_leanings = write_handoff(tmp_path, "Keep this plan.", "Finish the section.", [])
    assert missing_leanings.startswith("Error:")
    assert "open_leanings" in missing_leanings
    assert '["none"]' in missing_leanings
    assert "Allowed:" in missing_leanings
    absent_leanings = write_handoff(tmp_path, "Keep this plan.", "Finish the section.", None)
    assert absent_leanings.startswith("Error:")
    assert "open_leanings" in absent_leanings
    empty_item = write_handoff(tmp_path, "Keep this plan.", "Finish the section.", ["", "keep"])
    assert empty_item.startswith("Error:")
    assert "open_leanings" in empty_item
    too_long = write_handoff(
        tmp_path,
        "p" * (HANDOFF_LINE_LIMIT + 1),
        "Finish the section.",
        ["none"],
    )
    assert too_long.startswith("Error:")
    assert "plan" in too_long
    assert not (tmp_path / SECTION_LEDGER_FILENAME).exists()
    assert [row for row in read_run_log(tmp_path) if row.get("event") == "handoff_written"] == []

    recorded = write_handoff(
        tmp_path,
        "  Keep this plan. ",
        "Finish the section.",
        ["which name to keep", "none"],
    )
    assert recorded == "Recorded hand-off 1."
    payload = store_payload(tmp_path, LEDGER_STORE)
    note = payload["handoffs"][0]
    assert note["sequence"] == 1
    assert note["plan"] == "Keep this plan."
    assert note["next_step"] == "Finish the section."
    assert note["open_leanings"] == ["which name to keep", "none"]
    assert str(note["written_at"]).endswith("+00:00")
    assert "sections" in payload
    latest = latest_handoff(tmp_path)
    assert latest is not None
    assert latest["sequence"] == 1
    text = render_handoff(latest)
    assert text.startswith("Hand-off note written before the context reset:")
    assert "Plan: Keep this plan." in text
    assert "Next step: Finish the section." in text
    assert "Open leanings:" in text
    assert "- which name to keep" in text

    tool_text = _tools(tmp_path)["write_handoff"].invoke(
        {"plan": "Second plan.", "next_step": "Second step.", "open_leanings": ["none"]}
    )
    assert tool_text == "Recorded hand-off 2."
    assert latest_handoff(tmp_path)["sequence"] == 2
    events = [row for row in read_run_log(tmp_path) if row.get("event") == "handoff_written"]
    assert [row["sequence"] for row in events] == [1, 2]


def _write_ledger(tmp_path: Path, sections: dict) -> None:
    payload = {"schema_version": 1, "sections": sections}
    replace_store(tmp_path, LEDGER_STORE, payload)


def test_render_open_work_lists_open_sections_and_undecided_findings(tmp_path: Path):
    empty = render_open_work(tmp_path)
    assert "Current sections: none." in empty
    assert "Ready to finish: none." in empty
    _write_ledger(
        tmp_path,
        {
            "Pkg/C": {
                "status": "done",
                "questions": [{"question": "Done but blank?", "answer": ""}],
                "open_conflicts": [],
            },
            "Pkg/D": {
                "status": "failed",
                "questions": [{"question": "Failed blank?", "answer": ""}],
                "open_conflicts": [],
            },
        },
    )
    closed = render_open_work(tmp_path)
    assert "Current sections: none." in closed
    assert "Ready to finish: none." in closed

    _write_ledger(
        tmp_path,
        {
            "Pkg/A": {
                "status": "pending",
                "questions": [{"question": "Not started?", "answer": ""}],
                "open_conflicts": [{"id": "c0", "summary": "Pending clash.", "node_id": ""}],
            },
            "Pkg/B": {
                "status": "in_progress",
                "questions": [
                    {"question": "Still open?", "answer": "", "finding": ""},
                    {"question": "Already answered?", "answer": "found", "finding": "yes"},
                    {"question": "Missing here?", "answer": "not_found_here", "finding": ""},
                    {"question": "Blank answer?", "answer": "   ", "finding": ""},
                    {"question": "   ", "answer": "", "finding": ""},
                ],
                "open_conflicts": [
                    {"id": "c1", "summary": "Two labels.", "node_id": "n9"},
                    {"id": "c2", "summary": "  ", "node_id": ""},
                ],
            },
            "Pkg/C": {
                "status": "done",
                "questions": [{"question": "Done but blank?", "answer": ""}],
                "open_conflicts": [
                    {"id": "c3", "summary": "Left open.", "node_id": ""},
                    {"id": "c4", "summary": "", "node_id": "n-only"},
                ],
            },
            "Pkg/D": {
                "status": "failed",
                "questions": [{"question": "Failed blank?", "answer": ""}],
                "open_conflicts": [],
            },
            "Pkg/E": {"status": "pending"},
        },
    )
    text = render_open_work(tmp_path)
    assert "Current sections:" in text
    assert "Pkg/B in_progress" in text
    assert "Pkg/B question: Still open?" in text
    assert "Pkg/B question: Blank answer?" in text
    assert "Pkg/B conflict: n9: Two labels." in text
    current = text.split("Blocking closure:")[0]
    assert "Pkg/A pending" not in current
    assert "Pkg/E pending" not in current
    assert "Ready to finish: none." in text

    long_question = "alpha\nbeta " + ("q" * (FINDING_LIMIT + 50))
    collapsed = " ".join(long_question.split())
    clipped = collapsed[: FINDING_LIMIT - 3].rstrip() + "..."
    _write_ledger(
        tmp_path,
        {
            "Pkg/B": {
                "status": "in_progress",
                "questions": [{"question": long_question, "answer": ""}],
                "open_conflicts": [],
            }
        },
    )
    text = render_open_work(tmp_path)
    question_lines = [line for line in text.splitlines() if line.startswith("Pkg/B question:")]
    assert question_lines == [f"Pkg/B question: {clipped}"]
    assert len(clipped) == FINDING_LIMIT
    assert "alpha beta" in clipped

    (tmp_path / SECTION_LEDGER_FILENAME).write_text("{", encoding="utf-8")
    text = render_open_work(tmp_path)
    assert "Current sections:" in text
    assert "unavailable" not in text.lower()


def _write_findings(tmp_path: Path, rows: list[dict]) -> None:
    findings = {}
    for row in rows:
        fid = str(row["id"])
        findings[fid] = {
            "id": fid,
            "section_id": row["section_id"],
            "statement": row.get("statement") or "",
            "relation": row.get("relation") or "",
            "target": row.get("target") or "",
            "decision": row.get("decision") or "",
            "decision_target": row.get("decision_target") or "",
        }
    replace_store(
        tmp_path,
        FINDINGS_STORE,
        {"schema_version": 1, "next_worker": 1, "findings": findings, "sections": {}},
    )


def test_current_sections_prefer_partly_decided_in_ledger_order(tmp_path: Path):
    _write_ledger(
        tmp_path,
        {
            "SrcA/V1/1": {"status": "in_progress", "questions": [], "open_conflicts": []},
            "SrcA/V1/2": {"status": "in_progress", "questions": [], "open_conflicts": []},
            "SrcA/V1/3": {"status": "in_progress", "questions": [], "open_conflicts": []},
            "SrcB/V1/1": {"status": "in_progress", "questions": [], "open_conflicts": []},
            "SrcB/V1/2": {"status": "done", "questions": [], "open_conflicts": []},
        },
    )
    _write_findings(
        tmp_path,
        [
            {"id": "w1/f1", "section_id": "SrcA/V1/1", "statement": "alpha-one"},
            {"id": "w1/f2", "section_id": "SrcA/V1/1", "statement": "alpha-two"},
            {"id": "w2/f1", "section_id": "SrcA/V1/2", "statement": "beta-one", "decision": "created"},
            {"id": "w2/f2", "section_id": "SrcA/V1/2", "statement": "beta-two"},
            {"id": "w3/f1", "section_id": "SrcA/V1/3", "statement": "gamma-one"},
            {"id": "w4/f1", "section_id": "SrcB/V1/1", "statement": "delta-one", "decision": "created"},
            {"id": "w4/f2", "section_id": "SrcB/V1/1", "statement": "delta-two"},
            {"id": "w4/f3", "section_id": "SrcB/V1/1", "statement": "delta-three"},
        ],
    )
    chosen = choose_current_section_ids(tmp_path)
    assert chosen == ["SrcA/V1/2", "SrcB/V1/1", "SrcA/V1/1"]
    assert len(chosen) == CURRENT_SECTION_CAP
    text = render_open_work(tmp_path)
    assert "SrcA/V1/2 in_progress (1/2 findings decided)" in text
    assert "w2/f2: beta-two [undecided]" in text
    assert "w2/f1:" not in text
    assert "SrcA/V1/3" not in text.split("Blocking closure:")[0]
    assert "Ready to finish: none." in text


def test_ready_to_finish_lists_in_progress_sections_with_all_findings_decided(tmp_path: Path):
    _write_ledger(
        tmp_path,
        {
            "SrcA/V1/1": {"status": "in_progress", "questions": [], "open_conflicts": []},
            "SrcA/V1/2": {"status": "in_progress", "questions": [], "open_conflicts": []},
            "SrcA/V1/3": {"status": "done", "questions": [], "open_conflicts": []},
            "SrcA/V1/4": {"status": "in_progress", "questions": [], "open_conflicts": []},
        },
    )
    _write_findings(
        tmp_path,
        [
            {"id": "w1/f1", "section_id": "SrcA/V1/1", "decision": "created"},
            {"id": "w1/f2", "section_id": "SrcA/V1/1", "decision": "rejected"},
            {"id": "w2/f1", "section_id": "SrcA/V1/2", "statement": "still-open"},
            {"id": "w3/f1", "section_id": "SrcA/V1/3", "decision": "created"},
            {"id": "w4/f1", "section_id": "SrcA/V1/4", "decision": "related"},
        ],
    )
    assert ready_to_finish_section_ids(tmp_path) == ["SrcA/V1/1", "SrcA/V1/4"]
    text = render_open_work(tmp_path)
    assert "Ready to finish: SrcA/V1/1, SrcA/V1/4" in text
    assert "SrcA/V1/2 in_progress" in text
    assert "w2/f1: still-open [undecided]" in text


def test_current_sections_include_existing_graph_node_labels(tmp_path: Path):
    from types import SimpleNamespace

    import networkx as nx

    _write_ledger(
        tmp_path,
        {
            "SrcA/V1/1": {
                "status": "in_progress",
                "node_ids": ["stale_id"],
                "questions": [],
                "open_conflicts": [],
            }
        },
    )
    _write_findings(
        tmp_path,
        [
            {
                "id": "w1/f1",
                "section_id": "SrcA/V1/1",
                "statement": "pattern-one",
                "target": "st_node",
            }
        ],
    )
    graph = nx.DiGraph()
    graph.add_node("st_node", Name="ST Node", sources=["SrcA/V1/1"])
    graph.add_node("other_node", Name="Other", sources=["SrcA/V1/9"])
    text = render_open_work(tmp_path, graph=SimpleNamespace(G=graph))
    assert "w1/f1: pattern-one [undecided]" in text
    assert 'st_node (ST Node)' in text or "st_node (ST Node)" in text
    assert "other_node" not in text
    assert "stale_id" not in text


def test_last_graph_write_line_uses_committed_propose_tree_turn(tmp_path: Path):
    from run_records.names import RUN_LOG_FILENAME

    assert last_graph_write_line(tmp_path) == "Last graph write: none"
    rows = [
        {
            "event": "tool_call",
            "tool": "propose_tree",
            "parent_id": None,
            "turn": 4,
            "result_summary": "Wrote 2 nodes, modified 0, 1 edges.",
        },
        {
            "event": "tool_call",
            "tool": "propose_tree",
            "parent_id": None,
            "turn": 7,
            "result_summary": "Nothing written. Draft kept (3 nodes).",
        },
        {
            "event": "tool_call",
            "tool": "propose_tree",
            "parent_id": "worker-1",
            "turn": 9,
            "result_summary": "Wrote 1 nodes, modified 0, 0 edges.",
        },
        {
            "event": "tool_call",
            "tool": "propose_tree",
            "parent_id": None,
            "turn": 11,
            "result_summary": "Wrote 4 nodes, modified 1, 2 edges.",
        },
    ]
    (tmp_path / RUN_LOG_FILENAME).write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    assert last_graph_write_line(tmp_path) == "Last graph write: turn 11"


def test_ledger_counts_per_source_file(tmp_path: Path):
    _write_ledger(
        tmp_path,
        {
            "SrcA/V1/1": {"status": "done", "questions": [], "open_conflicts": []},
            "SrcA/V1/2": {"status": "in_progress", "questions": [], "open_conflicts": []},
            "SrcA/V1/3": {"status": "failed", "questions": [], "open_conflicts": []},
            "SrcA/V1/4": {"status": "pending", "questions": [], "open_conflicts": []},
            "SrcB/V1/1": {"status": "in_progress", "questions": [], "open_conflicts": []},
        },
    )
    _write_findings(
        tmp_path,
        [
            {"id": "w1/f1", "section_id": "SrcA/V1/1", "decision": "created"},
            {"id": "w2/f1", "section_id": "SrcA/V1/2", "decision": "merged_into"},
            {"id": "w2/f2", "section_id": "SrcA/V1/2"},
            {"id": "w3/f1", "section_id": "SrcA/V1/3", "decision": "rejected"},
            {"id": "w4/f1", "section_id": "SrcB/V1/1", "decision": "related"},
        ],
    )
    view = render_ledger_view(tmp_path)
    assert view.splitlines()[0] == "Ledger:"
    assert (
        "SrcA: sections done=1 in_progress=1 failed=1 pending=1; "
        "findings created=1 linked=1 rejected=1 undecided=1"
    ) in view
    assert "SrcB: sections done=0 in_progress=1 failed=0; findings created=0 linked=1 rejected=0 undecided=0" in view
    assert "merged_into" not in view


def test_synthetic_run_shaped_ledger_fits_in_8k_tokens(tmp_path: Path):
    from graph_building.context_editing import ContextEditingMiddleware

    files = ["SrcA", "SrcB", "SrcC", "SrcD"]
    per_file = [20, 15, 61, 62]
    sections: dict[str, dict] = {}
    rows: list[dict] = []
    finding_n = 0
    section_n = 0
    for file_name, count in zip(files, per_file, strict=True):
        for index in range(count):
            section_n += 1
            section_id = f"{file_name}/V1/{index}"
            if index == 0:
                status = "done"
            elif index == 1:
                status = "failed"
            else:
                status = "in_progress"
            sections[section_id] = {
                "status": status,
                "questions": [],
                "open_conflicts": [],
            }
            quota = 5 if status == "in_progress" else 2
            for local in range(quota):
                if finding_n >= 707:
                    break
                finding_n += 1
                decision = ""
                if status == "done":
                    decision = "created"
                elif status == "failed":
                    decision = "rejected"
                elif local == 0 and index % 7 == 0:
                    decision = "created"
                rows.append(
                    {
                        "id": f"w{finding_n:03d}/f1",
                        "section_id": section_id,
                        "statement": "",
                        "decision": decision,
                    }
                )
    while finding_n < 707:
        finding_n += 1
        rows.append(
            {
                "id": f"w{finding_n:03d}/f1",
                "section_id": "SrcD/V1/61",
                "statement": "",
                "decision": "",
            }
        )
    assert len(sections) == 158
    assert len(rows) == 707
    _write_ledger(tmp_path, sections)
    _write_findings(tmp_path, rows)
    middleware = ContextEditingMiddleware(tmp_path, inject_status=True)
    text = middleware._state_text()
    assert estimate_tokens(len(text)) <= 8000
    assert "Current sections:" in text
    assert "Ledger:" in text
    assert "Last graph write:" in text
    assert "SrcA:" in text
    assert "SrcD:" in text
