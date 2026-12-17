"""V5 lead and short-lived section workers. No model calls."""

from __future__ import annotations

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from ecgpipeline.paths import AGENTS_DIR
from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.continuation import ARTIFACTS, copy_continuation_artifacts
from graph_building.corpus import SourceCatalog
from graph_building.control import request_stop
from graph_building.global_rules import get_global_rule_tools, record_rule
from graph_building.lead_worker import (
    ask_sections,
    build_briefing,
    decide_finding,
    expand_finding_ids,
    fail_section,
    fail_sections,
    finish_section,
    format_worker_id,
    make_worker_tools,
    namespaced_finding_id,
    validate_finalize,
    validate_finding,
    wrap_graph_writes,
    _accepted_kwarg_names,
    _default_runner,
    _TOP_QUOTE_FIELD,
)
from graph_building.history_wrap import get_history_graph_tools
from kb.quote_spans import SectionRecord, spans_from
from graph_building.node_history import NodeHistoryLog
from graph_building.paths import GLOBAL_RULES_FILENAME, PLAYBOOK_FILENAME
from graph_building.runner import _load_agent_module
from graph_building.run_state import FINDINGS_STORE, get_run_state, replace_store, store_payload
from graph_building.section_ledger import load_ledger, record_conflict, start_section
from graph_building.tool_catalog import catalog_for_agent
from graph_building.tool_schema import apply_v5_tool_contracts, tool_json_schema
from graph_building.workers import load_worker_events
from run_records.context import bound_agent
from run_records.log import read_run_log

V5 = AGENTS_DIR / "V5"
SID = "book/v9/1"
SID_B = "book/v9/2"
SID_ESC = "esc/v2023/1"
SID_BOOK_V10 = "book/v10/1"
BODY = "AAAAQUOTEBODYTOKENBBBB"
QUOTE = "QUOTEBODYTOKEN"
VERSION = "v9"
CLAIM = "The section states a criterion that conflicts with the stored node."
NODE = "zedq_node"


def _record(section_id: str, heading: str = "Short heading", text: str = BODY) -> dict:
    return {
        "text": text,
        "source_version": VERSION,
        "source_id": section_id.split("/")[0],
        "section": heading,
    }


def _lookup(records: dict[str, dict]):
    def lookup(section_id: str):
        return records.get(str(section_id))

    lookup.section_ids = list(records)
    return lookup


def _accepting_judge(_claim: str, _quotes: list[str]) -> dict:
    return {"supported": True, "reason": "quotes support the claim"}


def _tools(tool_list) -> dict:
    return {item.name: item for item in tool_list}


def _attached_zedq_graph(run_path: Path) -> GraphBuilder:
    """The run's builder is attached to its RunState; a worker snapshot reads the committed graph there."""
    graph = _zedq_graph()
    get_run_state(run_path).attach_graph(graph)
    return graph


def _zedq_graph() -> GraphBuilder:
    graph = GraphBuilder()
    graph.G.add_node(
        NODE,
        Name="Zedqnode Pattern",
        type="ECG",
        formula="zedq_feature > 1",
        description="A shared criterion for this pattern.",
        value="zedq-value",
    )
    return graph


def _questions() -> list[str]:
    return ["What criterion does this section state?"]


def _question_request(section_id: str, question: str, node_ids: list[str] | None = None) -> dict:
    row: dict = {"question": question}
    if node_ids:
        row["node_ids"] = node_ids
    return {"section_id": section_id, "questions": [row]}


def _accepted_id(result: str) -> str:
    assert str(result).startswith("Accepted "), result
    return str(result).split()[-1].rstrip(".")


def _not_found_runner(digest: str = "Nothing in this section."):
    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        tools["finalize"].invoke(
            {
                "digest": digest,
                "answers": {question: "not_found_here" for question in kwargs["questions"]},
            }
        )

    return runner


def _conflict_runner():
    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        finding_id = _accepted_id(
            tools["submit_finding"].invoke(
                {
                    "claim": CLAIM,
                    "quotes": [QUOTE],
                    "relation": "conflicts_with",
                    "node_id": NODE,
                }
            )
        )
        tools["finalize"].invoke(
            {
                "digest": "One conflicting criterion.",
                "answers": {kwargs["questions"][0]: [finding_id]},
                "pointers": ["A nearby section was not opened."],
            }
        )

    return runner


def test_finding_without_quotes_is_rejected():
    lookup = _lookup({SID: _record(SID)})
    result = validate_finding(
        "A criterion is stated.",
        [],
        section_id=SID,
        lookup=lookup,
    )
    assert isinstance(result, str)
    assert result.startswith("Error:")
    assert "quotes" in result
    assert "empty" in result


def test_bad_quote_names_the_field_and_the_reason():
    lookup = _lookup({SID: _record(SID)})
    result = validate_finding(
        "A criterion is stated.",
        ["this quote is not in the zedq section"],
        section_id=SID,
        lookup=lookup,
    )
    assert isinstance(result, str)
    assert "quotes" in result
    assert "not found" in result


def test_relation_without_a_target_is_rejected():
    lookup = _lookup({SID: _record(SID)})
    result = validate_finding(
        "This adds a detail to a stored node.",
        [QUOTE],
        section_id=SID,
        lookup=lookup,
        named_node_ids={NODE},
        relation="adds_to",
    )
    assert isinstance(result, str)
    assert "node_id" in result
    assert "no node_id" in result


def test_every_question_needs_an_answer():
    first = "What criterion does this section state?"
    second = "What exception does this section state?"
    result = validate_finalize(
        digest="One question answered.",
        answers={first: "not_found_here"},
        pointers=[],
        questions=[first, second],
        finding_ids=set(),
    )
    assert isinstance(result, str)
    assert second in result
    assert "has no answer" in result


def test_found_and_not_found_reach_the_ledger_without_quote_text(tmp_path: Path):
    lookup = _lookup({SID: _record(SID), SID_B: _record(SID_B)})
    found_q = "What criterion does this section state?"
    missing_q = "What other criterion does this section state?"

    def runner(**kwargs):
        if kwargs["section_id"] == SID:
            return _conflict_runner()(**kwargs)
        return _not_found_runner()(**kwargs)

    raw = ask_sections(
        tmp_path,
        [
            _question_request(SID, found_q, [NODE]),
            {"section_id": SID_B, "questions": [missing_q]},
        ],
        lookup=lookup,
        worker_runner=runner,
        graph=_zedq_graph(),
        finding_judge=_accepting_judge,
        max_parallel_workers=2,
    )
    payload = json.loads(raw)
    assert [row["ok"] for row in payload["results"]] == [True, True]
    assert BODY not in raw
    found_row = payload["results"][0]
    assert found_row["findings"][0]["relation"] == "conflicts_with"
    assert found_row["findings"][0]["target"] == NODE
    assert "spans" not in found_row["findings"][0]
    assert "quote_preview" not in found_row["findings"][0]
    ledger = load_ledger(tmp_path)
    found = ledger["sections"][SID]["questions"][0]
    assert found["answer"] == "found"
    assert found["finding_ids"] == [namespaced_finding_id(format_worker_id(1), "f1")]
    assert found.get("finding") in {"", None}
    assert ledger["sections"][SID]["open_conflicts"][0]["node_id"] == NODE
    missing = ledger["sections"][SID_B]["questions"][0]
    assert missing["answer"] == "not_found_here"
    assert missing.get("finding_ids") in ([], None)
    stored = store_payload(tmp_path, FINDINGS_STORE)
    stored_id = namespaced_finding_id(format_worker_id(1), "f1")
    assert stored["findings"][stored_id]["spans"][0]["text"] == QUOTE
    spans = expand_finding_ids(tmp_path, [stored_id])
    assert isinstance(spans, list)
    assert spans[0]["text"] == QUOTE
    assert spans[0]["start"] == 4
    assert spans[0]["end"] == 18
    assert "findings.json" in ARTIFACTS.values()


def test_duplicate_question_starts_a_fresh_worker_with_earlier_findings(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What criterion does this section state?"
    calls: list[str] = []
    messages: list[str] = []

    def runner(**kwargs):
        calls.append(kwargs["section_id"])
        messages.append(str(kwargs.get("message") or ""))
        return _not_found_runner()(**kwargs)

    first = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID, "questions": [question]}],
            lookup=lookup,
            worker_runner=runner,
            graph=None,
        )
    )
    assert first["results"][0]["ok"] is True
    second = json.loads(
        ask_sections(
            tmp_path,
            [{"section_id": SID, "questions": [question]}],
            lookup=lookup,
            worker_runner=runner,
            graph=None,
        )
    )
    assert second["results"][0]["ok"] is True
    assert "cached" not in second["results"][0]
    assert "already asked" not in json.dumps(second)
    assert calls == [SID, SID]
    assert "Answers by an earlier worker" in messages[1]
    assert question in messages[1]


def test_revisit_of_a_done_section_needs_a_reason_and_logs(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What criterion does this section state?"
    digest = "Nothing in this section."
    runner = _not_found_runner(digest=digest)

    with bound_agent(tmp_path, agent_id="lead-1", role="lead"):
        opened = json.loads(
            ask_sections(
                tmp_path,
                [{"section_id": SID, "questions": [question]}],
                lookup=lookup,
                worker_runner=runner,
                graph=None,
            )
        )
        assert opened["results"][0]["ok"] is True
        finished = finish_section(tmp_path, SID, [], "")
        assert finished.startswith("Finished")
        assert load_ledger(tmp_path)["sections"][SID]["digest"] == digest
        no_reason = json.loads(
            ask_sections(
                tmp_path,
                [{"section_id": SID, "questions": ["What exception was added?"]}],
                lookup=lookup,
                worker_runner=runner,
                graph=None,
            )
        )
        assert no_reason["results"][0]["ok"] is False
        assert "reason" in no_reason["results"][0]["error"]
        no_questions = json.loads(
            ask_sections(
                tmp_path,
                [{"section_id": SID, "reason": "A later edition may differ."}],
                lookup=lookup,
                worker_runner=runner,
                graph=None,
            )
        )
        assert no_questions["results"][0]["ok"] is False
        assert "questions" in no_questions["results"][0]["error"]
        assert [row for row in read_run_log(tmp_path) if row.get("event") == "revisit"] == []
        revisited = json.loads(
            ask_sections(
                tmp_path,
                [
                    {
                        "section_id": SID,
                        "reason": "A later edition may differ.",
                        "questions": ["What exception was added?"],
                    }
                ],
                lookup=lookup,
                worker_runner=runner,
                graph=None,
            )
        )
        assert revisited["results"][0]["ok"] is True
    revisits = [row for row in read_run_log(tmp_path) if row.get("event") == "revisit"]
    assert len(revisits) == 1
    assert revisits[0]["agent_id"] == "lead-1"
    assert revisits[0]["section_id"] == SID
    assert revisits[0]["reason"] == "A later edition may differ."
    assert revisits[0]["questions"] == ["What exception was added?"]


def test_worker_tool_calls_log_the_worker_and_the_lead(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})

    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        finding_id = _accepted_id(
            tools["submit_finding"].invoke({"claim": "The section names a zedq token.", "quotes": [QUOTE]})
        )
        tools["finalize"].invoke(
            {
                "digest": "One finding.",
                "answers": {kwargs["questions"][0]: [finding_id]},
            }
        )

    with bound_agent(tmp_path, agent_id="lead-1", role="lead"):
        result = json.loads(
            ask_sections(
                tmp_path,
                [{"section_id": SID, "questions": ["What criterion does this section state?"]}],
                lookup=lookup,
                worker_runner=runner,
                graph=None,
                finding_judge=_accepting_judge,
            )
        )
    assert result["results"][0]["ok"] is True
    calls = [
        row
        for row in read_run_log(tmp_path)
        if row.get("event") == "tool_call" and row.get("tool") == "submit_finding"
    ]
    assert len(calls) == 1
    assert calls[0]["agent_id"].startswith("worker-")
    assert calls[0]["parent_id"] == "lead-1"
    assert calls[0]["role"] == "worker"


def test_relation_decision_logs_the_hint_and_the_decision(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What detail does this section add?"

    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        finding_id = _accepted_id(
            tools["submit_finding"].invoke(
                {
                    "claim": "The section adds a detail to the stored node.",
                    "quotes": [QUOTE],
                    "relation": "adds_to",
                    "node_id": NODE,
                }
            )
        )
        tools["finalize"].invoke(
            {
                "digest": "One added detail.",
                "answers": {kwargs["questions"][0]: [finding_id]},
            }
        )

    with bound_agent(tmp_path, agent_id="lead-1", role="lead"):
        opened = json.loads(
            ask_sections(
                tmp_path,
                [_question_request(SID, question, [NODE])],
                lookup=lookup,
                worker_runner=runner,
                graph=_zedq_graph(),
                finding_judge=_accepting_judge,
            )
        )
        assert opened["results"][0]["ok"] is True
        finding_id = namespaced_finding_id(format_worker_id(1), "f1")
        message = decide_finding(tmp_path, finding_id, "merged_into", "other_node")
    assert message.startswith("Decided")
    rows = [row for row in read_run_log(tmp_path) if row.get("event") == "relation_decision"]
    assert len(rows) == 1
    assert rows[0]["hint"] == "adds_to"
    assert rows[0]["hint_target"] == NODE
    assert rows[0]["decision"] == "merged_into"
    assert rows[0]["decision_target"] == "other_node"
    assert rows[0]["hint_agent_id"].startswith("worker-")
    assert rows[0]["decision_agent_id"] == "lead-1"
    assert rows[0]["finding_id"] == namespaced_finding_id(format_worker_id(1), "f1")


def test_finish_section_waits_until_every_finding_is_decided(tmp_path: Path):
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
    refused = finish_section(tmp_path, SID, [NODE], "")
    assert refused.startswith("Error:")
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    assert "undecided" in refused
    assert finding_id in refused
    assert CLAIM in refused
    assert "finish_sections" in refused
    assert load_ledger(tmp_path)["sections"][SID]["status"] == "in_progress"
    assert decide_finding(tmp_path, finding_id, "conflict_resolved", NODE).startswith("Decided")
    finished = finish_section(tmp_path, SID, [NODE], "")
    assert finished.startswith("Finished")
    entry = load_ledger(tmp_path)["sections"][SID]
    assert entry["status"] == "done"
    assert entry["digest"] == "One conflicting criterion."
    assert entry["node_ids"] == [NODE]


def test_briefing_has_matching_rules_and_no_playbook_or_quote_or_history(tmp_path: Path):
    graph = _zedq_graph()
    heading = "Zedqnode Pattern"
    body = "SECTION-BODY-NOT-FOR-BRIEFING QUOTE-NOT-FOR-BRIEFING"
    lookup = _lookup({SID: _record(SID, heading=heading, text=body)})
    assert start_section(tmp_path, SID, ["Which criterion is still open?"], lookup).startswith("Started")
    assert record_conflict(
        tmp_path, SID, "Two criteria disagree.", NODE, lookup
    ).startswith("Recorded")
    from graph_building.run_state import RULES_STORE

    replace_store(
        tmp_path,
        RULES_STORE,
        {
            "schema_version": 1,
            "rules": [
                {
                    "id": "r1",
                    "scope": "corpus",
                    "status": "proposed",
                    "statement": "State a shared criterion once.",
                    "applies_to": ["zedqnode"],
                    "source_ids": [],
                    "quote": {"text": "RULE-QUOTE-NOT-FOR-BRIEFING"},
                }
            ],
        },
    )
    (tmp_path / PLAYBOOK_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "bullets": [
                    {
                        "id": "b1",
                        "section": "strategy",
                        "text": "Dispatch one broad question before a narrower follow-up.",
                        "helpful": 1,
                        "harmful": 0,
                        "created_run": "run_test",
                        "updated_run": "run_test",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    text = build_briefing(SID, run_path=tmp_path, lookup=lookup, graph=graph)
    assert "State a shared criterion once." in text
    assert "Dispatch one broad question before a narrower follow-up." not in text
    assert "Playbook:" not in text
    assert "zedq_feature > 1" in text
    assert "A shared criterion for this pattern." in text
    assert "Which criterion is still open?" in text
    assert "Two criteria disagree." in text
    assert NODE in text
    for token in (
        "QUOTE-NOT-FOR-BRIEFING",
        "SECTION-BODY-NOT-FOR-BRIEFING",
        "HISTORY-NOT-FOR-BRIEFING",
        "RULE-QUOTE-NOT-FOR-BRIEFING",
    ):
        assert token not in text


def test_two_sections_run_in_parallel(tmp_path: Path):
    lookup = _lookup({SID: _record(SID), SID_B: _record(SID_B)})
    barrier = threading.Barrier(2)
    seen: list[str] = []

    def runner(**kwargs):
        seen.append(kwargs["section_id"])
        barrier.wait(timeout=5)
        return _not_found_runner()(**kwargs)

    raw = ask_sections(
        tmp_path,
        [
            {"section_id": SID, "questions": ["What does the first section state?"]},
            {"section_id": SID_B, "questions": ["What does the second section state?"]},
        ],
        lookup=lookup,
        worker_runner=runner,
        graph=None,
        max_parallel_workers=2,
    )
    payload = json.loads(raw)
    assert [row["ok"] for row in payload["results"]] == [True, True]
    assert set(seen) == {SID, SID_B}
    ledger = load_ledger(tmp_path)
    assert ledger["sections"][SID]["questions"][0]["answer"] == "not_found_here"
    assert ledger["sections"][SID_B]["questions"][0]["answer"] == "not_found_here"


def test_ask_sections_aborts_workers_on_immediate_stop(tmp_path: Path):
    lookup = _lookup({SID: _record(SID), SID_B: _record(SID_B)})
    started = threading.Event()
    released = threading.Event()
    saw_stop = threading.Event()

    def runner(**kwargs):
        started.set()
        if not released.wait(timeout=2):
            raise AssertionError("worker was not released")
        from graph_building.control import raise_if_stopped

        try:
            raise_if_stopped(kwargs["run_path"])
        except Exception:
            saw_stop.set()
            raise
        return _not_found_runner()(**kwargs)

    def dispatch():
        return ask_sections(
            tmp_path,
            [
                {"section_id": SID, "questions": ["What does the first section state?"]},
                {"section_id": SID_B, "questions": ["What does the second section state?"]},
            ],
            lookup=lookup,
            worker_runner=runner,
            graph=None,
            max_parallel_workers=2,
        )

    worker = threading.Thread(target=dispatch)
    worker.start()
    assert started.wait(timeout=2)
    request_stop(tmp_path, mode="immediate")
    released.set()
    worker.join(timeout=3)
    assert not worker.is_alive()
    assert saw_stop.is_set()


def test_ask_sections_skips_dispatch_when_already_stopped(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    calls: list[str] = []

    def runner(**kwargs):
        calls.append(kwargs["section_id"])
        return _not_found_runner()(**kwargs)

    request_stop(tmp_path, mode="immediate")
    raw = ask_sections(
        tmp_path,
        [{"section_id": SID, "questions": ["What does this section state?"]}],
        lookup=lookup,
        worker_runner=runner,
        graph=None,
    )
    payload = json.loads(raw)
    assert payload["results"][0]["ok"] is False
    assert "Stopped by operator" in payload["results"][0]["error"]
    assert calls == []


def test_default_runner_does_not_persist_worker_messages(tmp_path, monkeypatch):
    captured: dict = {}

    class Agent:
        pass

    def fake_create_agent(*_args, **kwargs):
        captured["middleware"] = kwargs.get("middleware")
        return Agent()

    def fake_stream(
        agent,
        messages,
        *,
        run_path=None,
        progress_logger=None,
        skip_system=False,
        raise_if_stopped=None,
        raise_if_checkpoint_stop=None,
    ):
        del agent, messages, progress_logger, skip_system
        del raise_if_stopped, raise_if_checkpoint_stop
        captured["run_path"] = run_path
        return []

    monkeypatch.setattr("langchain.agents.create_agent", fake_create_agent)
    monkeypatch.setattr("agent_harness.worker_stream.stream_worker_messages", fake_stream)
    result = _default_runner(
        model=object(),
        tools=[],
        system_prompt="sys",
        section_id=SID,
        questions=["q"],
        briefing="brief",
        run_path=tmp_path,
    )
    output, streamed = result
    assert output == ""
    assert streamed == []
    assert captured["run_path"] == tmp_path
    assert not (tmp_path / "messages.json").exists()
    middleware = captured["middleware"]
    assert middleware
    request = type("Request", (), {"model_settings": {}})()
    middleware[0].wrap_model_call(request, lambda item: item)
    assert request.model_settings["parallel_tool_calls"] is True


def test_v5_lead_tools_dispatch_and_do_not_read_sections(tmp_path: Path):
    config = yaml.safe_load((V5 / "config.yaml").read_text(encoding="utf-8"))
    assert config["max_parallel_workers"] == 4
    assert config["max_ask_sections"] == 10
    module = _load_agent_module("V5", V5)
    graph = GraphBuilder()
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    checkpoints = CheckpointManager(
        run_path=tmp_path,
        kg_builder=graph,
        memory_file=tmp_path / "memory.json",
        agent_name="V5",
    )
    tools = module.build_tools(
        kg=graph,
        history=history,
        run_path=tmp_path,
        run_name=tmp_path,
        catalog=SourceCatalog(documents_root=tmp_path, files=[]),
        documents=[],
        file_status=None,
        checkpoint_manager=checkpoints,
        prefix_skills=["application"],
    )
    names = [item.name for item in tools]
    assert "ask_sections" in names
    assert "ask_worker" not in names
    assert "decide_finding" in names
    assert "read_findings" in names
    assert "read_ledger" in names
    assert "write_handoff" in names
    assert "record_conflict" in names
    assert "fail_sections" in names
    assert "finish_sections" in names
    assert "find_sections" in names
    assert "find_sections_about" not in names
    assert "find_sections_mentioning" not in names
    assert "find_exact_text" not in names
    assert "search_documents" not in names
    assert "list_sections" in names
    assert "list_versions" not in names
    assert "list_skills" not in names
    assert "create_skill" not in names
    assert "write_ecg_script" in names
    assert "define_ecg_script" not in names
    assert "revise_ecg_script" not in names
    assert "add_or_update_edge" not in names
    assert "link_qualifier" not in names
    assert "trigger_qualifier" not in names
    assert "define_ecg_node" not in names
    assert "define_patient_node" not in names
    assert "define_rule_node" not in names
    assert "define_diagnosis_node" not in names
    assert "define_qualifier_node" not in names
    assert "modify_ecg_node" not in names
    assert "modify_patient_node" not in names
    assert "modify_rule_node" not in names
    assert "modify_diagnosis_node" not in names
    assert "modify_qualifier_node" not in names
    assert "read_playbook" not in names
    assert "complete_task" not in names
    assert "update_playbook" not in names
    assert "update_task" in names
    assert "propose_tree" in names
    assert "view_draft" in names
    assert "remove_from_draft" in names
    assert "discard_draft" in names
    assert "repair_tree" not in names
    assert "get_sections" not in names
    assert "quote" not in names
    already = next(item for item in tools if item.name == "read_skill").invoke({"skill_name": "application"})
    assert already == "Already in the system prompt."
    propose = next(item for item in tools if item.name == "propose_tree")
    assert "findings" in (propose.description or "")
    assert "Example:" in (propose.description or "")
    schema = tool_json_schema(propose)
    assert "quote" not in (schema.get("properties") or {})
    assert "findings" not in (schema.get("properties") or {})
    assert "start_section" not in names
    assert "record_answers" not in names
    assert "revisit_section" not in names
    catalog = catalog_for_agent(V5)
    assert [agent["id"] for agent in catalog] == ["lead", "worker", "judge"]
    groups = next(agent["groups"] for agent in catalog if agent["id"] == "lead")
    assert [group["id"] for group in groups] == ["in_view", "revise_graph", "ecg_scripts"]
    flat = [row["id"] for group in groups for row in group["tools"]]
    revise_ids = [row["id"] for group in groups if group["id"] == "revise_graph" for row in group["tools"]]
    assert set(revise_ids) == {
        "resolve_conflict",
        "split_node",
        "refine_criterion",
        "supersede_edition",
        "apply_global_rule",
        "link_cross_reference",
        "merge_nodes",
        "read_history",
    }
    script_ids = [row["id"] for group in groups if group["id"] == "ecg_scripts" for row in group["tools"]]
    assert script_ids == ["write_ecg_script"]
    worker_groups = next(agent["groups"] for agent in catalog if agent["id"] == "worker")
    worker_catalog = [row["id"] for group in worker_groups for row in group["tools"]]
    assert worker_catalog == ["submit_finding", "finalize"]
    judge_groups = next(agent["groups"] for agent in catalog if agent["id"] == "judge")
    judge_catalog = [row["id"] for group in judge_groups for row in group["tools"]]
    assert judge_catalog == ["check_finding_quotes"]
    assert "ask_sections" in flat
    assert "decide_finding" in flat
    assert "read_findings" in flat
    assert "write_handoff" in flat
    assert "define_ecg_node" not in flat
    assert "read_playbook" not in flat
    assert "complete_task" not in flat
    assert "get_sections" not in flat
    assert "quote" not in flat
    worker_names = [
        item.name
        for item in make_worker_tools(
            lookup=lambda _section_id: None,
            section_ids={SID},
            questions=["What does the first section state?"],
            holder={},
            finding_judge=_accepting_judge,
        )
    ]
    assert "write_handoff" not in worker_names
    assert "quote" not in worker_names
    assert "read_section" not in worker_names
    assert "submit_findings" not in worker_names
    assert "submit_finding" in worker_names
    assert "finalize" in worker_names
    workflow = (V5 / "skills" / "default_build.md").read_text(encoding="utf-8")
    assert "write_handoff" in workflow
    assert "max_ask_sections" in workflow or "most relevant sections" in workflow
    assert "earlier findings" in workflow
    lead_prompt = (V5 / "prompts" / "main_agent.txt").read_text(encoding="utf-8")
    assert "earlier findings" in lead_prompt
    assert "read_findings" in lead_prompt
    assert "finish_sections" in lead_prompt
    assert "default_build" in lead_prompt
    run_source = (V5 / "run.py").read_text(encoding="utf-8")
    assert "get_sections=False" in run_source
    assert "Account for the selected editions" not in run_source
    assert "current_version is the operator-selected edition" not in run_source
    assert "There is no get_sections" not in run_source
    worker_prompt = (V5 / "prompts" / "worker.txt").read_text(encoding="utf-8")
    assert "submit_finding" in worker_prompt
    assert "finalize" in worker_prompt
    assert "read_section" not in worker_prompt


def test_two_workers_can_both_use_f1(tmp_path: Path):
    lookup = _lookup({SID: _record(SID), SID_B: _record(SID_B)})

    raw = ask_sections(
        tmp_path,
        [
            _question_request(SID, "What criterion does the first section state?", [NODE]),
            _question_request(SID_B, "What criterion does the second section state?", [NODE]),
        ],
        lookup=lookup,
        worker_runner=_conflict_runner(),
        graph=_zedq_graph(),
        finding_judge=_accepting_judge,
        max_parallel_workers=2,
    )
    payload = json.loads(raw)
    assert [row["ok"] for row in payload["results"]] == [True, True]
    first = namespaced_finding_id(format_worker_id(1), "f1")
    second = namespaced_finding_id(format_worker_id(2), "f1")
    assert payload["results"][0]["findings"][0]["id"] == first
    assert payload["results"][1]["findings"][0]["id"] == second
    stored = store_payload(tmp_path, FINDINGS_STORE)
    assert stored["findings"][first]["worker_id"] == format_worker_id(1)
    assert stored["findings"][second]["worker_id"] == format_worker_id(2)
    assert decide_finding(tmp_path, first, "created").startswith("Decided")
    assert decide_finding(tmp_path, second, "created").startswith("Decided")


def test_quote_text_exact_whitespace_missing_and_ambiguous():
    exact = validate_finding(
        "The section names a zedq token.",
        [QUOTE],
        section_id=SID,
        lookup=_lookup({SID: _record(SID)}),
    )
    assert isinstance(exact, dict)
    span = exact["spans"][0]
    assert span["start"] == 4
    assert span["end"] == 18
    assert span["text"] == QUOTE
    assert span["source_version"] == VERSION

    broken = "The zedq\ninterval is prolonged here."
    spaced = validate_finding(
        "The zedq interval is prolonged.",
        ["The zedq interval is prolonged here."],
        section_id=SID,
        lookup=_lookup({SID: _record(SID, text=broken)}),
    )
    assert isinstance(spaced, dict)
    matched = spaced["spans"][0]
    assert broken[matched["start"]:matched["end"]] == broken
    assert matched["start"] == 0
    assert matched["end"] == len(broken)

    missing = validate_finding(
        "A criterion is stated.",
        ["this quote is not in the zedq section"],
        section_id=SID,
        lookup=_lookup({SID: _record(SID)}),
    )
    assert isinstance(missing, str)
    assert "not found" in missing
    assert "longer quote" in missing

    doubled = "Note zedq mark here. Other zedq mark here."
    ambiguous = validate_finding(
        "A zedq mark appears twice.",
        ["zedq mark"],
        section_id=SID,
        lookup=_lookup({SID: _record(SID, text=doubled)}),
    )
    assert isinstance(ambiguous, str)
    assert "more than one" in ambiguous
    assert "longer quote" in ambiguous


def test_worker_ids_are_zero_padded(tmp_path: Path):
    lookup = _lookup({SID: _record(SID), SID_B: _record(SID_B)})

    raw = ask_sections(
        tmp_path,
        [
            {"section_id": SID, "questions": ["What does the first section state?"]},
            {"section_id": SID_B, "questions": ["What does the second section state?"]},
        ],
        lookup=lookup,
        worker_runner=_not_found_runner(),
        graph=None,
        max_parallel_workers=2,
    )
    payload = json.loads(raw)
    assert [row["ok"] for row in payload["results"]] == [True, True]
    stored = store_payload(tmp_path, FINDINGS_STORE)
    assert stored["next_worker"] == 3
    assert format_worker_id(1) == "worker-001"
    assert format_worker_id(2) == "worker-002"
    assert format_worker_id(10) == "worker-010"


def test_ask_sections_rejects_calls_above_the_cap(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    calls: list[str] = []

    def runner(**kwargs):
        calls.append(kwargs["section_id"])
        return _not_found_runner()(**kwargs)

    requests = [
        {"section_id": f"book/v9/{index}", "questions": ["What does this section state?"]}
        for index in range(1, 4)
    ]
    raw = ask_sections(
        tmp_path,
        requests,
        lookup=lookup,
        worker_runner=runner,
        graph=None,
        max_ask_sections=2,
    )
    assert raw.startswith("Error:")
    assert "at most 2 workers" in raw
    assert "most relevant sections" in raw
    assert "later" in raw
    assert calls == []
    assert not (tmp_path / "findings.json").is_file()
    assert not (tmp_path / "workers.jsonl").is_file()


def test_accepted_finding_returns_an_id():
    holder: dict = {}
    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record(SID)}),
            section_ids={SID},
            questions=_questions(),
            holder=holder,
            named_node_ids=set(),
            finding_judge=_accepting_judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    result = tools["submit_finding"].invoke({"claim": "The section names a zedq token.", "quotes": [QUOTE]})
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    assert result == f"Accepted {finding_id}."
    assert holder["findings"][0]["id"] == finding_id
    assert holder["findings"][0]["relation"] == ""


def test_inexact_quote_is_rejected_before_the_judge():
    calls: list[tuple] = []

    def judge(claim: str, quotes: list[str]) -> dict:
        calls.append((claim, tuple(quotes)))
        raise AssertionError("judge must not run")

    holder: dict = {}
    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record(SID)}),
            section_ids={SID},
            questions=_questions(),
            holder=holder,
            finding_judge=judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    result = tools["submit_finding"].invoke(
        {"claim": "A criterion is stated.", "quotes": ["this quote is not in the zedq section"]}
    )
    assert result.startswith("Error:")
    assert "not found" in result
    assert calls == []
    assert holder.get("findings") == []


def test_judge_rejection_returns_reason_and_stores_nothing(tmp_path: Path):
    def judge(_claim: str, _quotes: list[str]) -> dict:
        return {"supported": False, "reason": "Quote never mentions that criterion."}

    captured: dict = {}

    def inner(**kwargs):
        tools = _tools(kwargs["tools"])
        captured["rejected"] = tools["submit_finding"].invoke(
            {"claim": "A criterion is stated.", "quotes": [QUOTE]}
        )
        tools["finalize"].invoke(
            {
                "digest": "Nothing stored.",
                "answers": {kwargs["questions"][0]: "not_found_here"},
            }
        )

    raw = ask_sections(
        tmp_path,
        [{"section_id": SID, "questions": _questions()}],
        lookup=_lookup({SID: _record(SID)}),
        worker_runner=inner,
        graph=None,
        finding_judge=judge,
    )
    payload = json.loads(raw)
    assert payload["results"][0]["ok"] is True
    assert "Quote never mentions that criterion." in captured["rejected"]
    assert captured["rejected"].startswith("Error:")
    stored = store_payload(tmp_path, FINDINGS_STORE)
    assert stored["findings"] == {}
    events = load_worker_events(tmp_path)
    verdicts = [row.get("verdict") for row in events if row.get("tool") == "submit_finding"]
    assert "judge_reject" in verdicts


def test_retry_after_rejection_succeeds():
    attempts: list[str] = []

    def judge(claim: str, quotes: list[str]) -> dict:
        attempts.append(claim)
        if len(attempts) == 1:
            return {"supported": False, "reason": "Too vague."}
        return {"supported": True, "reason": "ok"}

    holder: dict = {}
    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record(SID)}),
            section_ids={SID},
            questions=_questions(),
            holder=holder,
            finding_judge=judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    first = tools["submit_finding"].invoke({"claim": "A criterion is stated.", "quotes": [QUOTE]})
    assert first.startswith("Error:")
    assert "Too vague." in first
    assert holder.get("findings") == []
    second = tools["submit_finding"].invoke({"claim": "The section names a zedq token.", "quotes": [QUOTE]})
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    assert second == f"Accepted {finding_id}."
    assert [row["id"] for row in holder["findings"]] == [finding_id]


def test_target_outside_named_node_ids_is_rejected():
    holder: dict = {}
    judge_calls: list[int] = []

    def judge(_claim: str, _quotes: list[str]) -> dict:
        judge_calls.append(1)
        return {"supported": True, "reason": "ok"}

    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record(SID)}),
            section_ids={SID},
            questions=_questions(),
            holder=holder,
            named_node_ids={NODE},
            finding_judge=judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    result = tools["submit_finding"].invoke(
        {
            "claim": "This adds a detail to another node.",
            "quotes": [QUOTE],
            "relation": "adds_to",
            "node_id": "other_node",
        }
    )
    assert result.startswith("Error:")
    assert "other_node" in result
    assert "named" in result
    assert judge_calls == []
    assert holder.get("findings") == []


def test_omitted_relation_means_new():
    holder: dict = {}
    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record(SID)}),
            section_ids={SID},
            questions=_questions(),
            holder=holder,
            finding_judge=_accepting_judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    result = tools["submit_finding"].invoke({"claim": "The section names a zedq token.", "quotes": [QUOTE]})
    assert result.startswith("Accepted")
    assert holder["findings"][0]["relation"] == ""
    assert holder["findings"][0]["target"] == ""


def test_finalize_rejects_missing_question_and_unknown_id():
    holder: dict = {}
    questions = [
        "What criterion does this section state?",
        "What exception does this section state?",
    ]
    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record(SID)}),
            section_ids={SID},
            questions=questions,
            holder=holder,
            finding_judge=_accepting_judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    finding_id = _accepted_id(
        tools["submit_finding"].invoke({"claim": "The section names a zedq token.", "quotes": [QUOTE]})
    )
    missing = tools["finalize"].invoke(
        {
            "digest": "One question answered.",
            "answers": {questions[0]: [finding_id]},
        }
    )
    assert missing.startswith("Error:")
    assert questions[1] in missing
    unknown = tools["finalize"].invoke(
        {
            "digest": "Both questions.",
            "answers": {
                questions[0]: [finding_id],
                questions[1]: ["worker-001/f99"],
            },
        }
    )
    assert unknown.startswith("Error:")
    assert "worker-001/f99" in unknown
    assert holder.get("submission") is None


def test_worker_first_message_includes_section_and_expanded_nodes(tmp_path: Path):
    captured: dict = {}

    def runner(**kwargs):
        captured["message"] = kwargs["message"]
        captured["section_text"] = kwargs["section_text"]
        return _not_found_runner()(**kwargs)

    question = "Does this section still support the stored criterion?"
    raw = ask_sections(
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
        lookup=_lookup({SID: _record(SID)}),
        worker_runner=runner,
        graph=_attached_zedq_graph(tmp_path),
    )
    payload = json.loads(raw)
    assert payload["results"][0]["ok"] is True
    message = captured["message"]
    assert BODY in message
    assert captured["section_text"] == BODY
    assert "Zedqnode Pattern" in message
    assert "zedq_feature > 1" in message
    assert "zedq-value" in message
    assert "A shared criterion for this pattern." in message
    assert "Call submit_finding once per finding" not in message
    assert "Call finalize once at the end" not in message


def test_finalize_omits_answers_for_a_single_question():
    holder: dict = {}
    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record(SID)}),
            section_ids={SID},
            questions=_questions(),
            holder=holder,
            finding_judge=_accepting_judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    finding_id = _accepted_id(
        tools["submit_finding"].invoke({"claim": "The section names a zedq token.", "quotes": [QUOTE]})
    )
    assert tools["finalize"].invoke({"digest": "One finding."}) == "Finalized."
    answers = holder["submission"]["answers"]
    assert len(answers) == 1
    assert answers[0]["finding_ids"] == [finding_id]


def test_finalize_defaults_to_not_found_without_findings():
    holder: dict = {}
    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record(SID)}),
            section_ids={SID},
            questions=_questions(),
            holder=holder,
            finding_judge=_accepting_judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    assert tools["finalize"].invoke({"digest": "Nothing here."}) == "Finalized."
    assert holder["submission"]["answers"][0]["answer"] == "not_found_here"


def test_finalize_accepts_index_keyed_answers():
    holder: dict = {}
    questions = [
        "What criterion does this section state?",
        "What exception does this section state?",
    ]
    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record(SID)}),
            section_ids={SID},
            questions=questions,
            holder=holder,
            finding_judge=_accepting_judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    finding_id = _accepted_id(
        tools["submit_finding"].invoke({"claim": "The section names a zedq token.", "quotes": [QUOTE]})
    )
    result = tools["finalize"].invoke(
        {
            "digest": "One of two.",
            "answers": {"1": [finding_id], "2": "not_found_here"},
        }
    )
    assert result == "Finalized."
    by_question = {row["question"]: row for row in holder["submission"]["answers"]}
    assert by_question[questions[0]]["finding_ids"] == [finding_id]
    assert by_question[questions[1]]["answer"] == "not_found_here"


def test_parallel_submit_finding_runs_judge_outside_lock():
    barrier = threading.Barrier(2)
    in_judge: list[int] = []

    def judge(_claim: str, _quotes: list[str]) -> dict:
        in_judge.append(1)
        barrier.wait(timeout=5)
        return {"supported": True, "reason": "ok"}

    holder: dict = {}
    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record(SID)}),
            section_ids={SID},
            questions=_questions(),
            holder=holder,
            finding_judge=judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )

    def submit(claim: str) -> str:
        return tools["submit_finding"].invoke({"claim": claim, "quotes": [QUOTE]})

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(submit, "The section names a zedq token.")
        second = pool.submit(submit, "Another zedq mention in the section.")
        ids = [_accepted_id(first.result()), _accepted_id(second.result())]
    assert len(in_judge) == 2
    assert len(set(ids)) == 2
    assert len(holder["findings"]) == 2


def test_unknown_node_id_in_ask_sections_is_rejected(tmp_path: Path):
    calls: list[str] = []

    def runner(**kwargs):
        calls.append(kwargs["section_id"])
        return _not_found_runner()(**kwargs)

    raw = ask_sections(
        tmp_path,
        [
            {
                "section_id": SID,
                "questions": [
                    {
                        "question": "Does this section mention the missing node?",
                        "node_ids": ["missing_node"],
                    }
                ],
            }
        ],
        lookup=_lookup({SID: _record(SID)}),
        worker_runner=runner,
        graph=_zedq_graph(),
    )
    payload = json.loads(raw)
    assert payload["results"][0]["ok"] is False
    assert "missing_node" in payload["results"][0]["error"]
    assert "not a graph node" in payload["results"][0]["error"]
    assert calls == []


def _span(text: str = QUOTE, section_id: str = SID, source_version: str | None = None) -> dict:
    start = BODY.find(text)
    assert start >= 0, text
    if source_version is None:
        if section_id == SID_ESC:
            source_version = "v2023"
        elif section_id == SID_BOOK_V10:
            source_version = "v10"
        else:
            source_version = VERSION
    return {
        "section_id": section_id,
        "source_id": section_id.split("/")[0],
        "source_version": source_version,
        "section": "Short heading",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }


def _seed_findings(tmp_path: Path, rows: list[dict]) -> None:
    findings = {}
    for row in rows:
        findings[row["id"]] = {
            "id": row["id"],
            "section_id": row["section_id"],
            "statement": row.get("statement") or "A criterion is stated.",
            "spans": row["spans"],
            "relation": row.get("relation") or "",
            "target": row.get("target") or "",
            "worker_id": row["id"].split("/")[0],
            "decision": row.get("decision") or "",
            "decision_target": row.get("decision_target") or "",
        }
    payload = {
        "schema_version": 1,
        "next_worker": 3,
        "findings": findings,
        "sections": {},
    }
    replace_store(tmp_path, FINDINGS_STORE, payload)


def _section_lookup():
    record = SectionRecord(
        section_id=SID,
        text=BODY,
        source_id="book",
        source_version=VERSION,
        section="Short heading",
    )
    record_b = SectionRecord(
        section_id=SID_B,
        text=BODY,
        source_id="book",
        source_version=VERSION,
        section="Short heading",
    )
    return lambda sid: record if sid == SID else record_b if sid == SID_B else None


def _bound_graph(tmp_path: Path):
    graph = GraphBuilder()
    graph.set_persist_quotes(True)
    lookup = _section_lookup()
    graph.set_section_record_lookup(lookup)
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    tools = wrap_graph_writes(
        get_history_graph_tools(graph, history, tmp_path, include_typed_writes=False)
        + get_global_rule_tools(tmp_path, lookup),
        tmp_path,
        graph=graph,
        history=history,
    )
    apply_v5_tool_contracts(tools)
    by_name = {item.name: item for item in tools}
    return graph, history, by_name


def test_write_with_finding_ids_stores_quote_text_and_auto_decides(tmp_path: Path):
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    other_id = namespaced_finding_id(format_worker_id(2), "f1")
    _seed_findings(
        tmp_path,
        [
            {"id": finding_id, "section_id": SID, "spans": [_span()]},
            {
                "id": other_id,
                "section_id": SID_B,
                "spans": [_span(section_id=SID_B)],
            },
        ],
    )
    graph, history, tools = _bound_graph(tmp_path)
    propose = tools["propose_tree"]
    cite = tools["add_citation"]
    cite_schema = tool_json_schema(cite)
    assert "findings" in cite_schema.get("properties", {})
    assert "quote" not in cite_schema.get("properties", {})
    message = propose.invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [finding_id],
            }
        }
    )
    assert message.startswith("Wrote 1 node"), message
    assert graph.G.has_node("zedq_pattern")
    stored_quote = graph.G.nodes["zedq_pattern"]["quote"]
    assert stored_quote[0]["text"] == QUOTE
    assert graph.G.nodes["zedq_pattern"]["sources"] == [SID]
    events = history.events_for_node("zedq_pattern")
    assert events
    assert events[0]["quotes"][0]["text"] == QUOTE
    payload = store_payload(tmp_path, FINDINGS_STORE)
    row = payload["findings"][finding_id]
    assert row["decision"] == "created"
    assert row["decision_target"] == "zedq_pattern"
    assert payload["findings"][other_id]["decision"] == ""


def _lookup_book_and_esc():
    book = SectionRecord(
        section_id=SID,
        text=BODY,
        source_id="book",
        source_version=VERSION,
        section="Short heading",
    )
    book_v10 = SectionRecord(
        section_id=SID_BOOK_V10,
        text=BODY,
        source_id="book",
        source_version="v10",
        section="Short heading",
    )
    esc = SectionRecord(
        section_id=SID_ESC,
        text=BODY,
        source_id="esc",
        source_version="v2023",
        section="Short heading",
    )

    def lookup(sid: str):
        if sid == SID:
            return book
        if sid == SID_BOOK_V10:
            return book_v10
        if sid == SID_ESC:
            return esc
        return None

    return lookup


def _bound_graph_mixed_sources(tmp_path: Path):
    graph = GraphBuilder()
    graph.set_persist_quotes(True)
    lookup = _lookup_book_and_esc()
    graph.set_section_record_lookup(lookup)
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    tools = wrap_graph_writes(
        get_history_graph_tools(graph, history, tmp_path, include_typed_writes=False)
        + get_global_rule_tools(tmp_path, lookup),
        tmp_path,
        graph=graph,
        history=history,
    )
    apply_v5_tool_contracts(tools)
    by_name = {item.name: item for item in tools}
    return graph, history, by_name


def test_supersede_edition_refuses_when_no_passage_from_same_document(tmp_path: Path):
    """Real supersede path via findings; restoring cross-document fallback fails this test."""
    book_finding = namespaced_finding_id(format_worker_id(1), "f1")
    esc_finding = namespaced_finding_id(format_worker_id(2), "f1")
    _seed_findings(
        tmp_path,
        [
            {"id": book_finding, "section_id": SID, "spans": [_span()]},
            {"id": esc_finding, "section_id": SID_ESC, "spans": [_span(section_id=SID_ESC)]},
        ],
    )
    graph, history, tools = _bound_graph_mixed_sources(tmp_path)
    propose = tools["propose_tree"]
    message = propose.invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "description": "A criterion from the book section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [book_finding],
            }
        }
    )
    assert message.startswith("Wrote 1 node"), message
    quote_before = copy.deepcopy(graph.G.nodes["zedq_pattern"]["quote"])
    sources_before = list(graph.G.nodes["zedq_pattern"]["sources"])
    entries_before = len(history.entries())

    refused = tools["supersede_edition"].invoke(
        {
            "node_id": "zedq_pattern",
            "wording": "unchanged",
            "findings": [esc_finding],
        }
    )
    assert refused.startswith("Error:"), refused
    assert "esc" in refused
    assert "no passage" in refused.lower()
    assert "add_citation" in refused
    assert graph.G.nodes["zedq_pattern"]["quote"] == quote_before
    assert graph.G.nodes["zedq_pattern"]["sources"] == sources_before
    assert len(history.entries()) == entries_before


def test_supersede_edition_moves_same_document_when_other_passage_is_listed_first(
    tmp_path: Path,
):
    """AC1 real path: esc first on the node; book v9 -> v10 must not touch esc."""
    esc_finding = namespaced_finding_id(format_worker_id(1), "f1")
    book_v9_finding = namespaced_finding_id(format_worker_id(2), "f1")
    book_v10_finding = namespaced_finding_id(format_worker_id(3), "f1")
    _seed_findings(
        tmp_path,
        [
            {"id": esc_finding, "section_id": SID_ESC, "spans": [_span(section_id=SID_ESC)]},
            {"id": book_v9_finding, "section_id": SID, "spans": [_span()]},
            {
                "id": book_v10_finding,
                "section_id": SID_BOOK_V10,
                "spans": [_span(section_id=SID_BOOK_V10)],
            },
        ],
    )
    graph, history, tools = _bound_graph_mixed_sources(tmp_path)
    message = tools["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "description": "Criteria from esc and book.",
                "thoughts": "Both findings state related criteria.",
                "findings": [esc_finding, book_v9_finding],
            }
        }
    )
    assert message.startswith("Wrote 1 node"), message
    quotes = spans_from(graph.G.nodes["zedq_pattern"]["quote"])
    assert quotes[0]["source_id"] == "esc"
    assert quotes[1]["source_id"] == "book"
    assert set(graph.G.nodes["zedq_pattern"]["sources"]) == {SID_ESC, SID}
    entries_before_supersede = len(history.entries())

    moved = tools["supersede_edition"].invoke(
        {
            "node_id": "zedq_pattern",
            "wording": "unchanged",
            "findings": [book_v10_finding],
        }
    )
    assert not moved.startswith("Error"), moved
    assert SID not in graph.G.nodes["zedq_pattern"]["sources"]
    assert SID_BOOK_V10 in graph.G.nodes["zedq_pattern"]["sources"]
    assert SID_ESC in graph.G.nodes["zedq_pattern"]["sources"]
    after = spans_from(graph.G.nodes["zedq_pattern"]["quote"])
    assert any(q["section_id"] == SID_ESC and q["source_id"] == "esc" for q in after)
    assert any(q["section_id"] == SID_BOOK_V10 and q["source_id"] == "book" for q in after)
    assert not any(q["section_id"] == SID for q in after)
    assert len(history.entries()) == entries_before_supersede + 1
    assert history.entries()[-1]["type"] == "edition_superseded"


def test_unknown_finding_id_lists_that_section_only(tmp_path: Path):
    first = namespaced_finding_id(format_worker_id(1), "f1")
    second = namespaced_finding_id(format_worker_id(1), "f2")
    other = namespaced_finding_id(format_worker_id(2), "f1")
    _seed_findings(
        tmp_path,
        [
            {"id": first, "section_id": SID, "spans": [_span()]},
            {"id": second, "section_id": SID, "spans": [_span()]},
            {"id": other, "section_id": SID_B, "spans": [_span(section_id=SID_B)]},
        ],
    )
    unknown = namespaced_finding_id(format_worker_id(1), "f99")
    message = expand_finding_ids(tmp_path, [unknown])
    assert isinstance(message, str)
    assert message.startswith("Error:")
    assert unknown in message
    assert first in message
    assert second in message
    assert other not in message
    graph, _history, tools = _bound_graph(tmp_path)
    propose = tools["propose_tree"]
    refused = propose.invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [unknown],
            }
        }
    )
    assert refused.startswith("Nothing written. Draft kept")
    assert unknown in refused
    assert first in refused
    assert other not in refused
    assert "nodes[0].findings" in refused
    assert not graph.G.has_node("zedq_pattern")
    from graph_building.tree_write import _load_store

    assert _load_store(tmp_path)["draft"]


def test_call_level_findings_are_rejected_and_the_draft_is_kept(tmp_path: Path):
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    _seed_findings(tmp_path, [{"id": finding_id, "section_id": SID, "spans": [_span()]}])
    graph, _history, tools = _bound_graph(tmp_path)
    propose = tools["propose_tree"]
    message = propose.invoke(
        {
            "findings": [finding_id],
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
            },
        }
    )
    assert message.startswith("Nothing written. Draft kept"), message
    assert "findings belongs on each node, e.g. nodes[0].findings (zedq_pattern)" in message
    assert "nodes[0].findings" in message
    assert not graph.G.has_node("zedq_pattern")
    from graph_building.tree_write import _load_store

    store = _load_store(tmp_path)
    assert "zedq_pattern" in store["draft"]
    staged = store["draft"]["zedq_pattern"]
    assert "findings" not in staged or staged.get("findings") in (None, [])
    both = propose.invoke(
        {
            "findings": [finding_id],
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_other",
                "Name": "Zedq Other",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [finding_id],
            },
        }
    )
    assert both.startswith("Nothing written. Draft kept"), both
    assert "findings belongs on each node, e.g. nodes[0].findings (zedq_other)" in both
    assert not graph.G.has_node("zedq_other")
    assert tools["discard_draft"].invoke({}).startswith("Discarded")
    wrote = propose.invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [finding_id],
            }
        }
    )
    assert wrote.startswith("Wrote"), wrote
    assert graph.G.has_node("zedq_pattern")


def test_propose_tree_commit_accepts_draft_findings(tmp_path: Path):
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    _seed_findings(tmp_path, [{"id": finding_id, "section_id": SID, "spans": [_span()]}])
    graph, _history, tools = _bound_graph(tmp_path)
    propose = tools["propose_tree"]
    staged = propose.invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_pattern",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [finding_id],
            }
        }
    )
    assert staged.startswith("Nothing written. Draft kept"), staged
    assert "nodes[0].Name" in staged
    payload = store_payload(tmp_path, FINDINGS_STORE)
    assert payload["findings"][finding_id]["decision"] == ""
    committed = propose.invoke(
        {
            "nodes": {
                "action": "modify",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
            }
        }
    )
    assert committed.startswith("Wrote"), committed
    assert graph.G.has_node("zedq_pattern")
    payload = store_payload(tmp_path, FINDINGS_STORE)
    row = payload["findings"][finding_id]
    assert row["decision"] == "created"
    assert row["decision_target"] == "zedq_pattern"


def test_write_after_close_accepts_findings_and_updates_ledger(tmp_path: Path):
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    _seed_findings(tmp_path, [{"id": finding_id, "section_id": SID, "spans": [_span()]}])
    lookup = _lookup({SID: _record(SID)})
    started = start_section(tmp_path, SID, ["What criterion does this section state?"], lookup)
    assert not str(started).startswith("Error"), started
    finished = finish_section(
        tmp_path,
        SID,
        [],
        "Nothing encoded yet.",
        lookup,
        reject_rest=True,
    )
    assert finished.startswith("Finished"), finished
    assert f"Rejected 1 undecided finding: {finding_id}." in finished
    entry = load_ledger(tmp_path)["sections"][SID]
    assert entry["status"] == "done"
    assert entry["node_ids"] == []
    payload = store_payload(tmp_path, FINDINGS_STORE)
    assert payload["findings"][finding_id]["decision"] == "rejected"
    graph, _history, tools = _bound_graph(tmp_path)
    written = tools["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [finding_id],
            }
        }
    )
    assert written.startswith("Wrote 1 node"), written
    assert "Updated closed section" in written
    assert SID in written
    assert "zedq_pattern" in written
    assert finding_id in written
    payload = store_payload(tmp_path, FINDINGS_STORE)
    row = payload["findings"][finding_id]
    assert row["decision"] == "created"
    assert row["decision_target"] == "zedq_pattern"
    entry = load_ledger(tmp_path)["sections"][SID]
    assert entry["status"] == "done"
    assert entry["node_ids"] == ["zedq_pattern"]


def test_reject_rest_and_fail_section_report_rejected_ids(tmp_path: Path):
    first = namespaced_finding_id(format_worker_id(1), "f1")
    second = namespaced_finding_id(format_worker_id(1), "f2")
    other = namespaced_finding_id(format_worker_id(2), "f1")
    _seed_findings(
        tmp_path,
        [
            {"id": first, "section_id": SID, "spans": [_span()]},
            {"id": second, "section_id": SID, "spans": [_span()]},
            {"id": other, "section_id": SID_B, "spans": [_span(section_id=SID_B)]},
        ],
    )
    lookup = _lookup({SID: _record(SID), SID_B: _record(SID_B)})
    started = start_section(tmp_path, SID, ["What criterion does this section state?"], lookup)
    assert not str(started).startswith("Error"), started
    finished = finish_section(
        tmp_path,
        SID,
        [],
        "Nothing encoded yet.",
        lookup,
        reject_rest=True,
    )
    assert finished.startswith("Finished"), finished
    assert "Rejected 2 undecided findings:" in finished
    assert first in finished
    assert second in finished
    assert other not in finished
    started_b = start_section(
        tmp_path, SID_B, ["What criterion does this section state?"], lookup
    )
    assert not str(started_b).startswith("Error"), started_b
    failed = json.loads(
        fail_sections(tmp_path, [{"section_id": SID_B, "reason": "figure caption only"}], lookup)
    )
    assert failed["results"][0]["ok"] is True
    message = failed["results"][0]["message"]
    assert message.startswith("Failed"), message
    assert f"Rejected 1 undecided finding: {other}." in message
    stored = store_payload(tmp_path, FINDINGS_STORE)
    assert stored["findings"][first]["decision"] == "rejected"
    assert stored["findings"][second]["decision"] == "rejected"
    assert stored["findings"][other]["decision"] == "rejected"
    none_left = fail_section(tmp_path, SID_B, "already failed", lookup)
    assert none_left.startswith("Error:"), none_left


def test_finish_section_rejects_rule_without_results_in(tmp_path: Path):
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.G.add_node(
        "dx_alpha",
        type="Diagnosis",
        Name="Alpha",
        description="alpha",
        sources=[SID],
    )
    graph.G.add_node(
        "rule_alpha",
        type="Rule",
        Name="Rule Alpha",
        formula="heart_rate > 60",
        description="rate band",
        sources=[SID],
    )
    lookup = _lookup({SID: _record(SID)})
    started = start_section(tmp_path, SID, ["What criterion does this section state?"], lookup=lookup)
    assert not str(started).startswith("Error"), started
    refused = finish_section(
        tmp_path,
        SID,
        ["rule_alpha", "dx_alpha"],
        "Rule without a diagnosis.",
        lookup=lookup,
        graph=graph,
    )
    assert refused == "Error: Rule rule_alpha has no results_in edge; add one or remove the rule."
    graph.G.add_edge("rule_alpha", "dx_alpha", relationship="results_in", relation="results_in")
    finished = finish_section(
        tmp_path,
        SID,
        ["rule_alpha", "dx_alpha"],
        "Rule results in the diagnosis.",
        lookup=lookup,
        graph=graph,
    )
    assert finished.startswith("Finished"), finished


def test_finish_section_derives_node_ids(tmp_path: Path):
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
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    assert decide_finding(tmp_path, finding_id, "created", "zedq_pattern").startswith("Decided")
    finished = finish_section(tmp_path, SID)
    assert finished.startswith("Finished")
    entry = load_ledger(tmp_path)["sections"][SID]
    assert entry["status"] == "done"
    assert entry["node_ids"] == ["zedq_pattern"]
    assert entry["digest"] == "One conflicting criterion."


def test_fork_copies_findings_json(tmp_path: Path):
    from graph_building.run_state import (
        FINDINGS_STORE,
        PENDING_TREE_STORE,
        RunState,
        discard_run_state,
        persist_run,
        replace_store,
        state_dir,
    )

    parent = tmp_path / "parent"
    dest = tmp_path / "child"
    parent.mkdir()
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    payload = {
        "schema_version": 1,
        "next_worker": 2,
        "findings": {
            finding_id: {
                "id": finding_id,
                "section_id": SID,
                "statement": "A criterion is stated.",
                "spans": [_span()],
                "relation": "",
                "target": "",
                "worker_id": format_worker_id(1),
                "decision": "",
                "decision_target": "",
            }
        },
        "sections": {},
    }
    RunState.load(parent)
    replace_store(parent, FINDINGS_STORE, payload)
    replace_store(parent, PENDING_TREE_STORE, {"schema_version": 3, "draft": {}, "problems": []})
    persist_run(parent)
    discard_run_state(parent)
    copied = copy_continuation_artifacts(parent, dest)
    assert "state" in copied
    assert state_dir(dest).is_dir()
    child_state = RunState.load(dest)
    child = child_state.read().payload(FINDINGS_STORE)
    assert child["findings"][finding_id]["spans"][0]["text"] == QUOTE
    discard_run_state(dest)


_SOURCES_INJECTED = frozenset(_TOP_QUOTE_FIELD) | {"link_cross_reference"}


def _history_tools_without_sources(tmp_path: Path) -> list[str]:
    graph = GraphBuilder()
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    lookup = _section_lookup()
    missing: list[str] = []
    tools = get_history_graph_tools(graph, history, tmp_path, include_typed_writes=False)
    tools = tools + get_global_rule_tools(tmp_path, lookup)
    for item in tools:
        name = str(item.name)
        if name not in _SOURCES_INJECTED:
            continue
        allowed = _accepted_kwarg_names(item.func)
        if allowed is None or "sources" not in allowed:
            missing.append(name)
    return sorted(missing)


def _write_zedq_node(tmp_path: Path, tools, finding_id: str) -> str:
    message = tools["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [finding_id],
            }
        }
    )
    assert message.startswith("Wrote 1 node"), message
    return message


def test_top_quote_tools_without_sources_are_the_tested_set(tmp_path: Path):
    assert _history_tools_without_sources(tmp_path) == [
        "add_citation",
        "apply_global_rule",
        "link_cross_reference",
        "record_global_rule",
        "refine_criterion",
        "resolve_conflict",
        "split_node",
        "supersede_edition",
    ]


def _invoke_sources_injected_tool(
    tmp_path: Path,
    tools,
    tool_name: str,
    finding_id: str,
    other_id: str,
):
    if tool_name == "add_citation":
        return tools["add_citation"].invoke({"node_id": "zedq_pattern", "findings": [other_id]})
    if tool_name == "refine_criterion":
        return tools["refine_criterion"].invoke(
            {
                "node_id": "zedq_pattern",
                "field": "description",
                "new": "A refined criterion from the section.",
                "findings": [finding_id],
            }
        )
    if tool_name == "split_node":
        return tools["split_node"].invoke(
            {
                "node_id": "zedq_pattern",
                "field": "description",
                "findings": [finding_id],
                "parts": [
                    {"node_id": "zedq_low", "Name": "Zedq Low", "criterion": "group a"},
                    {"node_id": "zedq_high", "Name": "Zedq High", "criterion": "group b"},
                ],
            }
        )
    if tool_name == "resolve_conflict":
        return tools["resolve_conflict"].invoke(
            {
                "node_id": "zedq_pattern",
                "outcome": {
                    "kind": "one_kept",
                    "criterion": "A criterion from the section.",
                    "quote_index": 0,
                },
                "reason": "The later finding restates the same criterion.",
                "field": "description",
                "findings": [finding_id, other_id],
            }
        )
    if tool_name == "apply_global_rule":
        recorded = record_rule(
            tmp_path,
            _section_lookup(),
            rule_id="lead_threshold_mm",
            statement="ST elevation thresholds in this source are in millimetres.",
            scope="source",
            applies_to=["description"],
            quote=_span(),
        )
        assert str(recorded).startswith("Recorded"), recorded
        return tools["apply_global_rule"].invoke(
            {
                "node_id": "zedq_pattern",
                "rule_id": "lead_threshold_mm",
                "field": "description",
                "new": "A shared millimetre threshold.",
                "findings": [finding_id],
            }
        )
    if tool_name == "record_global_rule":
        return tools["record_global_rule"].invoke(
            {
                "rule_id": "lead_threshold_mm",
                "statement": "ST elevation thresholds in this source are in millimetres.",
                "scope": "source",
                "applies_to": ["description"],
                "findings": [finding_id],
            }
        )
    if tool_name == "link_cross_reference":
        tools["propose_tree"].invoke(
            {
                "nodes": {
                    "action": "add",
                    "type": "Diagnosis",
                    "node_id": "zedq_referred",
                    "Name": "Zedq Referred",
                    "description": "A second criterion from the section.",
                    "thoughts": "The other worker finding states this criterion.",
                    "findings": [other_id],
                }
            }
        )
        return tools["link_cross_reference"].invoke(
            {
                "from": "zedq_pattern",
                "to": "zedq_referred",
                "relationship": "results_in",
                "findings": [finding_id, other_id],
            }
        )
    return tools["supersede_edition"].invoke(
        {
            "node_id": "zedq_pattern",
            "wording": "unchanged",
            "findings": [finding_id],
        }
    )


def test_finding_write_passes_sources_into_merge_nodes(tmp_path: Path):
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    other_id = namespaced_finding_id(format_worker_id(2), "f1")
    _seed_findings(
        tmp_path,
        [
            {"id": finding_id, "section_id": SID, "spans": [_span()]},
            {"id": other_id, "section_id": SID_B, "spans": [_span(section_id=SID_B)]},
        ],
    )
    graph, _history, tools = _bound_graph(tmp_path)
    propose = tools["propose_tree"]
    for node_id, fid in (("zedq_alpha", finding_id), ("zedq_beta", other_id)):
        message = propose.invoke(
            {
                "nodes": {
                    "action": "add",
                    "type": "Diagnosis",
                    "node_id": node_id,
                    "Name": node_id.replace("_", " ").title(),
                    "description": "A criterion from the section.",
                    "thoughts": "The worker finding states this criterion.",
                    "findings": [fid],
                }
            }
        )
        assert message.startswith("Wrote 1 node"), message
    merged = tools["merge_nodes"].invoke(
        {
            "node_ids": ["zedq_alpha", "zedq_beta"],
            "new_node_id": "zedq_joined",
            "new_description": "Joined criterion.",
            "Name": "Zedq Joined",
            "thoughts": "Both findings state one criterion.",
            "findings": [finding_id, other_id],
        }
    )
    assert not merged.startswith("Error"), merged
    assert graph.G.has_node("zedq_joined")
    assert set(graph.G.nodes["zedq_joined"]["sources"]) == {SID, SID_B}


@pytest.mark.parametrize(
    "tool_name",
    [
        "add_citation",
        "refine_criterion",
        "split_node",
        "resolve_conflict",
        "apply_global_rule",
        "record_global_rule",
        "link_cross_reference",
        "supersede_edition",
    ],
)
def test_finding_write_does_not_pass_sources_into_tools_without_that_parameter(
    tmp_path: Path,
    tool_name: str,
):
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    other_id = namespaced_finding_id(format_worker_id(2), "f1")
    _seed_findings(
        tmp_path,
        [
            {"id": finding_id, "section_id": SID, "spans": [_span()]},
            {"id": other_id, "section_id": SID_B, "spans": [_span(section_id=SID_B)]},
        ],
    )
    _graph, _history, tools = _bound_graph(tmp_path)
    _write_zedq_node(tmp_path, tools, finding_id)
    result = _invoke_sources_injected_tool(tmp_path, tools, tool_name, finding_id, other_id)
    assert not isinstance(result, Exception)
    assert "unexpected keyword argument" not in str(result)
    assert "TypeError" not in str(result)


def test_worker_crash_keeps_accepted_findings_and_tells_the_lead(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})

    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        tools["submit_finding"].invoke(
            {
                "claim": CLAIM,
                "quotes": [QUOTE],
                "relation": "conflicts_with",
                "node_id": NODE,
            }
        )
        raise RuntimeError("simulated worker crash")

    payload = json.loads(
        ask_sections(
            tmp_path,
            [_question_request(SID, "What criterion does this section state?", [NODE])],
            lookup=lookup,
            worker_runner=runner,
            graph=_zedq_graph(),
            finding_judge=_accepting_judge,
        )
    )
    row = payload["results"][0]
    assert row["ok"] is False
    assert row.get("crashed") is True
    assert "crashed" in row["error"].lower()
    assert SID in row["error"]
    assert "re-ask" in row["error"] or "ask_sections" in row["error"]
    assert "in_progress" in row["error"]
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    stored = store_payload(tmp_path, FINDINGS_STORE)
    assert finding_id in stored["findings"]
    ledger = load_ledger(tmp_path)
    assert ledger["sections"][SID]["status"] == "in_progress"


def test_finish_section_keeps_findings_pending_in_the_draft(tmp_path: Path):
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    other_id = namespaced_finding_id(format_worker_id(1), "f2")
    _seed_findings(
        tmp_path,
        [
            {"id": finding_id, "section_id": SID, "spans": [_span()]},
            {"id": other_id, "section_id": SID, "spans": [_span()]},
        ],
    )
    lookup = _lookup({SID: _record(SID)})
    started = start_section(
        tmp_path, SID, ["What criterion does this section state?"], lookup=lookup
    )
    assert not str(started).startswith("Error"), started
    graph, _history, tools = _bound_graph(tmp_path)
    failed = tools["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "ECG",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "datatype": "number",
                "formula": "ST_deviation_J_point_lead_III > 1",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [finding_id],
            }
        }
    )
    assert failed.startswith("Nothing written. Draft kept"), failed
    payload = store_payload(tmp_path, FINDINGS_STORE)
    assert payload["findings"][finding_id]["decision"] == ""
    refused = finish_section(
        tmp_path,
        SID,
        digest="Keep the draft finding.",
        lookup=lookup,
        graph=graph,
    )
    assert "pending in the draft" in refused
    assert finding_id in refused
    skipped = finish_section(
        tmp_path,
        SID,
        digest="Keep the draft finding.",
        lookup=lookup,
        graph=graph,
        reject_rest=True,
    )
    assert "pending in the draft" in skipped
    payload = store_payload(tmp_path, FINDINGS_STORE)
    assert payload["findings"][finding_id]["decision"] == ""
    assert payload["findings"][other_id]["decision"] == "rejected"
    entry = load_ledger(tmp_path)["sections"][SID]
    assert entry["status"] == "in_progress"
    kinds = [str(item.get("kind") or "") for item in entry.get("visits") or []]
    assert "first_ask" in kinds
    assert "finish" not in kinds
    assert "fail" not in kinds


def test_add_citation_on_a_draft_only_node_names_the_fix(tmp_path: Path):
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    _seed_findings(tmp_path, [{"id": finding_id, "section_id": SID, "spans": [_span()]}])
    graph, _history, tools = _bound_graph(tmp_path)
    failed = tools["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "ECG",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern",
                "datatype": "number",
                "formula": "ST_deviation_J_point_lead_III > 1",
                "description": "A criterion from the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [finding_id],
            }
        }
    )
    assert failed.startswith("Nothing written. Draft kept"), failed
    cited = tools["add_citation"].invoke(
        {"node_id": "zedq_pattern", "findings": [finding_id]}
    )
    assert "in the draft, not on the graph" in cited
    assert "Commit the draft" in cited
    assert "action modify" in cited
    assert not graph.G.has_node("zedq_pattern")

