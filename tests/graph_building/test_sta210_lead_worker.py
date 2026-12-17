"""STA-210: rule-based tests for builder lead_worker.py.

Expected values come from docstrings and the checks in lead_worker.py
(relation names, digest line cap, first-visit question count, finish_section
rule wiring, unused-node wording). Not from a dumped tool reply.
"""

from __future__ import annotations

import json
from pathlib import Path

from graph_building.GraphBuilder import GraphBuilder
from graph_building.content_overlap import merge_first_line
from graph_building.lead_worker import (
    DEFAULT_MAX_ASK_SECTIONS,
    DEFAULT_MAX_PARALLEL,
    DECISIONS,
    RELATIONS,
    _finding_with_overlap,
    ask_sections,
    ask_sections_limit,
    decide_finding,
    finish_section,
    namespaced_finding_id,
    parallel_workers,
    validate_finalize,
    validate_finding,
    wrap_graph_writes,
)
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from graph_building.run_state import FINDINGS_STORE, store_payload
from graph_building.section_ledger import start_section
from graph_building.tool_schema import apply_v5_tool_contracts
from tests.graph_building.test_lead_worker import (
    NODE,
    QUOTE,
    SID,
    SID_B,
    _bound_graph,
    _lookup,
    _record,
    _seed_findings,
    _span,
    format_worker_id,
)
from tests.graph_building.test_sta207_content_overlap import (
    BOX_QUOTE,
    BOX_SID,
    _box_graph,
    _box_lookup,
)


def _graph() -> GraphBuilder:
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    return graph


def _open(tmp_path: Path, section_id: str = SID) -> None:
    lookup = _lookup({section_id: _record(section_id)})
    started = start_section(
        tmp_path,
        section_id,
        ["What criterion does this section state?"],
        lookup=lookup,
    )
    assert not str(started).startswith("Error"), started


# --- finding checks ----------------------------------------------------------


def test_empty_claim_is_rejected_before_quotes_are_checked():
    lookup = _lookup({SID: _record(SID)})
    for claim in ("", "  ", None):
        result = validate_finding(claim, [QUOTE], section_id=SID, lookup=lookup)
        assert isinstance(result, str)
        assert result.startswith("Error: field \"claim\":")
        assert "is empty" in result
        assert "self-contained claim" in result


def test_relation_new_is_not_a_relation():
    lookup = _lookup({SID: _record(SID)})
    result = validate_finding(
        "The section names a zedq token.",
        [QUOTE],
        section_id=SID,
        lookup=lookup,
        relation="new",
    )
    assert isinstance(result, str)
    assert result.startswith("Error: field \"relation\":")
    assert "'new' is not a relation" in result
    assert ", ".join(RELATIONS) in result


def test_unknown_relation_is_rejected_with_the_allowed_list():
    lookup = _lookup({SID: _record(SID)})
    result = validate_finding(
        "The section names a zedq token.",
        [QUOTE],
        section_id=SID,
        lookup=lookup,
        named_node_ids={NODE},
        relation="subtype_of",
        target=NODE,
    )
    assert isinstance(result, str)
    assert result.startswith("Error: field \"relation\":")
    assert "subtype_of" in result
    assert ", ".join(RELATIONS) in result


def test_relation_without_node_id_is_rejected():
    lookup = _lookup({SID: _record(SID)})
    result = validate_finding(
        "The section names a zedq token.",
        [QUOTE],
        section_id=SID,
        lookup=lookup,
        named_node_ids={NODE},
        relation="adds_to",
        target="",
    )
    assert isinstance(result, str)
    assert result.startswith("Error: field \"node_id\":")
    assert "relation 'adds_to' has no node_id" in result
    assert "a node id named in this worker's questions" in result


def test_target_must_be_a_node_id_named_on_the_questions():
    lookup = _lookup({SID: _record(SID)})
    named = {NODE, "other_pattern"}
    result = validate_finding(
        "The section names a zedq token.",
        [QUOTE],
        section_id=SID,
        lookup=lookup,
        named_node_ids=named,
        relation="adds_to",
        target="missing_node",
    )
    assert isinstance(result, str)
    assert result.startswith("Error: field \"node_id\":")
    assert "'missing_node' is not a node id named in this worker's questions" in result
    assert "one of the node ids on the questions" in result
    assert f"Named: {', '.join(sorted(named))}" in result


def test_node_id_without_relation_is_rejected():
    lookup = _lookup({SID: _record(SID)})
    result = validate_finding(
        "The section names a zedq token.",
        [QUOTE],
        section_id=SID,
        lookup=lookup,
        named_node_ids={NODE},
        relation="",
        target=NODE,
    )
    assert isinstance(result, str)
    assert result.startswith("Error: field \"node_id\":")
    assert "is set when relation is omitted" in result
    assert "omit node_id for a new node" in result


def test_accepted_finding_keeps_the_claim_and_quote_text():
    lookup = _lookup({SID: _record(SID)})
    claim = "The section names a zedq token."
    result = validate_finding(
        claim,
        [{"text": QUOTE}],
        section_id=SID,
        lookup=lookup,
    )
    assert isinstance(result, dict)
    assert result["statement"] == claim
    assert result["quotes"] == [QUOTE]
    assert result["relation"] == ""
    assert result["target"] == ""


def test_digest_allows_two_nonempty_lines_and_rejects_blank_or_three():
    question = "What criterion does this section state?"
    ok = validate_finalize(
        digest="Line one.\nLine two.",
        answers={question: "not_found_here"},
        pointers=[],
        questions=[question],
        finding_ids=set(),
    )
    assert isinstance(ok, dict)
    assert ok["digest"] == "Line one.\nLine two."

    empty = validate_finalize(
        digest="  ",
        answers={question: "not_found_here"},
        pointers=[],
        questions=[question],
        finding_ids=set(),
    )
    assert isinstance(empty, str)
    assert empty.startswith("Error: field \"digest\":")
    assert "is empty" in empty

    blank = validate_finalize(
        digest="Line one.\n\nLine three.",
        answers={question: "not_found_here"},
        pointers=[],
        questions=[question],
        finding_ids=set(),
    )
    assert isinstance(blank, str)
    assert blank.startswith("Error: field \"digest\":")
    assert "blank line" in blank

    three = validate_finalize(
        digest="One.\nTwo.\nThree.",
        answers={question: "not_found_here"},
        pointers=[],
        questions=[question],
        finding_ids=set(),
    )
    assert isinstance(three, str)
    assert three.startswith("Error: field \"digest\":")
    assert "3 lines" in three
    assert "at most two lines" in three


# --- worker caps -------------------------------------------------------------


def test_parallel_workers_uses_default_for_missing_or_unusable_and_one_for_below_one():
    assert parallel_workers(None) == DEFAULT_MAX_PARALLEL
    assert parallel_workers({}) == DEFAULT_MAX_PARALLEL
    assert parallel_workers({"other": 9}) == DEFAULT_MAX_PARALLEL
    assert parallel_workers({"max_parallel_workers": "nope"}) == DEFAULT_MAX_PARALLEL
    assert parallel_workers({"max_parallel_workers": 0}) == 1
    assert parallel_workers({"max_parallel_workers": -3}) == 1
    assert parallel_workers({"max_parallel_workers": 1}) == 1
    assert parallel_workers({"max_parallel_workers": 7}) == 7


def test_ask_sections_limit_uses_default_for_missing_or_unusable_and_one_for_below_one():
    assert ask_sections_limit(None) == DEFAULT_MAX_ASK_SECTIONS
    assert ask_sections_limit({}) == DEFAULT_MAX_ASK_SECTIONS
    assert ask_sections_limit({"other": 9}) == DEFAULT_MAX_ASK_SECTIONS
    assert ask_sections_limit({"max_ask_sections": "nope"}) == DEFAULT_MAX_ASK_SECTIONS
    assert ask_sections_limit({"max_ask_sections": 0}) == 1
    assert ask_sections_limit({"max_ask_sections": -3}) == 1
    assert ask_sections_limit({"max_ask_sections": 1}) == 1
    assert ask_sections_limit({"max_ask_sections": 7}) == 7


# --- section assignment ------------------------------------------------------


def test_first_visit_rejects_more_than_one_question(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    raw = json.loads(
        ask_sections(
            tmp_path,
            [
                {
                    "section_id": SID,
                    "questions": [
                        "What criterion does this section state?",
                        "What exception does this section state?",
                    ],
                }
            ],
            lookup=lookup,
            worker_runner=lambda **_kwargs: None,
            graph=None,
        )
    )
    row = raw["results"][0]
    assert row["ok"] is False
    assert row["error"].startswith("Error: field \"questions\":")
    assert "2 questions on a first visit" in row["error"]
    assert "exactly one broad question" in row["error"]


def test_ask_sections_rejects_an_empty_section_id(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    question = "What criterion does this section state?"
    for request in (
        {"section_id": "", "questions": [question]},
        {"questions": [question]},
        {"section_id": "  ", "questions": [question]},
    ):
        raw = json.loads(
            ask_sections(
                tmp_path,
                [request],
                lookup=lookup,
                worker_runner=lambda **_kwargs: None,
                graph=None,
            )
        )
        row = raw["results"][0]
        assert row["ok"] is False, request
        assert row["error"].startswith("Error: field \"section_id\":"), row
        assert "is empty" in row["error"]
        assert "list_sections or find_sections" in row["error"]


def test_ask_sections_rejects_a_repeated_section_id(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    raw = ask_sections(
        tmp_path,
        [
            {"section_id": SID, "questions": ["What criterion does this section state?"]},
            {"section_id": SID, "questions": ["What exception does this section state?"]},
        ],
        lookup=lookup,
        worker_runner=lambda **_kwargs: None,
        graph=None,
    )
    assert raw.startswith('Error: field "section_id ')
    assert f"section_id {SID!r}" in raw
    assert "is repeated in this call" in raw
    assert "each section once per call" in raw


def test_decide_finding_rejects_empty_id_and_unknown_decision(tmp_path: Path):
    empty = decide_finding(tmp_path, "  ", "created")
    assert empty.startswith("Error: field \"finding_id\":")
    assert "is empty" in empty
    unknown = decide_finding(tmp_path, "worker-001/f1", "accepted")
    assert unknown.startswith("Error: field \"decision\":")
    assert "'accepted' is not a decision" in unknown
    assert ", ".join(DECISIONS) in unknown


def test_decide_finding_without_node_id_stores_an_empty_target(tmp_path: Path):
    _open(tmp_path, SID)
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    _seed_findings(
        tmp_path,
        [{"id": finding_id, "section_id": SID, "spans": [_span()]}],
    )
    message = decide_finding(tmp_path, finding_id, "rejected", reason="Not a criterion.")
    assert message.startswith("Decided"), message
    stored = store_payload(tmp_path, FINDINGS_STORE)
    row = stored["findings"][finding_id]
    assert row["decision"] == "rejected"
    assert row["decision_reason"] == "Not a criterion."
    assert row["decision_target"] == ""


# --- finish_section / unused nodes / rules -----------------------------------


def test_finish_section_empty_digest_is_rejected_without_a_worker_digest(tmp_path: Path):
    lookup = _lookup({SID: _record(SID)})
    _open(tmp_path, SID)
    refused = finish_section(tmp_path, SID, [], "", lookup=lookup)
    assert refused.startswith("Error: field \"digest\":")
    assert "is empty" in refused
    assert "one or two lines" in refused


def test_finish_section_checks_listed_rules_and_rules_sourced_from_the_section(
    tmp_path: Path,
):
    graph = _graph()
    graph.G.add_node(
        "rule_unrelated",
        type="Rule",
        formula="heart_rate > 0",
        sources=[SID_B],
    )
    graph.G.add_node("dx", type="Diagnosis", Name="Dx", sources=[SID])
    graph.G.add_node(
        "rule_from_section",
        type="Rule",
        formula="heart_rate > 1",
        sources=[SID],
    )
    graph.G.add_node(
        "rule_listed",
        type="Rule",
        formula="heart_rate > 2",
        sources=[SID_B],
    )
    graph.G.add_node(
        "rule_other",
        type="Rule",
        formula="heart_rate > 3",
        sources=[SID_B],
    )
    lookup = _lookup({SID: _record(SID)})
    _open(tmp_path, SID)
    refused = finish_section(
        tmp_path,
        SID,
        ["rule_listed"],
        "Section digest.",
        lookup=lookup,
        graph=graph,
    )
    assert refused.startswith("Error:")
    assert "Rule rule_from_section has no results_in edge" in refused
    assert "Rule rule_listed has no results_in edge" in refused
    assert "rule_unrelated" not in refused
    assert "rule_other" not in refused

    graph.G.add_edge("rule_from_section", "dx", relationship="results_in", relation="results_in")
    graph.G.add_edge("rule_listed", "dx", relationship="results_in", relation="results_in")
    finished = finish_section(
        tmp_path,
        SID,
        ["rule_listed"],
        "Section digest.",
        lookup=lookup,
        graph=graph,
    )
    assert finished.startswith("Finished"), finished


def test_empty_node_ids_are_derived_from_decision_targets(tmp_path: Path):
    graph = _graph()
    graph.G.add_node(
        "rule_listed",
        type="Rule",
        formula="heart_rate > 2",
        sources=[SID_B],
    )
    lookup = _lookup({SID: _record(SID)})
    _open(tmp_path, SID)
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    _seed_findings(
        tmp_path,
        [
            {
                "id": finding_id,
                "section_id": SID,
                "spans": [_span()],
                "decision": "created",
                "decision_target": "rule_listed",
            }
        ],
    )
    refused = finish_section(
        tmp_path,
        SID,
        [],
        "Section digest.",
        lookup=lookup,
        graph=graph,
    )
    assert refused.startswith("Error:")
    assert "Rule rule_listed has no results_in edge" in refused


def test_explicit_node_ids_are_not_replaced_by_decision_targets(tmp_path: Path):
    graph = _graph()
    graph.G.add_node("from_decision", type="ECG", formula="heart_rate > 0", sources=[SID])
    graph.G.add_node(
        "rule_listed",
        type="Rule",
        formula="heart_rate > 2",
        sources=[SID_B],
    )
    lookup = _lookup({SID: _record(SID)})
    _open(tmp_path, SID)
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    _seed_findings(
        tmp_path,
        [
            {
                "id": finding_id,
                "section_id": SID,
                "spans": [_span()],
                "decision": "created",
                "decision_target": "from_decision",
            }
        ],
    )
    refused = finish_section(
        tmp_path,
        SID,
        ["rule_listed"],
        "Section digest.",
        lookup=lookup,
        graph=graph,
    )
    assert refused.startswith("Error:")
    assert "Rule rule_listed has no results_in edge" in refused
    assert "from_decision" not in refused


def test_finish_section_unused_block_uses_singular_when_one_section_remains(
    tmp_path: Path,
):
    graph = _graph()
    graph.G.add_node(
        "orphan_pattern",
        type="ECG",
        Name="Orphan",
        formula="heart_rate > 2",
        sources=[SID],
    )
    lookup = _lookup({SID: _record(SID), SID_B: _record(SID_B)})
    _open(tmp_path, SID)
    _open(tmp_path, SID_B)
    finished = finish_section(
        tmp_path,
        SID,
        ["orphan_pattern"],
        "Section digest.",
        lookup=lookup,
        graph=graph,
    )
    assert finished.startswith("Finished"), finished
    assert "Unused so far, 1 section still open:" in finished
    assert "orphan_pattern (ECG):" in finished
    assert "sections still open" not in finished


# --- content overlap ---------------------------------------------------------


def test_overlap_uses_the_passed_section_when_the_row_omits_section_id():
    """Related-section overlap needs the dispatched section, not wording."""
    graph = _box_graph()
    graph.G.nodes["contiguous_st_elevation_pattern"]["Name"] = "Unrelated Title"
    graph.G.nodes["contiguous_st_elevation_pattern"]["description"] = "Unrelated criterion text."
    graph.G.nodes["contiguous_st_elevation_pattern"]["formula"] = "heart_rate > 9"
    lookup = _box_lookup()
    row = _finding_with_overlap(
        {"id": "worker-001/f1", "statement": BOX_QUOTE},
        graph,
        lookup,
        BOX_SID,
    )
    ids = [item["node_id"] for item in row.get("existing_nodes") or []]
    assert "contiguous_st_elevation_pattern" in ids
    assert row["merge_first"] == merge_first_line("contiguous_st_elevation_pattern")
    from_row = _finding_with_overlap(
        {"id": "worker-001/f1", "statement": BOX_QUOTE, "section_id": BOX_SID},
        graph,
        lookup,
        SID,
    )
    from_row_ids = [item["node_id"] for item in from_row.get("existing_nodes") or []]
    assert "contiguous_st_elevation_pattern" in from_row_ids
    missing = _finding_with_overlap(
        {"id": "worker-001/f1", "statement": BOX_QUOTE},
        graph,
        lookup,
        "",
    )
    missing_ids = [item["node_id"] for item in missing.get("existing_nodes") or []]
    assert "contiguous_st_elevation_pattern" not in missing_ids
    assert "merge_first" not in missing


# --- tree writes -------------------------------------------------------------


def _propose_tools(tmp_path: Path):
    graph = _graph()
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    tools = wrap_graph_writes(
        get_history_graph_tools(graph, history, tmp_path, include_typed_writes=False),
        tmp_path,
        graph=graph,
        history=history,
    )
    apply_v5_tool_contracts(tools)
    by_name = {item.name: item for item in tools}
    return graph, by_name["propose_tree"]


def test_add_nodes_without_findings_name_each_missing_path(tmp_path: Path):
    _graph, propose = _propose_tools(tmp_path)
    message = propose.invoke(
        {
            "nodes": [
                {
                    "action": "add",
                    "type": "Diagnosis",
                    "node_id": "zedq_one",
                    "Name": "Zedq One",
                    "description": "A criterion from the section.",
                    "thoughts": "The worker finding states this criterion.",
                },
                {
                    "action": "add",
                    "type": "Diagnosis",
                    "node_id": "zedq_two",
                    "Name": "Zedq Two",
                    "description": "A second criterion from the section.",
                    "thoughts": "The worker finding states this criterion.",
                },
            ]
        }
    )
    assert message.startswith("Nothing written. Draft kept"), message
    assert "nodes[0].findings is missing" in message
    assert "nodes[1].findings is missing" in message


def test_modify_node_does_not_require_findings(tmp_path: Path):
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    _seed_findings(tmp_path, [{"id": finding_id, "section_id": SID, "spans": [_span()]}])
    graph, _history, tools = _bound_graph(tmp_path)
    wrote = tools["propose_tree"].invoke(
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
    renamed = tools["propose_tree"].invoke(
        {
            "nodes": {
                "action": "modify",
                "node_id": "zedq_pattern",
                "Name": "Zedq Pattern Renamed",
                "thoughts": "Rename from the same section without a new finding.",
            }
        }
    )
    assert renamed.startswith("Wrote"), renamed
    assert graph.G.nodes["zedq_pattern"]["Name"] == "Zedq Pattern Renamed"
