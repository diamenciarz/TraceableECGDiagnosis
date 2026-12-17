"""Case B / B2: a branch the lead cannot encode yet is an explicit `deferred` field, not free text.

`deferred` on a propose_tree node creates one open task; `validate_graph` and `save_graph` list the
open tasks and never refuse a save because of one. A `quoted_branch_not_encoded` flag closes with
`task_added` only while an open task names the node, and with `false_flag` only with a reason that
quotes the source. Real V8 tools, real checks, real history; no model.
"""

from __future__ import annotations

from pathlib import Path

from graph_building.kb_checks import BRANCH_CHECK, collect_check_rows, resolve_flags
from graph_building.node_history import NodeHistoryLog
from graph_building.run_state import discard_run_state
from graph_building.tasks import add_task_row, open_task_lines
from tests.graph_building.caseB_builder_helpers import (
    A9,
    allowlist_sections,
    load_slice,
    record_quote,
    section_lookup,
)
from tests.graph_building.test_sta381_v8 import SECTION, _builder, _patients, _tools


def _rule_graph(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    created = graph.define_rule_node("branch_rule", "a or b", "Two arms", ["-1"], Name="Branch Rule")
    assert "defined successfully" in str(created), created
    graph.G.nodes["branch_rule"]["sources"] = [SECTION]
    return graph


def test_deferred_field_creates_one_task_and_free_text_creates_none(tmp_path: Path):
    graph = _rule_graph(tmp_path)
    tools, _module = _tools(tmp_path, graph)
    free_text = tools["propose_tree"].invoke(
        {
            "thoughts": "I will add the other leads later, TODO, deferred.",
            "nodes": {"node_id": "branch_rule", "action": "modify", "description": "Two arms, one more later"},
        }
    )
    assert str(free_text).startswith("Wrote"), free_text
    assert open_task_lines(tmp_path) == []  # no regex scan of the messages
    deferred = tools["propose_tree"].invoke(
        {
            "thoughts": "The quote also states a lead branch the features cannot express yet.",
            "nodes": {
                "node_id": "branch_rule",
                "action": "modify",
                "description": "Two arms",
                "deferred": "V7-V9 branch: no ECG feature for those leads",
            },
        }
    )
    assert str(deferred).startswith("Wrote"), deferred
    assert open_task_lines(tmp_path) == ["t1: branch_rule: V7-V9 branch: no ECG feature for those leads"]
    assert "deferred" not in graph.G.nodes["branch_rule"]  # a task, not a node attribute

    validated = tools["validate_graph"].invoke({})
    assert validated.startswith("OK: no hygiene flags.") and "Open tasks (1): t1: branch_rule" in validated
    saved = tools["save_graph"].invoke({})
    assert saved.startswith("Final graph saved") and "Open tasks (1): t1: branch_rule" in saved
    discard_run_state(tmp_path)


def test_quoted_branch_flag_closes_with_a_task_or_a_quoted_false_flag(tmp_path: Path):
    graph = load_slice("kb_build1_stemi_slice.graphml")
    sections = {sid: {"title": "Recommendations", "text": text} for sid, text in allowlist_sections().items()}
    graph.set_section_record_lookup(section_lookup(sections))
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    history.bind_sections(section_lookup(sections))
    rule = "acute_ischemia_st_threshold_criteria"
    text = sections[f"{A9}/6"]["text"]
    record_quote(history, rule, f"{A9}/6", text, text, "Recommendations")

    from graph_building.run_state import AUDIT_FLAGS_STORE, RunState

    state = RunState.for_run(tmp_path)
    state.enable_store(AUDIT_FLAGS_STORE)
    state.attach_graph(graph)
    rows, _hints = collect_check_rows(graph, tmp_path)
    branch = [r for r in rows if r["check"] == BRANCH_CHECK and r["item"] == rule]
    other_leads = next(r for r in branch if '"all other leads"' in r["issue"])
    v7 = next(r for r in branch if '"V7-V9"' in r["issue"])

    quoted = "the threshold value for abnormal J-point elevation in V7 through V9 should be 0.05 mV"
    assert quoted in text
    result = resolve_flags(
        graph,
        tmp_path,
        [
            {"flag_id": other_leads["flag_id"], "outcome": "task_added", "reason": "Will add it."},
            {"flag_id": v7["flag_id"], "outcome": "false_flag", "reason": "Not needed here."},
            {"flag_id": v7["flag_id"], "outcome": "false_flag", "reason": f"The source says {quoted}"},
        ],
    )
    ok = [item["ok"] for item in result["results"]]
    assert ok == [False, False, True]
    assert "add_task first" in result["results"][0]["error"] or "open task" in result["results"][0]["error"]
    assert "quotes at least 20 characters" in result["results"][1]["error"]

    add_task_row(tmp_path, f"{rule}: encode all other leads (1 mm)", "Tracked from the quoted branch check.")
    closed = resolve_flags(
        graph, tmp_path, [{"flag_id": other_leads["flag_id"], "outcome": "task_added", "reason": "Tracked as t1."}]
    )
    assert closed["results"][0]["ok"] is True
    assert other_leads["flag_id"] not in closed["open"]
    discard_run_state(tmp_path)
