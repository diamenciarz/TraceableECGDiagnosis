"""STA-508: source gates, shared caveats and lossless merges, through the real V8 lead tools.

The lead is the real V8 loop (real tools, real write wrapper, real findings store); only the
model transport is scripted. Ids and text are generic; nothing here names a clinical rule.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from graph_building.tool_schema import extract_examples
from tests.graph_building.kb_lead_harness import Lead, Turn, builder, call_id, patients, tool_results
from tests.graph_building.test_lead_worker import SID, _section_lookup, _seed_findings, _span


def _graph() -> Any:
    graph = builder()
    graph.set_persist_quotes(True)
    graph.set_section_record_lookup(_section_lookup())
    return graph


def _seed(tmp_path: Path, count: int = 8) -> None:
    _seed_findings(
        tmp_path,
        [
            {"id": f"worker-001/f{n}", "section_id": SID, "statement": f"Statement {n}.", "spans": [_span()]}
            for n in range(1, count + 1)
        ],
    )


def _description(body: dict[str, Any], tool: str) -> str:
    for item in body["tools"]:
        function = item.get("function") or item
        if function["name"] == tool:
            return str(function["description"])
    raise AssertionError(tool)


def _example(description: str, marker: str) -> dict[str, Any]:
    for example in extract_examples(description):
        if marker in json.dumps(example):
            return json.loads(json.dumps(example))
    raise AssertionError(marker)


def _diagnoses(*ids: str) -> dict[str, Any]:
    return {
        "nodes": [
            {
                "node_id": node,
                "action": "add",
                "type": "Diagnosis",
                "Name": node.replace("_", " ").title(),
                "description": f"{node} condition.",
                "findings": [f"worker-001/f{n}"],
            }
            for n, node in enumerate(ids, start=1)
        ],
        "thoughts": "Conditions the source names.",
    }


def _run(tmp_path: Path, graph: Any, plan: list[tuple[str, Any]]) -> Lead:
    def script(index: int, bodies: list[dict[str, Any]]) -> Turn:
        if index >= len(plan):
            return Turn([])
        name, args = plan[index]
        return Turn([(name, args(bodies[0]) if callable(args) else args)])

    lead = Lead(tmp_path, graph, script)
    lead.run()
    return lead


def test_fix1_rule_contract_carries_the_gate_and_its_worked_example_commits(tmp_path: Path):
    graph = _graph()
    patients(graph, ("ratio_above_one", "extra_lead_not_recorded"))
    _seed(tmp_path)
    plan = [("propose_tree", lambda body: _example(_description(body, "propose_tree"), "extra_lead_not_recorded"))]
    lead = _run(tmp_path, graph, plan)
    description = _description(lead.bodies[0], "propose_tree")
    assert "keeps every gate or precondition" in description
    result = tool_results(lead.bodies[-1])[call_id(0)]
    assert "Draft: committed" in result, result
    formula = graph.G.nodes["rule_ratio_high_when_extra_missing"]["formula"]
    assert "ratio_above_one" in formula and "extra_lead_not_recorded" in formula


def test_fix2_caveat_contract_targets_every_branch_and_its_worked_example_commits(tmp_path: Path):
    graph = _graph()
    _seed(tmp_path)
    plan = [
        ("propose_tree", _diagnoses("dx_branch_one", "dx_branch_two")),
        ("propose_tree", lambda body: _example(_description(body, "propose_tree"), "q_shared_limit")),
    ]
    lead = _run(tmp_path, graph, plan)
    assert "one Qualifier whose `targets` lists every node it covers" in _description(lead.bodies[0], "propose_tree")
    assert "Draft: committed" in tool_results(lead.bodies[-1])[call_id(1)]
    covered = {dst for _src, dst, d in graph.G.out_edges("q_shared_limit", data=True) if d.get("relationship") == "qualifies"}
    assert covered == {"dx_branch_one", "dx_branch_two"}


def test_fix3_merged_into_a_textless_node_is_refused_or_carries_the_text(tmp_path: Path):
    graph = _graph()
    _seed(tmp_path)
    qualifier = {
        "nodes": [
            {
                "node_id": "q_dx_note",
                "action": "add",
                "type": "Qualifier",
                "Name": "Dx Note",
                "text": "Merged finding content.",
                "targets": ["dx_one"],
                "effect": {"kind": "interpret", "how": "Mention it."},
                "condition": {"type": "text", "text": "The note applies."},
                "findings": ["worker-001/f2"],
            }
        ],
        "thoughts": "Content kept on a Qualifier.",
    }
    plan = [
        ("propose_tree", _diagnoses("dx_one")),
        ("propose_tree", {"nodes": [{"node_id": "dx_one", "action": "modify", "findings": ["worker-001/f3"]}], "thoughts": "t"}),
        ("decide_finding", {"finding_id": "worker-001/f5", "decision": "merged_into", "node_id": "dx_one"}),
        ("propose_tree", qualifier),
        ("decide_finding", {"finding_id": "worker-001/f5", "decision": "merged_into", "node_id": "dx_one"}),
        (
            "propose_tree",
            {
                "nodes": [{"node_id": "dx_one", "action": "modify", "description": "Carries f6 content.", "findings": ["worker-001/f6"]}],
                "thoughts": "t",
            },
        ),
    ]
    lead = _run(tmp_path, graph, plan)
    results = tool_results(lead.bodies[-1])
    for turn in (1, 2, 4):
        assert "no text or formula field" in results[call_id(turn)], (turn, results[call_id(turn)])
        assert "Qualifier" in results[call_id(turn)]
    assert "q_dx_note" not in results[call_id(2)]
    assert "q_dx_note" in results[call_id(4)]  # once a Qualifier covers it, the refusal names it
    assert "Draft: committed" in results[call_id(3)]
    assert "Draft: committed" in results[call_id(5)]
    assert graph.G.nodes["dx_one"]["description"] == "Carries f6 content."
