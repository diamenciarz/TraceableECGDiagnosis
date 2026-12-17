"""STA-510: a between-lead comparison of signed ST values carries its polarity and magnitude term.

The lead is the real V8 loop (real tools, real write wrapper, real findings store); only the model transport
is scripted. Nothing here names a clinical rule, a vessel or a source.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from graph_building.signed_comparison import ungated_signed_comparisons
from graph_building.tool_schema import extract_examples
from tests.graph_building.kb_lead_harness import Lead, Turn, builder, call_id, tool_results
from tests.graph_building.test_lead_worker import SID, _section_lookup, _seed_findings, _span

A = "ST_deviation_J_point_lead_V5"
B = "ST_deviation_J_point_lead_V6"


def _graph() -> Any:
    graph = builder()
    graph.set_persist_quotes(True)
    graph.set_section_record_lookup(_section_lookup())
    return graph


def _seed(tmp_path: Path) -> None:
    _seed_findings(
        tmp_path,
        [
            {"id": f"worker-001/f{n}", "section_id": SID, "statement": f"Statement {n}.", "spans": [_span()]}
            for n in range(1, 9)
        ],
    )


def _description(body: dict[str, Any], tool: str) -> str:
    for item in body["tools"]:
        function = item.get("function") or item
        if function["name"] == tool:
            return str(function["description"])
    raise AssertionError(tool)


def _rule(node_id: str, formula: str, finding: str = "worker-001/f1") -> dict[str, Any]:
    return {
        "nodes": [
            {
                "node_id": node_id,
                "action": "add",
                "type": "Rule",
                "Name": node_id.replace("_", " ").title(),
                "formula": formula,
                "description": "Comparison between two leads.",
                "findings": [finding],
            }
        ],
        "thoughts": "t",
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


def test_contract_names_the_precondition_and_its_worked_example_commits(tmp_path: Path):
    graph = _graph()
    _seed(tmp_path)

    def example(body: dict[str, Any]) -> dict[str, Any]:
        for item in extract_examples(_description(body, "propose_tree")):
            if "rule_larger_in_lead_b_when_elevated" in json.dumps(item):
                return json.loads(json.dumps(item))
        raise AssertionError("worked example missing")

    lead = _run(tmp_path, graph, [("propose_tree", example)])
    description = _description(lead.bodies[0], "propose_tree")
    assert "never stands alone" in description and "polarity and magnitude" in description
    assert "Draft: committed" in tool_results(lead.bodies[-1])[call_id(0)]
    assert ">=" in graph.G.nodes["rule_larger_in_lead_b_when_elevated"]["formula"]


def test_ungated_comparison_is_refused_naming_the_term_and_gated_versions_commit(tmp_path: Path):
    graph = _graph()
    _seed(tmp_path)
    plan = [
        ("propose_tree", _rule("r_bare", f"{A} > {B}")),
        ("propose_tree", _rule("r_other_lead_only", f"({A} > {B}) and (ST_deviation_J_point_lead_I >= 0)")),
        ("propose_tree", _rule("r_in_or_branch", f"(({A} > {B}) and ({A} >= 1)) or ({B} > {A})")),
        ("discard_draft", {}),
        ("propose_tree", _rule("r_gated", f"({A} > {B}) and ({A} >= 1)")),
    ]
    lead = _run(tmp_path, graph, plan)
    results = tool_results(lead.bodies[-1])
    for turn in (0, 1, 2):
        assert "signed_comparison_precondition" in results[call_id(turn)], (turn, results[call_id(turn)])
        assert "polarity or magnitude term" in results[call_id(turn)]
    assert "Draft: committed" in results[call_id(4)], results[call_id(4)]
    assert "r_bare" not in graph.G and "r_other_lead_only" not in graph.G
    assert graph.G.has_node("r_gated")


def test_a_parent_node_that_states_the_level_gates_the_comparison(tmp_path: Path):
    graph = _graph()
    _seed(tmp_path)
    parent = {
        "nodes": [
            {
                "node_id": "elevated_in_compared_lead",
                "action": "add",
                "type": "ECG",
                "Name": "Elevated In Compared Lead",
                "datatype": "bool",
                "formula": f"{A} >= 1",
                "description": "Elevation is present.",
                "findings": ["worker-001/f2"],
            }
        ],
        "thoughts": "t",
    }
    plan = [
        ("propose_tree", parent),
        ("propose_tree", _rule("r_with_parent", f"({A} > {B}) and elevated_in_compared_lead", "worker-001/f3")),
    ]
    lead = _run(tmp_path, graph, plan)
    results = tool_results(lead.bodies[-1])
    assert "Draft: committed" in results[call_id(0)], results[call_id(0)]
    assert "Draft: committed" in results[call_id(1)], results[call_id(1)]


def test_checker_ignores_comparisons_that_are_not_between_signed_leads():
    def resolve(name: str) -> tuple[bool, str]:
        return name.startswith("ST_"), ""

    assert ungated_signed_comparisons("ST_a > 1", resolve) == []
    assert ungated_signed_comparisons("ST_a > ST_a", resolve) == []
    assert ungated_signed_comparisons("ratio > other", resolve) == []
    assert ungated_signed_comparisons("ST_a > ST_b", resolve) == ["ST_a > ST_b"]
    assert ungated_signed_comparisons("ST_a > ST_b and ST_b >= 0", resolve) == []
