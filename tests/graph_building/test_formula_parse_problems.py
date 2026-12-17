"""An unparseable formula is a returned tool problem, never an exception out of a tool.

Every test drives the V8 lead's real tool list (``module.build_tools``) and the real
formula parser. Nothing is mocked.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest

from graph_building.GraphBuilder import GraphBuilder
from graph_building.formula_overlap import formula_overlap
from graph_building.paths import BUILTIN_SOURCE_ID
from tests.graph_building.test_sta381_v8 import SECTION, _builder, _patients, _tools

BAD = "(a and b"
PARSE_MESSAGE = "formula does not parse: '(' was never closed (col 1)"


def _snapshot(graph: GraphBuilder) -> tuple[list, list]:
    return (
        sorted((name, sorted(map(str, data.items()))) for name, data in graph.G.nodes(data=True)),
        sorted((a, b, sorted(map(str, data.items()))) for a, b, data in graph.G.edges(data=True)),
    )


def _rule(node_id: str, formula: str) -> dict:
    return {
        "action": "add",
        "type": "Rule",
        "node_id": node_id,
        "Name": node_id.title(),
        "description": "Rule",
        "formula": formula,
    }


def test_propose_tree_add_with_unclosed_paren_returns_problem(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    tools, _module = _tools(tmp_path, graph)
    before = _snapshot(graph)

    result = str(tools["propose_tree"].invoke({"thoughts": "Add a rule.", "nodes": _rule("bad_rule", BAD)}))

    assert "nodes[0].formula" in result, result
    assert PARSE_MESSAGE in result, result
    assert "bad_rule" not in graph.G
    assert _snapshot(graph) == before


def test_propose_tree_modify_with_unclosed_paren_returns_problem(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    created = graph.define_rule_node("my_rule", "a or b", "My rule", [BUILTIN_SOURCE_ID], Name="My rule")
    assert "defined successfully" in str(created), created
    graph.G.nodes["my_rule"]["sources"] = [SECTION]
    tools, _module = _tools(tmp_path, graph)
    before = _snapshot(graph)

    result = str(
        tools["propose_tree"].invoke(
            {"thoughts": "Change it.", "nodes": {"action": "modify", "node_id": "my_rule", "formula": BAD}}
        )
    )

    assert "nodes[0].formula" in result, result
    assert PARSE_MESSAGE in result, result
    assert graph.G.nodes["my_rule"]["formula"] == "a or b"
    assert _snapshot(graph) == before


def test_propose_tree_reports_parse_problem_beside_other_nodes(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    tools, _module = _tools(tmp_path, graph)
    before = _snapshot(graph)

    result = str(
        tools["propose_tree"].invoke(
            {
                "thoughts": "Two rules, one broken.",
                "nodes": [_rule("good_rule", "a and b"), _rule("bad_rule", BAD)],
            }
        )
    )

    assert "nodes[1].formula" in result, result
    assert PARSE_MESSAGE in result, result
    assert _snapshot(graph) == before


def test_modify_node_tool_returns_parse_error(tmp_path: Path):
    graph = _builder()
    _patients(graph)
    graph.define_rule_node("my_rule", "a or b", "My rule", [BUILTIN_SOURCE_ID], Name="My rule")
    graph.G.nodes["my_rule"]["sources"] = [SECTION]
    before = _snapshot(graph)

    result = str(graph.modify_node("my_rule", new_formula=BAD))
    assert PARSE_MESSAGE in result, result
    assert _snapshot(graph) == before


@pytest.mark.parametrize(
    ("define", "args"),
    [
        ("define_rule_node", ("r1", BAD, "R1", [BUILTIN_SOURCE_ID])),
        ("define_patient_node", ("p1", "bool", "P1", [BUILTIN_SOURCE_ID])),
    ],
)
def test_define_tools_return_parse_error(define: str, args: tuple):
    graph = _builder()
    _patients(graph)
    before = _snapshot(graph)
    kwargs = {"Name": "X"}
    if define == "define_patient_node":
        kwargs["formula"] = BAD
    result = str(getattr(graph, define)(*args, **kwargs))
    assert PARSE_MESSAGE in result, result
    assert _snapshot(graph) == before


def test_formula_overlap_skips_stored_rule_with_unparseable_formula():
    graph = nx.DiGraph()
    graph.add_node("dx", type="Diagnosis")
    graph.add_node("rule", type="Rule", formula=BAD)
    graph.add_edge("rule", "dx", relationship="results_in")
    item = {
        "node_name": "q",
        "raw": {"type": "Qualifier", "text": "a and b", "outgoing": [{"to": "dx", "relationship": "qualifies"}]},
    }
    assert formula_overlap(graph, item) == []
