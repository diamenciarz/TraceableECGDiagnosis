"""STA-101: invalid formulas report parse errors, not guessed variable names."""

from __future__ import annotations

from pathlib import Path

import pytest

from graph_building.GraphBuilder import GraphBuilder, formula_variable_names
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import SectionRecord
from graph_building.tool_schema import TOOL_SPECS

S1 = "Book/V2/0"
QUOTE = "Sex-specific ST thresholds apply."


def _span(text=QUOTE, section_id=S1, body=QUOTE):
    start = body.find(text)
    assert start >= 0, text
    return {
        "section_id": section_id,
        "source_id": "Book",
        "source_version": "2",
        "section": "Criteria",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }


def _cite():
    return {
        "thoughts": "The section states this criterion.",
        "quote": _span(),
    }


def _bind(graph) -> None:
    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=QUOTE, source_version="2")

    graph.set_section_record_lookup(lookup)


def _bound(tmp_path: Path):
    graph = GraphBuilder()
    _bind(graph)
    graph.set_persist_quotes(False)
    history = NodeHistoryLog(tmp_path, agent_name="test")
    tools = {item.name: item for item in get_history_graph_tools(graph, history, tmp_path)}
    return graph, tools["propose_tree"]


def _tree(*nodes):
    return {"nodes": list(nodes)}


def _patient(node_id: str, **extra):
    return {
        "action": "add",
        "node_id": node_id,
        "type": "Patient",
        "Name": node_id.replace("_", " ").title(),
        "datatype": "string",
        "description": node_id,
        "subject_key": node_id,
        **_cite(),
        **extra,
    }


def _rule(node_id: str, formula: str, **extra):
    return {
        "action": "add",
        "node_id": node_id,
        "type": "Rule",
        "Name": node_id.replace("_", " ").title(),
        "formula": formula,
        "description": node_id,
        **_cite(),
        **extra,
    }


def test_formula_variable_names_rejects_unbalanced_syntax_with_column():
    with pytest.raises(ValueError) as exc:
        formula_variable_names("(sex == 'F' and age >= 65")
    message = str(exc.value)
    assert message.startswith("formula does not parse:")
    assert "'(' was never closed" in message
    assert "(col " in message
    assert "Variable" not in message


def test_formula_variable_names_treats_string_literals_as_non_variables():
    assert formula_variable_names("sex == 'F'") == ["sex"]
    assert set(formula_variable_names("sex == 'M' or sex == 'F'")) == {"sex"}


def test_verify_formula_with_string_literals_and_existing_patient_nodes():
    gb = GraphBuilder()
    _bind(gb)
    gb.set_persist_quotes(False)
    result = gb.define_patient_node(
        "sex",
        "string",
        "patient sex",
        [S1],
        quote=_span(),
        Name="Sex",
    )
    assert "successfully" in result.lower(), result
    gb._GraphBuilder__verify_formula("sex == 'F'", allowed_types={"Patient"})
    gb._GraphBuilder__verify_formula(
        "sex == 'M' or sex == 'F'",
        allowed_types={"Patient"},
    )


def test_propose_tree_unbalanced_formula_reports_parse_not_variable(tmp_path: Path):
    _graph, propose = _bound(tmp_path)
    message = propose.invoke(
        _tree(
            _patient("sex"),
            _patient("age", datatype="number", subject_key="age"),
            _rule("rule_female_threshold", "(sex == 'F' and age >= 65"),
        )
    )
    assert message.startswith("Nothing written.")
    assert "formula does not parse:" in message
    assert "(col " in message
    assert "Variable 'F'" not in message
    assert "does not correspond to any existing node" not in message


def test_propose_tree_string_literal_formula_validates_against_patient_nodes(tmp_path: Path):
    _graph, propose = _bound(tmp_path)
    message = propose.invoke(
        _tree(
            _patient("sex"),
            _rule("rule_female", "sex == 'F'"),
            _rule("rule_either_sex", "sex == 'M' or sex == 'F'"),
        )
    )
    assert message.startswith("Wrote"), message


def test_propose_tree_description_mentions_string_patient_comparison():
    description = TOOL_SPECS["propose_tree"]["description"]
    assert isinstance(description, str)
    assert "sex == 'F'" in description
    assert "datatype string" in description


def test_blank_formula_names_nothing():
    from graph_building.GraphBuilder import formula_variable_names

    assert formula_variable_names("") == []
    assert formula_variable_names("   ") == []
