"""STA-152: formula-first hints when a Qualifier restates a Rule."""

from pathlib import Path

from graph_building.GraphBuilder import GraphBuilder
from graph_building.formula_overlap import formula_overlap, format_formula_first_hint
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from graph_building.tool_descriptions import ADD_CITATION, DEFINE_QUALIFIER
from graph_building.tree_write import _status_text

V2 = "ST_deviation_J_point_lead_V2"
S1 = "Book/V2/0"
QUOTE = "Criterion text for testing."


def _span(text=QUOTE, section_id=S1, body=QUOTE):
    start = body.find(text)
    assert start >= 0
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


def _bind(graph: GraphBuilder, body: str = QUOTE) -> None:
    from kb.quote_spans import SectionRecord

    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=body, source_version="2")

    graph.set_section_record_lookup(lookup)


def _builder() -> GraphBuilder:
    graph = GraphBuilder()
    _bind(graph)
    graph.set_persist_quotes(False)
    return graph


def _bound(graph: GraphBuilder, tmp_path: Path):
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    tools = {item.name: item for item in get_history_graph_tools(graph, history, tmp_path)}
    return tools["propose_tree"], graph


def _seed_rule_tree(graph: GraphBuilder) -> None:
    graph.define_ecg_node(V2, float, V2, V2, ["-1"], Name="ST V2")
    graph.define_patient_node("age", "number", "age", ["-1"], Name="Age")
    graph.define_patient_node("sex", "string", "sex", ["-1"], Name="Sex")
    graph.define_diagnosis_node("Anterior_STEMI", "Anterior STEMI", ["-1"], Name="Anterior STEMI")
    graph.define_rule_node(
        "STE_Men_Over40",
        f"age >= 40 and sex == 'M' and {V2} >= 2",
        "Men over 40 ST threshold",
        ["-1"],
        diagnosis="Anterior_STEMI",
        Name="STE Men Over 40",
    )


def _qualifier_item(
    node_id: str,
    text: str,
    *,
    incoming=None,
    outgoing=None,
) -> dict:
    return {
        "action": "add",
        "type": "Qualifier",
        "node_id": node_id,
        "Name": node_id.replace("_", " ").title(),
        "text": text,
        "activation": "always",
        "effect": {"kind": "interpret", "how": "Restates a numeric cut-off in prose."},
        "description": node_id,
        "outgoing": outgoing or [{"to": "Anterior_STEMI", "relationship": "qualifies"}],
        "incoming": incoming or [],
        **_cite(),
    }


def test_formula_overlap_finds_shared_feature_and_number():
    graph = _builder()
    _seed_rule_tree(graph)
    item = {
        "raw": {
            "type": "Qualifier",
            "text": f"Men over 40 need {V2} at least 2 mm.",
        },
        "incoming": [],
        "outgoing": [{"to": "Anterior_STEMI", "relationship": "qualifies"}],
        "node_name": "Q_ST_age",
    }
    rows = formula_overlap(graph.G, item)
    assert len(rows) == 1
    assert rows[0]["rule"] == "STE_Men_Over40"
    assert V2 in rows[0]["shared_inputs"]
    assert 2.0 in rows[0]["shared_numbers"]


def test_formula_overlap_empty_when_nothing_shared():
    graph = _builder()
    _seed_rule_tree(graph)
    item = {
        "raw": {
            "type": "Qualifier",
            "text": "Unrelated pacing artifact note.",
        },
        "incoming": [],
        "outgoing": [{"to": "Anterior_STEMI", "relationship": "qualifies"}],
        "node_name": "Q_other",
    }
    assert formula_overlap(graph.G, item) == []


def test_propose_tree_hint_on_overlap_and_still_writes_qualifier(tmp_path: Path):
    graph = _builder()
    _seed_rule_tree(graph)
    propose, graph = _bound(graph, tmp_path)
    message = propose.invoke(
        {
            "nodes": _qualifier_item(
                "Q_ST_age",
                f"For men over 40, {V2} must reach 2 mm.",
            )
        }
    )
    assert message.startswith("Wrote 1 node")
    assert "Hint: Rule STE_Men_Over40 already uses" in message
    assert V2 in message
    assert "2.0" in message or "2" in message
    assert "add_citation on STE_Men_Over40" in message
    assert graph.G.has_node("Q_ST_age")


def test_propose_tree_no_hint_without_overlap(tmp_path: Path):
    graph = _builder()
    _seed_rule_tree(graph)
    propose, graph = _bound(graph, tmp_path)
    message = propose.invoke(
        {
            "nodes": _qualifier_item(
                "Q_unrelated",
                "Artifact from electrode motion only.",
            )
        }
    )
    assert message.startswith("Wrote 1 node")
    assert "Hint:" not in message
    assert graph.G.has_node("Q_unrelated")


def test_draft_status_text_includes_hint_when_valid():
    graph = _builder()
    _seed_rule_tree(graph)
    draft = {
        "Q_ST_age": _qualifier_item(
            "Q_ST_age",
            f"Restates {V2} threshold 2.",
        )
    }
    text = _status_text(draft, [], graph)
    assert "Draft:" in text
    assert "Hint: Rule STE_Men_Over40" in text


def test_format_formula_first_hint_example():
    hint = format_formula_first_hint(
        "Q_ST_age",
        {"rule": "STE_Men_Over40", "shared_inputs": [V2], "shared_numbers": [2.0]},
    )
    assert "STE_Men_Over40" in hint
    assert "Q_ST_age" in hint
    assert "add_citation" in hint


def test_skill_and_descriptions_have_paced_example_without_lbbb():
    skill = Path("data/graph_building/agents/V5/skills/qualifiers.md").read_text(encoding="utf-8")
    assert "Formula first" in skill
    assert "paced rhythm" in skill.lower()
    assert "add_citation" in skill
    assert "Sgarbossa" not in skill
    assert "LBBB" not in skill
    assert "Q_Paced_STT" in DEFINE_QUALIFIER
    assert "Paced rhythm limits ST-T reading" in DEFINE_QUALIFIER
    assert "STE_Men_Over40" in ADD_CITATION
    assert "Sgarbossa" not in DEFINE_QUALIFIER
    assert "LBBB" not in DEFINE_QUALIFIER
