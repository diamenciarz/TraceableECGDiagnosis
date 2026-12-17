"""Diagnosis names are boolean rule inputs, and a dependency loop is rejected."""

from pathlib import Path

import networkx as nx
import numpy as np

from graph_building.GraphBuilder import GraphBuilder
from graph_building.dependency_cycles import find_dependency_cycle
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import SectionRecord
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.provenance import SymptomEvaluation
from tests.graph_building.test_tree_write import (
    _bound,
    _builder,
    _diagnosis,
    _rule,
    _tree,
)

S1 = "ECG_Emergency_Decision_Making/V1/1"
BODY = "STEMI excerpt in this section. more ST elevation in lead III."


def _gb() -> GraphBuilder:
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    _remember(graph)
    return graph


def _snap(graph: nx.DiGraph) -> tuple:
    nodes = tuple(sorted(str(node) for node in graph.nodes))
    edges = tuple(sorted(
        (
            str(src),
            str(dst),
            str((graph.get_edge_data(src, dst) or {}).get("relationship")),
        )
        for src, dst in graph.edges
    ))
    formulas = tuple(sorted(
        (str(node), graph.nodes[node].get("formula"))
        for node in graph.nodes
        if graph.nodes[node].get("formula")
    ))
    return nodes, edges, formulas


def _dx(graph: GraphBuilder, name: str) -> None:
    message = graph.define_diagnosis_node(name, name, ["-1"], Name=name.replace("_", " ").title())
    assert "successfully" in message, message


def _define_rule(graph: GraphBuilder, name: str, formula: str, diagnosis: str = "") -> str:
    return graph.define_rule_node(
        name,
        formula,
        name,
        [S1],
        quote=_span(),
        diagnosis=diagnosis,
        Name=f"Rule {name.replace('_', ' ').title()}",
    )


def _span(text: str = "STEMI excerpt", section_id: str = S1, body: str = BODY) -> dict:
    start = body.find(text)
    assert start >= 0, text
    return {
        "section_id": section_id,
        "source_id": "Book",
        "source_version": "1",
        "section": "Criteria",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }


def _remember(graph: GraphBuilder) -> None:
    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=BODY, source_version="1")

    graph.set_section_record_lookup(lookup)


def _ir(n_beats: int = 0):
    return type("IR", (), {"beats": [object()] * n_beats})()


def _edge(graph, src: str, dst: str, relationship: str) -> None:
    graph.add_edge(src, dst, relationship=relationship, relation=relationship)


def test_find_dependency_cycle_ignores_subtype_of_and_names_a_real_loop():
    graph = nx.DiGraph()
    graph.add_node("child", type="Diagnosis")
    graph.add_node("parent", type="Diagnosis")
    graph.add_node("rule", type="Rule")
    _edge(graph, "child", "parent", "subtype_of")
    _edge(graph, "parent", "child", "subtype_of")
    assert find_dependency_cycle(graph) is None

    _edge(graph, "child", "rule", "triggers")
    _edge(graph, "rule", "child", "results_in")
    assert find_dependency_cycle(graph) == "Loop: child -> rule -> child"


def test_define_rule_accepts_a_diagnosis_boolean_and_writes_triggers():
    graph = _gb()
    _dx(graph, "stemi")
    _dx(graph, "anterior")
    broad = _define_rule(graph, "broad", "heart_rate > 60", "stemi")
    specific = _define_rule(graph, "specific", "stemi and heart_rate > 100", "anterior")
    assert "successfully" in broad
    assert "successfully" in specific
    assert graph.G.edges["stemi", "specific"]["relationship"] == "triggers"
    assert graph.G.edges["specific", "anterior"]["relationship"] == "results_in"
    assert graph.G.edges["broad", "stemi"]["relationship"] == "results_in"


def test_define_rule_rejects_a_direct_loop_and_leaves_the_graph():
    graph = _gb()
    _dx(graph, "stemi")
    before = _snap(graph.G)
    message = _define_rule(graph, "stemi_rule", "stemi", "stemi")
    assert message == "Error: Loop: stemi -> stemi_rule -> stemi"
    assert _snap(graph.G) == before
    assert not graph.G.has_node("stemi_rule")


def test_define_rule_rejects_a_three_step_loop_and_leaves_the_graph():
    graph = _gb()
    for name in ("dx_a", "dx_b", "dx_c"):
        _dx(graph, name)
    assert "successfully" in _define_rule(graph, "rule_ab", "dx_a", "dx_b")
    assert "successfully" in _define_rule(graph, "rule_bc", "dx_b", "dx_c")
    before = _snap(graph.G)
    message = _define_rule(graph, "rule_ca", "dx_c", "dx_a")
    assert message == (
        "Error: Loop: dx_a -> rule_ab -> dx_b -> rule_bc -> dx_c -> rule_ca -> dx_a"
    )
    assert _snap(graph.G) == before
    assert not graph.G.has_node("rule_ca")


def test_define_rule_does_not_count_subtype_of_as_a_dependency():
    graph = _gb()
    _dx(graph, "parent")
    _dx(graph, "child")
    linked = graph.add_or_update_edge("child", "parent", "subtype_of", ["-1"])
    assert linked.startswith("Edge")
    message = _define_rule(graph, "broad", "parent", "child")
    assert "successfully" in message
    assert graph.G.edges["parent", "broad"]["relationship"] == "triggers"
    assert graph.G.edges["child", "parent"]["relationship"] == "subtype_of"


def test_modify_formula_rejects_a_direct_loop_and_leaves_the_graph():
    graph = _gb()
    _dx(graph, "stemi")
    assert "successfully" in _define_rule(graph, "stemi_rule", "heart_rate > 60", "stemi")
    before = _snap(graph.G)
    message = graph.modify_node("stemi_rule", new_formula="stemi")
    assert message == "Error: Loop: stemi -> stemi_rule -> stemi"
    assert _snap(graph.G) == before
    assert graph.G.nodes["stemi_rule"]["formula"] == "heart_rate > 60"


def test_modify_diagnosis_rejects_a_direct_loop_and_leaves_the_graph():
    graph = _gb()
    _dx(graph, "stemi")
    _dx(graph, "anterior")
    assert "successfully" in _define_rule(graph, "specific", "stemi", "anterior")
    before = _snap(graph.G)
    message = graph.modify_node("specific", new_diagnosis="stemi")
    assert message == "Error: Loop: stemi -> specific -> stemi"
    assert _snap(graph.G) == before
    assert graph.G.edges["specific", "anterior"]["relationship"] == "results_in"


def test_modify_formula_rejects_a_three_step_loop_and_leaves_the_graph():
    graph = _gb()
    for name in ("dx_a", "dx_b", "dx_c"):
        _dx(graph, name)
    assert "successfully" in _define_rule(graph, "rule_ab", "dx_a", "dx_b")
    assert "successfully" in _define_rule(graph, "rule_bc", "dx_b", "dx_c")
    assert "successfully" in _define_rule(graph, "rule_ca", "heart_rate > 60", "dx_a")
    before = _snap(graph.G)
    message = graph.modify_node("rule_ca", new_formula="dx_c")
    assert "Loop: dx_a -> rule_ab -> dx_b -> rule_bc -> dx_c -> rule_ca -> dx_a" in message
    assert _snap(graph.G) == before
    assert graph.G.nodes["rule_ca"]["formula"] == "heart_rate > 60"


def test_add_edge_rejects_a_direct_loop_and_leaves_the_graph():
    graph = _gb()
    _dx(graph, "stemi")
    assert "successfully" in _define_rule(graph, "broad", "heart_rate > 60", "stemi")
    before = _snap(graph.G)
    message = graph.add_or_update_edge("stemi", "broad", "triggers", ["-1"])
    assert message == "Error: Loop: stemi -> broad -> stemi"
    assert _snap(graph.G) == before
    assert not graph.G.has_edge("stemi", "broad")


def test_add_edge_rejects_a_three_step_loop_and_leaves_the_graph():
    graph = _gb()
    for name in ("dx_a", "dx_b", "dx_c"):
        _dx(graph, name)
    assert "successfully" in _define_rule(graph, "rule_ab", "dx_a", "dx_b")
    assert "successfully" in _define_rule(graph, "rule_bc", "dx_b", "dx_c")
    assert "successfully" in _define_rule(graph, "rule_ca", "dx_c", "")
    before = _snap(graph.G)
    message = graph.add_or_update_edge("rule_ca", "dx_a", "results_in", ["-1"])
    assert "Loop: dx_a -> rule_ab -> dx_b -> rule_bc -> dx_c -> rule_ca -> dx_a" in message
    assert _snap(graph.G) == before
    assert not graph.G.has_edge("rule_ca", "dx_a")


def test_add_edge_does_not_count_subtype_of_as_a_dependency():
    graph = _gb()
    _dx(graph, "parent")
    _dx(graph, "child")
    assert "successfully" in _define_rule(graph, "broad", "parent", "child")
    message = graph.add_or_update_edge("child", "parent", "subtype_of", ["-1"])
    assert message.startswith("Edge")
    assert graph.G.edges["child", "parent"]["relationship"] == "subtype_of"


def test_merge_rejects_a_direct_loop_and_leaves_the_graph():
    graph = _gb()
    graph.G.add_node("dx_a", type="Diagnosis", description="a")
    graph.G.add_node("dx_b", type="Diagnosis", description="b")
    graph.G.add_node("rule_ab", type="Rule", formula="dx_a", description="ab")
    _edge(graph.G, "dx_a", "rule_ab", "triggers")
    _edge(graph.G, "rule_ab", "dx_b", "results_in")
    before = _snap(graph.G)
    message = graph.merge_nodes("dx_a", "dx_b", "dx_a", "merged")
    assert message == "Error: Loop: dx_a -> rule_ab -> dx_a"
    assert _snap(graph.G) == before


def test_merge_rejects_a_three_step_loop_and_leaves_the_graph():
    graph = _gb()
    for name in ("dx_a", "dx_b", "dx_c"):
        graph.G.add_node(name, type="Diagnosis", description=name)
    graph.G.add_node("rule_ab", type="Rule", formula="dx_a", description="ab")
    graph.G.add_node("rule_bc", type="Rule", formula="dx_b", description="bc")
    _edge(graph.G, "dx_a", "rule_ab", "triggers")
    _edge(graph.G, "rule_ab", "dx_b", "results_in")
    _edge(graph.G, "dx_b", "rule_bc", "triggers")
    _edge(graph.G, "rule_bc", "dx_c", "results_in")
    before = _snap(graph.G)
    message = graph.merge_nodes("dx_a", "dx_c", "dx_merged", "merged ends")
    assert message == "Error: Loop: dx_b -> rule_bc -> dx_merged -> rule_ab -> dx_b"
    assert _snap(graph.G) == before
    assert graph.G.has_node("dx_a")
    assert graph.G.has_node("dx_c")


def test_merge_does_not_count_subtype_of_as_a_dependency():
    graph = _gb()
    graph.G.add_node("child", type="Diagnosis", description="child")
    graph.G.add_node("parent", type="Diagnosis", description="parent")
    graph.G.add_node("other", type="Diagnosis", description="other")
    graph.G.add_node("broad", type="Rule", formula="parent", description="broad")
    _edge(graph.G, "child", "parent", "subtype_of")
    _edge(graph.G, "parent", "broad", "triggers")
    _edge(graph.G, "broad", "other", "results_in")
    message = graph.merge_nodes("child", "parent", "parent", "merged parent")
    assert "merged" in message
    assert not graph.G.has_node("child")
    assert graph.G.edges["parent", "broad"]["relationship"] == "triggers"
    assert graph.G.edges["broad", "other"]["relationship"] == "results_in"


def test_trigger_qualifier_rejects_a_diagnosis_loop_and_leaves_the_graph():
    graph = _gb()
    _dx(graph, "dx")
    assert "successfully" in _define_rule(graph, "rule", "heart_rate > 60", "dx")
    created_q1 = graph.define_qualifier_node("q1", "note", ["-1"], "always", Name="Q1")
    assert "successfully" in created_q1, created_q1
    created_q2 = graph.define_qualifier_node("q2", "note", ["-1"], "triggered", Name="Q2")
    assert "successfully" in created_q2, created_q2
    assert graph.add_or_update_edge("dx", "q1", "triggers", ["-1"]).startswith("Edge")
    assert graph.add_or_update_edge("q2", "rule", "triggers", ["-1"]).startswith("Edge")
    before = _snap(graph.G)
    message = graph.trigger_qualifier("q1", "q2", ["-1"])
    assert message == "Error: Loop: dx -> q1 -> q2 -> rule -> dx"
    assert _snap(graph.G) == before
    assert not graph.G.has_edge("q1", "q2")


def test_trigger_qualifier_allows_a_qualifier_only_cycle():
    graph = _gb()
    created_q1 = graph.define_qualifier_node("q1", "note", ["-1"], "always", Name="Q1")
    assert "successfully" in created_q1, created_q1
    created_q2 = graph.define_qualifier_node("q2", "note", ["-1"], "triggered", Name="Q2")
    assert "successfully" in created_q2, created_q2
    assert "triggers" in graph.trigger_qualifier("q1", "q2", ["-1"])
    message = graph.trigger_qualifier("q2", "q1", ["-1"])
    assert message.startswith("Error:")
    assert "Loop:" not in message
    assert not graph.G.has_edge("q2", "q1")


def test_propose_tree_rejects_a_direct_loop_and_writes_nothing(tmp_path: Path):
    graph = _builder()
    propose, _repair, _history = _bound(graph, tmp_path)
    before = _snap(graph.G)
    message = propose.invoke(_tree(
        _diagnosis("stemi"),
        _rule(
            "stemi_rule",
            "stemi",
            outgoing=[{"to": "stemi", "relationship": "results_in"}],
        ),
    ))
    assert "Nothing written" in message
    assert "Loop: stemi -> stemi_rule -> stemi" in message
    assert _snap(graph.G) == before
    assert not graph.G.has_node("stemi_rule")


def test_propose_tree_rejects_a_three_step_loop_and_writes_nothing(tmp_path: Path):
    graph = _builder()
    propose, _repair, _history = _bound(graph, tmp_path)
    before = _snap(graph.G)
    message = propose.invoke(_tree(
        _diagnosis("dx_a"),
        _diagnosis("dx_b"),
        _diagnosis("dx_c"),
        _rule("rule_ab", "dx_a", outgoing=[{"to": "dx_b", "relationship": "results_in"}]),
        _rule("rule_bc", "dx_b", outgoing=[{"to": "dx_c", "relationship": "results_in"}]),
        _rule("rule_ca", "dx_c", outgoing=[{"to": "dx_a", "relationship": "results_in"}]),
    ))
    assert "Nothing written" in message
    assert "Loop: dx_a -> rule_ab -> dx_b -> rule_bc -> dx_c -> rule_ca -> dx_a" in message
    assert _snap(graph.G) == before


def test_propose_tree_writes_a_diagnosis_input_and_ignores_subtype_of(tmp_path: Path):
    graph = _builder()
    propose, _repair, _history = _bound(graph, tmp_path)
    message = propose.invoke(_tree(
        _diagnosis("stemi"),
        _diagnosis("anterior"),
        _rule(
            "specific",
            "stemi and heart_rate > 100",
            outgoing=[{"to": "anterior", "relationship": "results_in"}],
        ),
        _diagnosis(
            "child",
            outgoing=[{"to": "stemi", "relationship": "subtype_of"}],
        ),
    ))
    assert message.startswith("Wrote"), message
    assert graph.G.edges["stemi", "specific"]["relationship"] == "triggers"
    assert graph.G.edges["specific", "anterior"]["relationship"] == "results_in"
    assert graph.G.edges["child", "stemi"]["relationship"] == "subtype_of"
    assert graph.G.has_node("stemi")


def test_history_wrapper_passes_the_loop_path_and_does_not_log(tmp_path: Path):
    graph = _gb()
    _remember(graph)
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    tools = get_history_graph_tools(graph, history)
    define_dx = next(item for item in tools if item.name == "define_diagnosis_node")
    define_rule = next(item for item in tools if item.name == "define_rule_node")
    defined = define_dx.invoke({"nodes": {
        "node_name": "stemi",
        "Name": "STEMI",
        "description": "stemi",
        "sources": [S1],
        "thoughts": "Section names STEMI as the working diagnosis.",
        "quote": _span(),
    }})
    assert "OK stemi" in defined
    message = define_rule.invoke({"nodes": {
        "node_name": "stemi_rule",
        "Name": "Rule STEMI",
        "formula": "stemi",
        "description": "loop",
        "diagnosis": "stemi",
        "sources": [S1],
        "thoughts": "The section states this criterion.",
        "quote": _span(),
    }})
    assert "Loop: stemi -> stemi_rule -> stemi" in message
    assert history.events_for_node("stemi_rule") == []
    assert not graph.G.has_node("stemi_rule")


def _install_ecg(detector: AnomalyDetector, **arrays: list[bool]) -> None:
    def fake(name, *_args, **_kwargs):
        if name not in arrays:
            raise AssertionError(name)
        value = np.array(arrays[name], dtype=bool)
        beats = np.arange(len(arrays[name]))
        return SymptomEvaluation(
            node_name=name,
            value=value,
            indexes=np.array([], dtype=int),
            trace={
                "node_name": name,
                "source": "formula",
                "value": list(arrays[name]),
                "beat_ids": beats.tolist(),
            },
            beat_ids=beats,
        )

    detector._evaluate_symptom = fake  # type: ignore[method-assign]


def _rules_by_name(result: dict) -> dict:
    return {item["rule_name"]: item for item in result["trace"]["rules"]}


def _symptom(rule: dict, name: str) -> dict:
    return next(item for item in rule["triggered_symptoms"] if item["node_name"] == name)


def test_diagnosis_input_follows_dependency_order_per_heartbeat():
    graph = nx.DiGraph()
    graph.add_node("pattern", type="ECG", formula="1 > 0")
    graph.add_node("extra", type="ECG", formula="1 > 0")
    graph.add_node("stem_rule", type="Rule", formula="pattern")
    graph.add_node("stemi", type="Diagnosis")
    graph.add_node("specific", type="Rule", formula="stemi and extra")
    graph.add_node("anterior", type="Diagnosis")
    _edge(graph, "pattern", "stem_rule", "triggers")
    _edge(graph, "stem_rule", "stemi", "results_in")
    _edge(graph, "stemi", "specific", "triggers")
    _edge(graph, "extra", "specific", "triggers")
    _edge(graph, "specific", "anterior", "results_in")
    detector = AnomalyDetector(graph)
    _install_ecg(detector, pattern=[True, False, True], extra=[True, True, False])
    result = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=_ir(),
        include_trace=True,
    )
    assert "specific" in result["satisfied_rules"]
    assert "anterior" in result["resulting_diagnoses"]
    specific = _rules_by_name(result)["specific"]
    assert specific["value"] == [True, False, False]
    assert specific["unavailable"] is False
    stemi = _symptom(specific, "stemi")
    assert stemi["source"] == "diagnosis"
    assert stemi["value"] == [True, False, True]


def test_false_diagnosis_input_is_false_and_not_missing():
    graph = nx.DiGraph()
    graph.add_node("pattern", type="ECG", formula="1 > 0")
    graph.add_node("extra", type="ECG", formula="1 > 0")
    graph.add_node("stem_rule", type="Rule", formula="pattern")
    graph.add_node("stemi", type="Diagnosis")
    graph.add_node("specific", type="Rule", formula="stemi and extra")
    graph.add_node("anterior", type="Diagnosis")
    _edge(graph, "pattern", "stem_rule", "triggers")
    _edge(graph, "stem_rule", "stemi", "results_in")
    _edge(graph, "stemi", "specific", "triggers")
    _edge(graph, "extra", "specific", "triggers")
    _edge(graph, "specific", "anterior", "results_in")
    detector = AnomalyDetector(graph)
    _install_ecg(detector, pattern=[False, False], extra=[True, True])
    result = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=_ir(),
        include_trace=True,
    )
    specific = _rules_by_name(result)["specific"]
    assert specific["value"] == [False, False]
    assert specific["unavailable"] is False
    assert "specific" not in result["satisfied_rules"]


def test_undecided_diagnosis_input_is_missing_not_false():
    graph = nx.DiGraph()
    graph.add_node(
        "age",
        type="Patient",
        datatype="number",
        subject_key="age",
        Name="Age",
        description="Age in years",
    )
    graph.add_node("stem_rule", type="Rule", formula="age > 65")
    graph.add_node("stemi", type="Diagnosis", Name="STEMI", description="ST elevation")
    graph.add_node("specific", type="Rule", formula="stemi")
    graph.add_node("anterior", type="Diagnosis")
    _edge(graph, "age", "stem_rule", "triggers")
    _edge(graph, "stem_rule", "stemi", "results_in")
    _edge(graph, "stemi", "specific", "triggers")
    _edge(graph, "specific", "anterior", "results_in")
    detector = AnomalyDetector(graph)
    result = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=_ir(),
        include_trace=True,
        subject={},
    )
    specific = _rules_by_name(result)["specific"]
    assert specific["unavailable"] is False
    assert specific["satisfied"] is False
    assert specific["value"] is None
    assert "specific" not in result["satisfied_rules"]
    assert "stemi" not in result["resulting_diagnoses"]
    assert specific["missing_inputs"] == ["stemi"]
    stemi = _symptom(specific, "stemi")
    assert stemi["source"] == "diagnosis"
    assert stemi["missing_patient"] is True
    assert stemi["available"] is False
    assert stemi["value"] is None


def test_partially_undecided_diagnosis_keeps_nulls_and_is_listed():
    graph = nx.DiGraph()
    graph.add_node("pattern", type="ECG", formula="1 > 0")
    graph.add_node("extra", type="ECG", formula="1 > 0")
    graph.add_node(
        "age",
        type="Patient",
        datatype="number",
        subject_key="age",
        Name="Age",
        description="Age in years",
    )
    graph.add_node("stem_rule", type="Rule", formula="pattern")
    graph.add_node("age_rule", type="Rule", formula="age > 65")
    graph.add_node("stemi", type="Diagnosis", Name="STEMI", description="ST elevation")
    graph.add_node("specific", type="Rule", formula="stemi and extra")
    graph.add_node("anterior", type="Diagnosis")
    _edge(graph, "pattern", "stem_rule", "triggers")
    _edge(graph, "stem_rule", "stemi", "results_in")
    _edge(graph, "age", "age_rule", "triggers")
    _edge(graph, "age_rule", "stemi", "results_in")
    _edge(graph, "stemi", "specific", "triggers")
    _edge(graph, "extra", "specific", "triggers")
    _edge(graph, "specific", "anterior", "results_in")
    detector = AnomalyDetector(graph)
    _install_ecg(detector, pattern=[True, False, False], extra=[True, True, True])
    result = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=_ir(),
        include_trace=True,
        subject={},
    )
    specific = _rules_by_name(result)["specific"]
    assert specific["unavailable"] is False
    assert specific["value"] == [True, None, None]
    assert "specific" in result["satisfied_rules"]
    assert _symptom(specific, "stemi")["value"] == [True, None, None]
