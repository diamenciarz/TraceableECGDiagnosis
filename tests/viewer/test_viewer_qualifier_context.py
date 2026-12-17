import networkx as nx

from kb.qualifier_context import build_reasoning_context_pack, collect_active_qualifiers, node_payload
from tests.graph_building.span_factory import quotes


def _graph() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("RCA_occlusion", type="Diagnosis", description="RCA")
    graph.add_node("STE_III_gt_II", type="ECG")
    graph.add_node("RCA_rule", type="Rule")
    graph.add_node(
        "anatomy",
        type="Qualifier",
        activation="always",
        text="RCA supplies AV node; consider AV block when RCA is the candidate.",
        description="RCA supplies AV node",
        quote=quotes(graph, {"s8": "RCA supplies AV node"}),
        sources=["s8"],
    )
    graph.add_node(
        "av_risk",
        type="Qualifier",
        activation="triggered",
        text="risk of AV block after proximal RCA occlusion",
        description="AV-block risk",
        quote=quotes(graph, {"s12": "risk of AV block"}),
        sources=["s12"],
    )
    graph.add_edge("STE_III_gt_II", "RCA_rule", relationship="triggers")
    graph.add_edge("RCA_rule", "RCA_occlusion", relationship="results_in")
    graph.add_edge("anatomy", "RCA_occlusion", relationship="qualifies")
    graph.add_edge("RCA_rule", "av_risk", relationship="triggers")
    graph.add_edge("av_risk", "RCA_occlusion", relationship="qualifies")
    return graph


def test_always_and_triggered_qualifiers():
    graph = _graph()
    active = collect_active_qualifiers(
        graph,
        active_diagnoses=["RCA_occlusion"],
        fired_rules=["RCA_rule"],
        true_symptoms=["STE_III_gt_II"],
    )
    assert "anatomy" in active
    assert "av_risk" in active


def test_qualifier_payload_includes_qualified_target():
    graph = _graph()
    payload = node_payload(graph, "anatomy")
    assert payload["qualifies"] == ["RCA_occlusion"]
    pack = build_reasoning_context_pack(
        graph,
        candidate_diagnoses=["RCA_occlusion"],
        fired_rules=["RCA_rule"],
        true_symptoms=["STE_III_gt_II"],
        patient_context="age: 60",
    )
    assert pack["patient_context"] == "age: 60"
    anatomy = next(item for item in pack["qualifiers"] if item["id"] == "anatomy")
    assert "AV block" in anatomy["text"]
    assert "curly braces" in pack["citation_rule"]
