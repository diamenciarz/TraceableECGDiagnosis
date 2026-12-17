import networkx as nx

from kb.qualifier_context import diagnoses_with_qualifier_nodes


def test_qualifier_graph_does_not_treat_every_node_as_true_symptom():
    graph = nx.DiGraph()
    graph.add_node("STEMI", type="Diagnosis")
    graph.add_node("always_q", type="Qualifier", activation="always", text="caveat")
    graph.add_node("unrelated_q", type="Qualifier", activation="always", text="noise")
    graph.add_node("noise_ecg", type="ECG")
    graph.add_edge("always_q", "STEMI", relationship="qualifies")
    graph.add_edge("unrelated_q", "noise_ecg", relationship="qualifies")
    assert diagnoses_with_qualifier_nodes(graph) == ["STEMI"]


def test_reasoning_includes_unfired_diagnoses_that_have_qualifiers():
    graph = nx.DiGraph()
    graph.add_node("STEMI", type="Diagnosis")
    graph.add_node("MINOCA", type="Diagnosis")
    graph.add_node("plain", type="Diagnosis")
    graph.add_node("stemi_q", type="Qualifier", activation="always", text="stemi caveat")
    graph.add_node("minoca_q", type="Qualifier", activation="always", text="consider MINOCA")
    graph.add_node("noise_ecg", type="ECG")
    graph.add_node("unrelated_q", type="Qualifier", activation="always", text="noise")
    graph.add_edge("stemi_q", "STEMI", relationship="qualifies")
    graph.add_edge("minoca_q", "MINOCA", relationship="qualifies")
    graph.add_edge("unrelated_q", "noise_ecg", relationship="qualifies")

    assert set(diagnoses_with_qualifier_nodes(graph)) == {"STEMI", "MINOCA"}


def test_qualifier_on_unfired_rule_still_marks_the_diagnosis():
    graph = nx.DiGraph()
    graph.add_node("RCA_occlusion", type="Diagnosis")
    graph.add_node("RCA_rule", type="Rule")
    graph.add_node("STE_III", type="ECG")
    graph.add_node("anatomy", type="Qualifier", activation="always", text="RCA supplies AV node")
    graph.add_edge("STE_III", "RCA_rule", relationship="triggers")
    graph.add_edge("RCA_rule", "RCA_occlusion", relationship="results_in")
    graph.add_edge("anatomy", "RCA_rule", relationship="qualifies")

    assert diagnoses_with_qualifier_nodes(graph) == ["RCA_occlusion"]
