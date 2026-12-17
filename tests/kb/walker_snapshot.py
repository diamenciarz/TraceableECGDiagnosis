"""Canonical qualifier-walker dump used by the STA-257 snapshot test."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graph_building.graph_saving import load_graphml
from kb.qualifier_context import (
    classify_qualifiers,
    collect_active_qualifiers,
    diagnoses_with_qualifier_nodes,
    format_qualifier_graph,
    incoming_math_tree,
    node_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMITTED_KB = REPO_ROOT / "data/graph_building/runs/run_20261028_175641/Graph.graphml"
SNAPSHOT_PATH = Path(__file__).resolve().parent / "snapshots" / "qualifier_walker.json"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def nodes_of_type(graph, type_name: str) -> list[str]:
    return sorted(
        str(node)
        for node, data in graph.nodes(data=True)
        if data.get("type") == type_name
    )


def walker_output(graph) -> dict[str, Any]:
    """Walker output over every Qualifier on ``graph``. No model calls."""
    qualifiers = nodes_of_type(graph, "Qualifier")
    diagnoses = nodes_of_type(graph, "Diagnosis")
    rules = nodes_of_type(graph, "Rule")
    ecg = nodes_of_type(graph, "ECG")
    patients = nodes_of_type(graph, "Patient")
    symptoms = nodes_of_type(graph, "Symptom")
    empty = classify_qualifiers(graph)
    seeded = classify_qualifiers(
        graph,
        present_diagnoses=diagnoses,
        fired_rules=rules,
        true_ecg=ecg,
        true_symptoms=symptoms,
        true_patients=patients,
    )
    return {
        "graph": str(COMMITTED_KB.relative_to(REPO_ROOT)),
        "qualifier_ids": qualifiers,
        "payloads": {qid: _jsonable(node_payload(graph, qid)) for qid in qualifiers},
        "classified_empty": _jsonable(empty),
        "classified_all_true": _jsonable(seeded),
        "active_empty": sorted(collect_active_qualifiers(graph)),
        "active_all_true": sorted(
            collect_active_qualifiers(
                graph,
                present_diagnoses=diagnoses,
                fired_rules=rules,
                true_ecg=ecg,
                true_symptoms=symptoms,
                true_patients=patients,
            )
        ),
        "diagnoses_with_qualifier_nodes": diagnoses_with_qualifier_nodes(graph),
        "format_all": format_qualifier_graph(graph, qualifiers, roots=diagnoses),
        "incoming_math_trees": {
            did: sorted(incoming_math_tree(graph, did)) for did in diagnoses
        },
    }


def load_committed_kb():
    return load_graphml(COMMITTED_KB)
