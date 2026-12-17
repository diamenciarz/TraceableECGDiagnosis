"""Structural metrics for a single knowledge graph.

Pairwise run comparison lives in ``graph_building.repeatability``.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from kb.qualifier_fields import qualifier_needs_trigger
from graph_building.sources import coerce_sources, is_builtin_source, parse_source_id


def compute_graph_metrics(G: nx.DiGraph) -> dict[str, Any]:
    """Compute structural metrics for a knowledge graph."""
    node_types: dict[str, int] = {}
    for _, data in G.nodes(data=True):
        node_type = data.get("type", "Unknown")
        node_types[node_type] = node_types.get(node_type, 0) + 1

    edge_relationships: dict[str, int] = {}
    for _, _, data in G.edges(data=True):
        rel = data.get("relationship", "unspecified")
        edge_relationships[rel] = edge_relationships.get(rel, 0) + 1

    avg_in_degree = 0.0
    avg_out_degree = 0.0
    if G.number_of_nodes() > 0:
        avg_in_degree = sum(dict(G.in_degree()).values()) / G.number_of_nodes()
        avg_out_degree = sum(dict(G.out_degree()).values()) / G.number_of_nodes()

    return {
        "node_count": G.number_of_nodes(),
        "edge_count": G.number_of_edges(),
        "node_types": node_types,
        "edge_relationships": edge_relationships,
        "avg_in_degree": round(avg_in_degree, 3),
        "avg_out_degree": round(avg_out_degree, 3),
        "density": round(nx.density(G), 6) if G.number_of_nodes() > 1 else 0.0,
    }


def detailed_graph_stats(G: nx.DiGraph) -> dict[str, Any]:
    """Viewer-facing stats for a loaded knowledge base."""
    base = compute_graph_metrics(G)
    builtin_ecg = 0
    derived_ecg = 0
    diagnoses = []
    diagnoses_with_rule = set()
    triggered_missing = 0
    disconnected_literature = 0
    documents: set[str] = set()
    for name, data in G.nodes(data=True):
        kind = str(data.get("type") or "Unknown")
        sources = coerce_sources(data.get("sources"))
        builtin = bool(sources) and all(is_builtin_source(sid) for sid in sources)
        if kind == "ECG":
            if builtin:
                builtin_ecg += 1
            else:
                derived_ecg += 1
        if kind == "Diagnosis":
            diagnoses.append(name)
        if kind == "Qualifier" and qualifier_needs_trigger(G, str(name), data):
            has_trigger = any(
                (G.edges[pred, name] or {}).get("relationship") == "triggers"
                for pred in G.predecessors(name)
            )
            if not has_trigger:
                triggered_missing += 1
        literature = [sid for sid in sources if not is_builtin_source(sid)]
        if literature and G.degree(name) == 0:
            disconnected_literature += 1
        for sid in literature:
            parsed = parse_source_id(sid)
            if parsed:
                documents.add(parsed[0])
    for src, dst, data in G.edges(data=True):
        if data.get("relationship") == "results_in" and G.nodes.get(dst, {}).get("type") == "Diagnosis":
            diagnoses_with_rule.add(dst)
    ruled = len(diagnoses_with_rule)
    return {
        **base,
        "ecg_builtin": builtin_ecg,
        "ecg_derived": derived_ecg,
        "diagnoses_with_rules": ruled,
        "diagnoses_without_rules": max(0, len(diagnoses) - ruled),
        "triggered_qualifiers_missing_trigger": triggered_missing,
        "disconnected_literature_nodes": disconnected_literature,
        "cited_documents": sorted(documents),
        "cited_document_count": len(documents),
    }
