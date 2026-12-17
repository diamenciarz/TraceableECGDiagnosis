"""Detect when a Qualifier restates an existing Rule formula (formula-first hints)."""

from __future__ import annotations

import re
from typing import Any

import networkx as nx

from graph_building.GraphBuilder import formula_variable_names
from graph_building.formula_cutoffs import expression_cutoffs
from kb.qualifier_context import incoming_math_tree
from kb.qualifier_fields import coerce_id_list

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


def formula_overlap(graph: nx.DiGraph, qualifier_item: dict[str, Any]) -> list[dict[str, Any]]:
    """Return overlap rows between a Qualifier draft and rules on linked diagnoses."""
    raw = qualifier_item.get("raw") if isinstance(qualifier_item.get("raw"), dict) else qualifier_item
    if str(raw.get("type") or "").strip() != "Qualifier":
        return []
    text = str(raw.get("text") or "")
    incoming = list(qualifier_item.get("incoming") or raw.get("incoming") or [])
    outgoing = list(qualifier_item.get("outgoing") or raw.get("outgoing") or [])
    mentioned = _mentioned_node_ids(graph, text, incoming, outgoing, raw)
    numbers = _numbers_in_text(text)
    rows: list[dict[str, Any]] = []
    seen_rules: set[str] = set()
    for diagnosis_id in _diagnosis_ids_for_qualifier(graph, incoming, outgoing, raw):
        for node_id in incoming_math_tree(graph, diagnosis_id):
            if graph.nodes.get(node_id, {}).get("type") != "Rule":
                continue
            if node_id in seen_rules:
                continue
            formula = str(graph.nodes[node_id].get("formula") or "")
            if not formula:
                continue
            try:
                variables = set(formula_variable_names(formula))
            except ValueError:
                continue
            shared_inputs = sorted(mentioned & variables)
            cutoff_values = {value for _feature, _op, value in expression_cutoffs(formula)}
            shared_numbers = sorted(num for num in numbers if num in cutoff_values)
            if not shared_inputs and not shared_numbers:
                continue
            seen_rules.add(node_id)
            rows.append(
                {
                    "rule": node_id,
                    "shared_inputs": shared_inputs,
                    "shared_numbers": shared_numbers,
                }
            )
    rows.sort(key=lambda row: str(row.get("rule") or ""))
    return rows


def format_formula_first_hint(
    qualifier_id: str,
    row: dict[str, Any],
) -> str:
    parts: list[str] = []
    parts.extend(str(name) for name in row.get("shared_inputs") or [])
    for value in row.get("shared_numbers") or []:
        parts.append(_fmt_num(float(value)))
    used = " and ".join(parts) if parts else "the same inputs"
    rule = str(row.get("rule") or "")
    return (
        f"Hint: Rule {rule} already uses {used}. "
        f"If {qualifier_id} restates it, call add_citation on {rule} with these findings "
        f"and drop the Qualifier."
    )


def _fmt_num(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return str(value)


def _numbers_in_text(text: str) -> set[float]:
    found: set[float] = set()
    for match in _NUMBER_RE.finditer(str(text or "")):
        found.add(float(match.group(0)))
    return found


def _mentioned_node_ids(
    graph: nx.DiGraph,
    text: str,
    incoming: list[Any],
    outgoing: list[Any],
    raw: dict[str, Any] | None = None,
) -> set[str]:
    mentioned: set[str] = set()
    for target in coerce_id_list((raw or {}).get("targets")) or []:
        mentioned.add(target)
    for edge in incoming + outgoing:
        if not isinstance(edge, dict):
            continue
        for key in ("from", "to"):
            node_id = str(edge.get(key) or "").strip()
            if node_id:
                mentioned.add(node_id)
    body = str(text or "")
    if not body:
        return mentioned
    candidates = [
        str(node_id)
        for node_id, data in graph.nodes(data=True)
        if data.get("type") in {"ECG", "Patient", "Rule"}
    ]
    candidates.sort(key=len, reverse=True)
    for node_id in candidates:
        if node_id in body:
            mentioned.add(node_id)
    return mentioned


def _diagnosis_ids_for_qualifier(
    graph: nx.DiGraph,
    incoming: list[Any],
    outgoing: list[Any],
    raw: dict[str, Any] | None = None,
) -> set[str]:
    raw = raw if isinstance(raw, dict) else {}
    hosts: set[str] = set()
    for target in coerce_id_list(raw.get("targets")) or []:
        hosts.add(target)
    for edge in outgoing:
        if isinstance(edge, dict) and str(edge.get("relationship") or "") == "qualifies":
            target = str(edge.get("to") or "").strip()
            if target:
                hosts.add(target)
    for edge in incoming:
        if isinstance(edge, dict) and str(edge.get("relationship") or "") == "triggers":
            source = str(edge.get("from") or "").strip()
            if source:
                hosts.add(source)
    condition = raw.get("condition") if isinstance(raw.get("condition"), dict) else {}
    for source in coerce_id_list(condition.get("trigger")) or []:
        hosts.add(source)
    diagnosis_ids: set[str] = set()
    for host in hosts:
        diagnosis_ids.update(_diagnosis_ids_for_host(graph, host))
    return diagnosis_ids


def _diagnosis_ids_for_host(graph: nx.DiGraph, node_id: str) -> set[str]:
    if not graph.has_node(node_id):
        return set()
    kind = str(graph.nodes[node_id].get("type") or "")
    if kind == "Diagnosis":
        return {node_id}
    if kind != "Rule":
        return set()
    found: set[str] = set()
    for _source, target, data in graph.out_edges(node_id, data=True):
        rel = str((data or {}).get("relationship") or "")
        if rel == "results_in" and graph.nodes.get(target, {}).get("type") == "Diagnosis":
            found.add(str(target))
    return found
