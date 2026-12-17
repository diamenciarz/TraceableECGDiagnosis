"""Unused graph nodes during builder runs: detection and wiring hints.

Literature nodes that nothing consumes yet are reported when a section
finishes and in the lead status line. Diagnosis nodes are terminal and
omitted. Builtin-only nodes are omitted.
"""

from __future__ import annotations

from typing import Any, Callable

from graph_building.GraphBuilder import CANONICAL_RELATIONSHIPS, formula_variable_names
from graph_building.section_structure import (
    SectionStructure,
    build_section_structure_index_from_documents,
    build_section_structure_index_from_ledger,
    build_section_structure_index_from_lookup,
    related_section_ids,
)
from graph_building.sources import coerce_sources, is_builtin_source, section_identity

Lookup = Callable[[str], Any]

_OUTGOING_USE = frozenset(CANONICAL_RELATIONSHIPS)
_TERMINAL_TYPES = frozenset({"Diagnosis"})


def _nx_graph(graph: Any) -> Any | None:
    if graph is None:
        return None
    g = getattr(graph, "G", graph)
    if g is None or not hasattr(g, "nodes"):
        return None
    return g


def _is_literature_node(data: dict[str, Any]) -> bool:
    sources = coerce_sources(data.get("sources"))
    return any(not is_builtin_source(source) for source in sources)


def _formula_inputs(graph: Any) -> set[str]:
    g = _nx_graph(graph)
    if g is None:
        return set()
    referenced: set[str] = set()
    for _name, data in g.nodes(data=True):
        if not isinstance(data, dict):
            continue
        formula = str(data.get("formula") or "").strip()
        if not formula:
            continue
        try:
            for var in formula_variable_names(formula):
                referenced.add(str(var))
        except ValueError:
            continue
    return referenced


def node_is_consumed(graph: Any, node_id: str, *, formula_inputs: set[str] | None = None) -> bool:
    g = _nx_graph(graph)
    if g is None or not g.has_node(node_id):
        return True
    data = g.nodes[node_id]
    if not isinstance(data, dict):
        return True
    node_type = str(data.get("type") or "")
    if node_type in _TERMINAL_TYPES:
        return True
    for succ in g.successors(node_id):
        edge = g.get_edge_data(node_id, succ) or {}
        rel = str(edge.get("relationship") or edge.get("relation") or "")
        if rel in _OUTGOING_USE:
            return True
    inputs = formula_inputs if formula_inputs is not None else _formula_inputs(graph)
    if node_id in inputs:
        return True
    return False


def unused_node_rows(graph: Any) -> list[tuple[str, str]]:
    g = _nx_graph(graph)
    if g is None:
        return []
    formula_inputs = _formula_inputs(graph)
    rows: list[tuple[str, str]] = []
    for node_id, data in g.nodes(data=True):
        if not isinstance(data, dict):
            continue
        if not _is_literature_node(data):
            continue
        if node_is_consumed(g, str(node_id), formula_inputs=formula_inputs):
            continue
        rows.append((str(node_id), str(data.get("type") or "")))
    rows.sort(key=lambda item: item[0])
    return rows


def build_section_index(lookup: Lookup | None) -> dict[str, SectionStructure]:
    return build_section_structure_index_from_lookup(lookup)


def candidate_rules_for_node(
    graph: Any,
    node_id: str,
    *,
    section_id: str,
    lookup: Lookup | None = None,
    section_index: dict[str, SectionStructure] | None = None,
) -> list[str]:
    g = _nx_graph(graph)
    if g is None or not g.has_node(node_id):
        return []
    data = g.nodes[node_id]
    node_sections: set[str] = set()
    for source in coerce_sources(data.get("sources")):
        ident = section_identity(source) or str(source).strip()
        if ident:
            node_sections.add(ident)
    finish = section_identity(section_id) or str(section_id or "").strip()
    if finish:
        node_sections.add(finish)
    index = section_index if section_index is not None else build_section_index(lookup)
    related: set[str] = set()
    for sid in node_sections:
        related.update(related_section_ids(sid, index))
    rules: list[str] = []
    for name, row in g.nodes(data=True):
        if str(row.get("type") or "") != "Rule":
            continue
        for source in coerce_sources(row.get("sources")):
            ident = section_identity(source) or str(source).strip()
            if ident in related or str(source).strip() in related:
                rules.append(str(name))
                break
    return sorted(set(rules))


def open_section_count(ledger: dict[str, Any]) -> int:
    sections = ledger.get("sections")
    if not isinstance(sections, dict):
        return 0
    count = 0
    for entry in sections.values():
        if not isinstance(entry, dict):
            continue
        status = str(entry.get("status") or "")
        if status in {"pending", "in_progress"}:
            count += 1
    return count


def all_sections_closed(ledger: dict[str, Any]) -> bool:
    return open_section_count(ledger) == 0


def _node_sources_section(node_id: str, graph: Any, finish_section: str) -> bool:
    g = _nx_graph(graph)
    if g is None or not g.has_node(node_id):
        return False
    wanted = section_identity(finish_section) or str(finish_section or "").strip()
    data = g.nodes[node_id]
    for source in coerce_sources(data.get("sources")):
        if section_identity(source) == wanted or str(source).strip() == wanted:
            return True
    return False


def unused_nodes_for_section(
    graph: Any,
    section_id: str,
    node_ids: Any,
) -> list[tuple[str, str]]:
    g = _nx_graph(graph)
    if g is None:
        return []
    unused = {node_id: node_type for node_id, node_type in unused_node_rows(graph)}
    if not unused:
        return []
    wanted: set[str] = set()
    for item in node_ids or []:
        name = str(item or "").strip()
        if name:
            wanted.add(name)
    rows: list[tuple[str, str]] = []
    for node_id, node_type in unused.items():
        if node_id in wanted or _node_sources_section(node_id, g, section_id):
            rows.append((node_id, node_type))
    return rows


def format_node_hint(
    node_id: str,
    *,
    candidate_rules: list[str],
    all_sections_done: bool,
) -> str:
    if candidate_rules:
        lead = (
            f"Rules that may need this node: {', '.join(candidate_rules)}. "
            "Wire it into one of these with propose_tree, or merge it with a duplicate using merge_nodes."
        )
        if not all_sections_done:
            lead += " A later section may still use it."
        return lead
    body = (
        "Wire it into a rule with propose_tree, or merge it with a similar node using merge_nodes."
    )
    if all_sections_done:
        return f"{body} If nothing in the graph relates to it, remove it with delete_node."
    return f"{body} A later section may still use it."


def format_finish_section_unused_block(
    graph: Any,
    section_id: str,
    node_ids: Any,
    *,
    open_sections: int,
    all_sections_done: bool,
    lookup: Lookup | None = None,
    section_index: dict[str, SectionStructure] | None = None,
) -> str:
    rows = unused_nodes_for_section(graph, section_id, node_ids)
    if not rows:
        return ""
    index = section_index if section_index is not None else build_section_index(lookup)
    if all_sections_done:
        header = "Unused nodes after all sections finished:"
    else:
        word = "section" if open_sections == 1 else "sections"
        header = f"Unused so far, {open_sections} {word} still open:"
    lines = [header]
    for node_id, node_type in rows:
        shown_type = node_type or "node"
        rules = candidate_rules_for_node(
            graph,
            node_id,
            section_id=section_id,
            lookup=lookup,
            section_index=index,
        )
        hint = format_node_hint(node_id, candidate_rules=rules, all_sections_done=all_sections_done)
        lines.append(f"{node_id} ({shown_type}): {hint}")
    return "\n".join(lines)


def format_status_unused_line(
    graph: Any,
    *,
    open_sections: int,
    all_sections_done: bool,
    lookup: Lookup | None = None,
    section_index: dict[str, SectionStructure] | None = None,
) -> str:
    rows = unused_node_rows(graph)
    if not rows:
        return ""
    ids = ", ".join(node_id for node_id, _node_type in rows)
    total = len(rows)
    index = section_index
    if index is None:
        index = build_section_index(lookup)
    if all_sections_done:
        hint_parts: list[str] = []
        for node_id, _node_type in rows:
            rules = candidate_rules_for_node(
                graph,
                node_id,
                section_id="",
                lookup=lookup,
                section_index=index,
            )
            hint = format_node_hint(node_id, candidate_rules=rules, all_sections_done=True)
            hint_parts.append(f"{node_id}: {hint}")
        return f"Unused nodes ({total}): {ids}. " + " ".join(hint_parts)
    word = "section" if open_sections == 1 else "sections"
    hint_parts = []
    for node_id, _node_type in rows:
        rules = candidate_rules_for_node(
            graph,
            node_id,
            section_id="",
            lookup=lookup,
            section_index=index,
        )
        hint = format_node_hint(node_id, candidate_rules=rules, all_sections_done=False)
        hint_parts.append(f"{node_id}: {hint}")
    return (
        f"Unused so far ({total}), {open_sections} {word} still open: {ids}. "
        + " ".join(hint_parts)
    )


# Re-export for context_editing and tests that build indexes from documents or ledger.
build_section_index_from_documents = build_section_structure_index_from_documents
build_section_index_from_ledger = build_section_structure_index_from_ledger
