"""Wiki page index for search and pending-state UI (STA-180 / W5)."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import networkx as nx

from reasoning.case_reads import document_names, patient_field_ids
from reasoning.report_render import MODEL_SECTIONS, REPORT_LAYOUT
from reasoning.shared_fixtures import load_shared_fixture
from graph_building.sources import coerce_sources
from reasoning.wiki_pages import PAGE_TYPE_ALIASES, _node_title

_CASE_STAGE_BY_TYPE: dict[str, str] = {
    "patient": "mapping",
    "document": "mapping",
    "signal": "delineation",
    "diagnosis": "math",
    "rule": "math",
    "feature": "math",
    "patient_context": "context",
    "signal_context": "context",
}

_GRAPH_TYPE_TO_WIKI: dict[str, str] = load_shared_fixture("graph_type_to_wiki.json")


def build_wiki_index(
    graph: nx.DiGraph,
    *,
    case: Mapping[str, Any] | None = None,
    stages: Mapping[str, Mapping[str, Any]] | None = None,
    patient_values: Mapping[str, Any] | None = None,
    signal_id: str = "",
    context_tabs: Iterable[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return sorted wiki index rows for ``GET /api/wiki/index``."""
    rows: dict[tuple[str, str], dict[str, Any]] = {}

    def add(page_type: str, page_id: str, title: str, aliases: Iterable[str] | None = None) -> None:
        kind = str(page_type or "").strip()
        node_id = str(page_id or "").strip()
        if not kind or not node_id:
            return
        key = (kind, node_id)
        label = str(title or node_id).strip() or node_id
        alias_rows = [str(item).strip() for item in (aliases or []) if str(item or "").strip()]
        alias_rows.extend(_type_aliases(kind))
        deduped_aliases: list[str] = []
        seen: set[str] = set()
        for item in alias_rows:
            lowered = item.casefold()
            if lowered in seen or item == label:
                continue
            seen.add(lowered)
            deduped_aliases.append(item)
        status, stage = _status_for(kind, node_id, stages)
        rows[key] = {
            "type": kind,
            "id": node_id,
            "title": label,
            "aliases": deduped_aliases,
            "status": status,
            **({"stage": stage} if stage else {}),
        }

    for name, data in graph.nodes(data=True):
        if not isinstance(data, dict):
            continue
        node_type = str(data.get("type") or "").strip()
        wiki_type = _GRAPH_TYPE_TO_WIKI.get(node_type)
        if wiki_type:
            add(wiki_type, str(name), _node_title(graph, str(name)), _node_aliases(graph, str(name)))

    for source_id in _collect_source_ids(graph):
        add("source", source_id, source_id, [source_id])

    signal_page_id = str(signal_id or "").strip() or "signal"
    add("signal", signal_page_id, "Signal", ["signal"])

    for field_id in _patient_ids(graph, case, patient_values):
        add("patient", field_id, field_id, [field_id])

    for doc_name in document_names(case if isinstance(case, Mapping) else None):
        add("document", doc_name, doc_name, [doc_name])

    for section_id, section_title in REPORT_LAYOUT:
        add("section", section_id, section_title, [section_id.replace("_", " ")])

    tabs = [dict(item) for item in (context_tabs or []) if isinstance(item, Mapping)]
    if stages is not None or tabs:
        add("patient_context", "index", "Patient context", ["patient context"])
        add("signal_context", "index", "Signal context", ["signal context"])
        for tab in tabs:
            ident = str(tab.get("id") or "").strip()
            if not ident:
                continue
            scope = str(tab.get("scope") or "patient_context").strip() or "patient_context"
            label = str(tab.get("title") or ident).strip() or ident
            add(scope, ident, label, [ident])

    return sorted(rows.values(), key=lambda row: (str(row.get("type") or ""), str(row.get("title") or "").casefold()))


def _type_aliases(page_type: str) -> list[str]:
    aliases: list[str] = []
    for alias, mapped in PAGE_TYPE_ALIASES.items():
        if mapped == page_type and alias != page_type:
            aliases.append(alias.replace("_", " "))
    return aliases


def _node_aliases(graph: nx.DiGraph, node_id: str) -> list[str]:
    data = graph.nodes[node_id] if graph.has_node(node_id) else {}
    if not isinstance(data, dict):
        return [node_id]
    found: list[str] = [node_id]
    for key in ("label", "Name", "name"):
        value = str(data.get(key) or "").strip()
        if value and value not in found:
            found.append(value)
    return found


def _collect_source_ids(graph: nx.DiGraph) -> list[str]:
    found: set[str] = set()
    for _, data in graph.nodes(data=True):
        if isinstance(data, dict):
            for source_id in coerce_sources(data.get("sources")):
                found.add(source_id)
    for _, _, data in graph.edges(data=True):
        if isinstance(data, dict):
            for source_id in coerce_sources(data.get("sources")):
                found.add(source_id)
    return sorted(found)


def _patient_ids(
    graph: nx.DiGraph,
    case: Mapping[str, Any] | None,
    patient_values: Mapping[str, Any] | None,
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def remember(name: str) -> None:
        text = str(name or "").strip()
        if text and text not in seen:
            seen.add(text)
            found.append(text)

    for name, data in graph.nodes(data=True):
        if isinstance(data, dict) and str(data.get("type") or "") == "Patient":
            remember(str(name))
    if isinstance(patient_values, Mapping):
        for name in patient_values:
            remember(str(name))
    for name in patient_field_ids(case if isinstance(case, Mapping) else None):
        remember(name)
    return found


def _status_for(
    page_type: str,
    page_id: str,
    stages: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[str, str | None]:
    if page_type == "source":
        return "ready", None
    if stages is None:
        return "ready", None
    required = _required_stage(page_type, page_id)
    if required is None:
        return "ready", None
    if _stage_ready(stages, required):
        return "ready", None
    return "pending", required


def _required_stage(page_type: str, page_id: str) -> str | None:
    if page_type == "source":
        return None
    if page_type in {"patient_context", "signal_context"} and page_id != "index":
        return None
    if page_type == "section":
        if page_id in MODEL_SECTIONS:
            return "reasoning"
        return "math"
    return _CASE_STAGE_BY_TYPE.get(page_type)


def _stage_ready(stages: Mapping[str, Mapping[str, Any]], stage: str) -> bool:
    row = stages.get(stage) if isinstance(stages, Mapping) else None
    state = str((row or {}).get("state") or "queued")
    return state in {"done", "error"}


__all__ = ["build_wiki_index"]
