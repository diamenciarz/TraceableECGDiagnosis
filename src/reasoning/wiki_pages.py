"""Typed wiki pages built on demand from the KB and the frozen case store (STA-171 / W2)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import networkx as nx

from graph_building.sources import coerce_sources
from kb.patient_datatypes import ALLOWED_VALUES_ATTR, decode_allowed_values
from reasoning.case_reads import (
    case_reads,
    document_names,
    patient_field_ids,
    split_feature_id,
)
from reasoning.freeze import load_frozen
from reasoning.read_tools import (
    inspect_diagnosis,
    inspect_feature,
    inspect_rule,
    read_document,
    read_patient,
)
from reasoning.refs import parse_ref
from reasoning.report_measurements import median_of
from reasoning.report_wiki import _CODE_SECTION_IDS
from reasoning.run_state import LEDGER_STORE, ReasoningRunState

PAGE_TYPE_ALIASES = {
    "diagnosis": "diagnosis",
    "rule": "rule",
    "feature": "feature",
    "ecg": "feature",
    "ecg_feature": "feature",
    "ecg feature": "feature",
    "patient": "patient",
    "patient_value": "patient",
    "patient value": "patient",
    "document": "document",
    "patient_document": "document",
    "patient document": "document",
    "source": "source",
    "signal": "signal",
    "graph": "graph",
    "section": "section",
    "patient_context": "patient_context",
    "patient context": "patient_context",
    "signal_context": "signal_context",
    "signal context": "signal_context",
}

KB_PAGE_TYPES = frozenset({"diagnosis", "rule", "feature", "source", "graph", "section"})

_WIKI_PAGE_CACHE: dict[tuple[str, float, str, str], dict[str, Any]] = {}


class WikiPageNotFound(LookupError):
    """Unknown wiki page type or id."""

    def __init__(self, page_type: str, node_id: str) -> None:
        self.page_type = str(page_type or "").strip()
        self.node_id = str(node_id or "").strip()
        super().__init__(self.page_type, self.node_id)

    def as_detail(self) -> dict[str, str]:
        return {"type": self.page_type, "id": self.node_id}


def clear_wiki_page_cache() -> None:
    _WIKI_PAGE_CACHE.clear()


def normalize_page_type(page_type: str) -> str:
    raw = str(page_type or "").strip()
    key = raw.lower().replace("-", "_")
    mapped = PAGE_TYPE_ALIASES.get(key) or PAGE_TYPE_ALIASES.get(raw)
    if mapped:
        return mapped
    raise WikiPageNotFound(raw, "")


def build_page(
    page_type: str,
    node_id: str,
    *,
    graph: nx.DiGraph,
    case: Mapping[str, Any] | None = None,
    run_dir: str | Path | None = None,
    graph_path: str | Path | None = None,
    graph_mtime: float | None = None,
    ledger: Mapping[str, Any] | None = None,
    context_tabs: Sequence[Mapping[str, Any]] | None = None,
    context_unavailable: bool = False,
    missing_context: bool = False,
    mapping: Sequence[Mapping[str, Any]] | None = None,
    context_error: str = "",
) -> dict[str, Any]:
    """Return ``{type, id, title, blocks}`` filled from the KB and/or frozen case.

    ``run_dir`` reads the frozen case and overrides and the live ledger. ``case``
    is used when no run directory is given (tests, or a caller that already
    holds the frozen snapshot).
    """
    page_id = str(node_id or "").strip()
    try:
        kind = normalize_page_type(page_type)
    except WikiPageNotFound:
        raise WikiPageNotFound(str(page_type or "").strip(), page_id)
    if kind in {"patient_context", "signal_context"} and not page_id:
        page_id = "index"
    if kind != "graph" and kind != "signal" and kind != "section" and kind not in {"patient_context", "signal_context"} and not page_id:
        raise WikiPageNotFound(kind, page_id)
    if kind in {"graph", "signal"} and not page_id:
        page_id = kind

    from reasoning.generated_text import merge_generated_blocks

    frozen_case, frozen_ledger, frozen_overrides = _resolve_case(case, run_dir, ledger)
    if kind in {"patient_context", "signal_context"}:
        from reasoning.context_tabs import build_context_tab_page

        page = build_context_tab_page(
            page_id,
            page_type=kind,
            run_dir=run_dir if context_tabs is None else None,
            case=frozen_case or case if context_tabs is None else None,
            tabs=context_tabs,
            unavailable=context_unavailable,
            missing_context=missing_context,
            mapping=mapping,
            context_error=context_error,
        )
        return merge_generated_blocks(page, page_type=kind, page_id=page_id, run_dir=run_dir)
    if kind == "signal":
        _assert_signal_id(page_id, frozen_case)
    cache_key = _cache_key(graph_path, graph_mtime, kind, page_id)
    kb_page: dict[str, Any] | None = None
    if cache_key is not None and kind in KB_PAGE_TYPES:
        cached = _WIKI_PAGE_CACHE.get(cache_key)
        if cached is not None:
            kb_page = copy.deepcopy(cached)

    if kb_page is None:
        kb_page = _build_kb_page(
            kind,
            page_id,
            graph=graph,
            graph_path=graph_path,
            graph_mtime=graph_mtime,
            case=frozen_case,
        )
        if cache_key is not None and kind in KB_PAGE_TYPES:
            _WIKI_PAGE_CACHE[cache_key] = copy.deepcopy(kb_page)

    if frozen_case is None:
        if kind == "document":
            raise WikiPageNotFound(kind, page_id)
        return merge_generated_blocks(kb_page, page_type=kind, page_id=page_id, run_dir=run_dir)

    case_blocks = _case_blocks(
        kind,
        page_id,
        graph=graph,
        case=frozen_case,
        ledger=frozen_ledger,
        overrides=frozen_overrides,
        graph_path=graph_path,
    )
    if not case_blocks:
        merged = merge_generated_blocks(kb_page, page_type=kind, page_id=page_id, run_dir=run_dir)
        return merged
    page = copy.deepcopy(kb_page)
    if kind == "section":
        page["blocks"] = case_blocks
    else:
        page["blocks"] = list(page.get("blocks") or []) + case_blocks
    return merge_generated_blocks(page, page_type=kind, page_id=page_id, run_dir=run_dir)


def _resolve_case(
    case: Mapping[str, Any] | None,
    run_dir: str | Path | None,
    ledger: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
    if run_dir is not None:
        state = ReasoningRunState.for_run(Path(run_dir))
        payload = load_frozen(state)
        if payload.get("frozen") and isinstance(payload.get("case"), dict):
            live_ledger = state.read().payload(LEDGER_STORE)
            overrides = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {}
            return dict(payload["case"]), dict(live_ledger) if isinstance(live_ledger, dict) else {}, dict(overrides)
        return None, {}, {}
    if isinstance(case, Mapping):
        return dict(case), dict(ledger) if isinstance(ledger, Mapping) else {}, {}
    return None, {}, {}


def _cache_key(
    graph_path: str | Path | None,
    graph_mtime: float | None,
    page_type: str,
    node_id: str,
) -> tuple[str, float, str, str] | None:
    if graph_path is None or graph_mtime is None:
        return None
    try:
        mtime = float(graph_mtime)
    except (TypeError, ValueError):
        return None
    return (str(graph_path), mtime, page_type, node_id)


def _build_kb_page(
    kind: str,
    page_id: str,
    *,
    graph: nx.DiGraph,
    graph_path: str | Path | None,
    graph_mtime: float | None,
    case: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if kind == "diagnosis":
        return _diagnosis_kb_page(graph, page_id)
    if kind == "rule":
        return _rule_kb_page(graph, page_id)
    if kind == "feature":
        return _feature_kb_page(graph, page_id)
    if kind == "patient":
        return _patient_kb_page(graph, page_id, case=case)
    if kind == "document":
        return _document_kb_page(page_id, case=case)
    if kind == "source":
        return _source_kb_page(graph, page_id)
    if kind == "signal":
        return _signal_kb_page(page_id)
    if kind == "graph":
        return _graph_kb_page(graph, page_id, graph_path=graph_path, graph_mtime=graph_mtime)
    if kind == "section":
        return _section_page(page_id)
    raise WikiPageNotFound(kind, page_id)


def _diagnosis_kb_page(graph: nx.DiGraph, node_id: str) -> dict[str, Any]:
    _require_type(graph, node_id, "Diagnosis", page_type="diagnosis")
    blocks = [_facts_block(node_id, _graph_fact_items(graph, node_id))]
    blocks.extend(_relation_link_blocks(graph, node_id))
    blocks.append(_source_link_block(graph, node_id))
    return _page("diagnosis", node_id, _node_title(graph, node_id), blocks)


def _rule_kb_page(graph: nx.DiGraph, node_id: str) -> dict[str, Any]:
    _require_type(graph, node_id, "Rule", page_type="rule")
    blocks = [_facts_block(node_id, _graph_fact_items(graph, node_id))]
    blocks.extend(_relation_link_blocks(graph, node_id))
    blocks.append(_source_link_block(graph, node_id))
    return _page("rule", node_id, _node_title(graph, node_id), blocks)


def _feature_kb_page(graph: nx.DiGraph, node_id: str) -> dict[str, Any]:
    resolved = _resolve_feature_node(graph, node_id)
    if resolved is None:
        raise WikiPageNotFound("feature", node_id)
    blocks = [_facts_block(resolved, _graph_fact_items(graph, resolved))]
    stem, _lead = split_feature_id(resolved)
    related = _feature_nodes_for_stem(graph, stem)
    lead_items = [
        _link_item("feature", other, graph=graph, relation="lead", direction="related")
        for other in related
        if other != resolved
    ]
    if lead_items:
        blocks.append(_links_block(resolved, "lead", lead_items))
    blocks.extend(_relation_link_blocks(graph, resolved))
    blocks.append(_source_link_block(graph, resolved))
    return _page("feature", resolved, _node_title(graph, resolved), blocks)


def _patient_kb_page(
    graph: nx.DiGraph,
    node_id: str,
    *,
    case: Mapping[str, Any] | None,
) -> dict[str, Any]:
    in_graph = graph.has_node(node_id) and _node_type(graph, node_id) == "Patient"
    in_case = node_id in set(patient_field_ids(case) if case is not None else [])
    if not in_graph and not in_case:
        raise WikiPageNotFound("patient", node_id)
    title = _node_title(graph, node_id) if in_graph else node_id
    blocks: list[dict[str, Any]] = []
    if in_graph:
        blocks.append(_facts_block(node_id, _graph_fact_items(graph, node_id)))
        blocks.extend(_relation_link_blocks(graph, node_id))
        blocks.append(_source_link_block(graph, node_id))
    else:
        blocks.append(_facts_block(node_id, [{"key": "type", "value": "Patient"}]))
    return _page("patient", node_id, title, blocks)


def _document_kb_page(node_id: str, *, case: Mapping[str, Any] | None) -> dict[str, Any]:
    names = set(document_names(case) if case is not None else [])
    if node_id not in names:
        raise WikiPageNotFound("document", node_id)
    return _page(
        "document",
        node_id,
        node_id,
        [_facts_block(node_id, [{"key": "type", "value": "document"}, {"key": "name", "value": node_id}])],
    )


def _source_kb_page(graph: nx.DiGraph, node_id: str) -> dict[str, Any]:
    citing = _nodes_citing_source(graph, node_id)
    if not citing and node_id != "-1":
        raise WikiPageNotFound("source", node_id)
    items = [_link_item(_wiki_type_for_node(graph, name), name, graph=graph, relation="cites", direction="from") for name in citing]
    blocks = [
        _facts_block(node_id, [{"key": "type", "value": "source"}, {"key": "id", "value": node_id}]),
        _links_block(node_id, "cited_by", items),
    ]
    return _page("source", node_id, node_id, blocks)


def _assert_signal_id(page_id: str, case: Mapping[str, Any] | None) -> None:
    if page_id == "signal":
        return
    recording = case.get("recording") if isinstance(case, Mapping) else {}
    signal_id = str((recording or {}).get("signal_id") or "").strip()
    if signal_id and page_id == signal_id:
        return
    raise WikiPageNotFound("signal", page_id)


def _signal_kb_page(page_id: str) -> dict[str, Any]:
    node_id = page_id or "signal"
    blocks = [
        _facts_block(node_id, [{"key": "type", "value": "signal"}]),
        {"id": node_id, "kind": "widget", "widget": "signal"},
    ]
    return _page("signal", node_id, "Signal", blocks)


def _graph_kb_page(
    graph: nx.DiGraph,
    page_id: str,
    *,
    graph_path: str | Path | None,
    graph_mtime: float | None,
) -> dict[str, Any]:
    path_text = str(graph_path or "").strip()
    allowed = {
        "graph",
        path_text,
        Path(path_text).name if path_text else "",
        Path(path_text).as_posix() if path_text else "",
    }
    allowed = {item for item in allowed if item}
    if page_id not in allowed:
        raise WikiPageNotFound("graph", page_id)
    node_id = "graph"
    items: list[dict[str, Any]] = [{"key": "type", "value": "graph"}]
    if path_text:
        items.append({"key": "path", "value": path_text})
    if graph_mtime is not None:
        items.append({"key": "mtime", "value": float(graph_mtime)})
    types = sorted(
        {
            str(data.get("type") or "").strip()
            for _, data in graph.nodes(data=True)
            if isinstance(data, dict) and str(data.get("type") or "").strip()
        }
    )
    if types:
        items.append({"key": "node_types", "value": types})
    blocks = [
        _facts_block(node_id, items),
        {"id": node_id, "kind": "widget", "widget": "graph"},
    ]
    return _page("graph", node_id, "Graph", blocks)


def _section_page(section_id: str) -> dict[str, Any]:
    if section_id not in _CODE_SECTION_IDS and not section_id.startswith(("not_assessed_", "conclusion_")):
        raise WikiPageNotFound("section", section_id)
    title = section_id.replace("_", " ")
    if section_id == "changes_during_review":
        blocks = [{"id": section_id, "kind": "changes", "items": []}]
    else:
        blocks = [{"id": section_id, "kind": "text", "text": ""}]
    return _page("section", section_id, title, blocks)


def _case_blocks(
    kind: str,
    page_id: str,
    *,
    graph: nx.DiGraph,
    case: dict[str, Any],
    ledger: Mapping[str, Any] | None,
    overrides: Mapping[str, Any] | None = None,
    graph_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    if kind == "diagnosis":
        blocks = _diagnosis_case_blocks(page_id, case=case, ledger=ledger)
        blocks.extend(_result_correction_blocks(page_id, graph=graph, case=case, overrides=overrides))
        return _mark_from_case(blocks)
    if kind == "rule":
        blocks = _rule_case_blocks(page_id, case=case)
        entry_ids = _correction_entry_ids(page_id, graph=graph, case=case, overrides=overrides)
        for block in blocks:
            if block.get("kind") == "rule_result":
                block["correction_entry_ids"] = entry_ids
        blocks.extend(_result_correction_blocks(page_id, graph=graph, case=case, overrides=overrides))
        return _mark_from_case(blocks)
    if kind == "section":
        return _mark_from_case(_section_case_blocks(page_id, graph=graph, case=case, overrides=overrides))
    if kind == "feature":
        return _mark_from_case(_feature_case_blocks(page_id, case=case, graph=graph))
    if kind == "patient":
        return _mark_from_case(_patient_case_blocks(page_id, case=case, graph_path=graph_path))
    if kind == "document":
        return _mark_from_case(_document_case_blocks(page_id, case=case))
    if kind == "signal":
        return _mark_from_case(_signal_case_blocks(page_id, case=case))
    return []


def _mark_from_case(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for block in blocks:
        block["from_case"] = True
    return blocks


def _correction_entry_ids(
    node_id: str,
    *,
    graph: nx.DiGraph,
    case: Mapping[str, Any],
    overrides: Mapping[str, Any] | None,
) -> list[str]:
    if not isinstance(overrides, Mapping):
        return []
    from reasoning.report_wiki import correction_entry_ids_for_result
    from reasoning.run_overrides import effective_entries

    return correction_entry_ids_for_result(
        node_id,
        effective_entries(overrides.get("entries") or []),
        effects=list(overrides.get("effects") or []),
        case=case,
        graph=graph,
    )


def _result_correction_blocks(
    node_id: str,
    *,
    graph: nx.DiGraph,
    case: Mapping[str, Any],
    overrides: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if not isinstance(overrides, Mapping):
        return []
    from reasoning.report_wiki import (
        changed_result_nodes,
        entries_touching_changed_result,
        format_change_line,
    )
    from reasoning.run_overrides import effective_entries

    effects = list(overrides.get("effects") or [])
    if node_id not in changed_result_nodes(effects):
        return []
    members = entries_touching_changed_result(
        effective_entries(overrides.get("entries") or []),
        node_id,
        effects=effects,
        case=case,
        graph=graph,
    )
    if not members:
        return []
    body = "\n".join(f"- {format_change_line(item)}" for item in members)
    return [{"id": node_id, "kind": "text", "text": body}]


def _section_case_blocks(
    page_id: str,
    *,
    graph: nx.DiGraph,
    case: Mapping[str, Any],
    overrides: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if page_id != "changes_during_review":
        return []
    from reasoning.report_render import render_changes_during_review
    from reasoning.report_wiki import change_block_items

    store = overrides if isinstance(overrides, Mapping) else {}
    rendered = render_changes_during_review(store, case=case, graph=graph)
    body = str(rendered.get("body") or "").strip()
    blocks: list[dict[str, Any]] = []
    if body:
        blocks.append({"id": page_id, "kind": "text", "text": body})
    blocks.append(
        {
            "id": page_id,
            "kind": "changes",
            "items": change_block_items(store, case=case, graph=graph),
        }
    )
    return blocks


def _diagnosis_case_blocks(
    node_id: str,
    *,
    case: dict[str, Any],
    ledger: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    payload = _loads_inspect(inspect_diagnosis(case, [node_id], ledger=ledger if isinstance(ledger, dict) else None))
    if payload is None:
        return []
    rows = payload.get("diagnoses") if isinstance(payload.get("diagnoses"), list) else []
    dx = rows[0] if rows and isinstance(rows[0], dict) else None
    if not isinstance(dx, dict):
        return []
    blocks: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    for key in ("math_status", "scope", "preclose_reason"):
        if dx.get(key) not in (None, "", []):
            items.append({"key": key, "value": dx.get(key)})
    if dx.get("missing_patient"):
        items.append({"key": "missing_patient", "value": list(dx.get("missing_patient") or [])})
    if items:
        blocks.append(_facts_block(node_id, items))
    for rule in dx.get("rules") or []:
        if not isinstance(rule, dict):
            continue
        rule_id = _id_from_ref(rule.get("ref")) or str(rule.get("id") or "").strip()
        if not rule_id:
            continue
        blocks.append(_rule_result_block(rule_id, rule))
    return blocks


def _rule_case_blocks(node_id: str, *, case: dict[str, Any]) -> list[dict[str, Any]]:
    payload = _loads_inspect(inspect_rule(case, node_id))
    if payload is None:
        return []
    return [_rule_result_block(str(payload.get("id") or node_id), payload)]


def _feature_lead_median(case: Mapping[str, Any], lead: Mapping[str, Any]) -> float | None:
    row_id = str(lead.get("id") or "").strip()
    features = case_reads(case).get("features") or {}
    row = features.get(row_id) if isinstance(features, dict) else None
    if isinstance(row, dict):
        values = [
            float(item)
            for item in (row.get("values") or {}).values()
            if isinstance(item, (int, float)) and not isinstance(item, bool)
        ]
        found = median_of(values)
        if found is not None:
            return float(found)
    nested = lead.get("median")
    if isinstance(nested, (int, float)) and not isinstance(nested, bool):
        return float(nested)
    return None


def _feature_case_blocks(node_id: str, *, case: dict[str, Any], graph: nx.DiGraph) -> list[dict[str, Any]]:
    resolved = _resolve_feature_node(graph, node_id) or node_id
    payload = _loads_inspect(inspect_feature(case, resolved))
    if payload is None:
        payload = _loads_inspect(inspect_feature(case, node_id))
    if payload is None:
        return []
    blocks: list[dict[str, Any]] = []
    for lead in payload.get("leads") or []:
        if not isinstance(lead, dict):
            continue
        lead_id = str(lead.get("id") or resolved)
        value = {key: lead.get(key) for key in ("min", "max", "mean", "n", "unit", "lead") if lead.get(key) is not None}
        median = _feature_lead_median(case, lead)
        if median is not None:
            value["median"] = median
        if "n" in lead:
            value["n"] = lead.get("n")
        blocks.append(
            {
                "id": lead_id,
                "kind": "value",
                "value": value,
                "unit": lead.get("unit") or "",
            }
        )
        trend = lead.get("trend")
        if trend:
            blocks.append(
                {
                    "id": lead_id,
                    "kind": "widget",
                    "widget": "feature_trend",
                    "points": trend,
                }
            )
    return blocks


def _patient_case_blocks(
    node_id: str,
    *,
    case: dict[str, Any],
    graph_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    payload = _loads_inspect(read_patient(case, [node_id]))
    if payload is None:
        return []
    rows = payload.get("fields") if isinstance(payload.get("fields"), list) else []
    row = rows[0] if rows and isinstance(rows[0], dict) else None
    if not isinstance(row, dict):
        return []
    blocks: list[dict[str, Any]] = [
        {
            "id": node_id,
            "kind": "value",
            "value": row.get("value"),
            "present": row.get("present"),
            "ref": row.get("ref"),
        }
    ]
    assignment = _patient_assignment_row(case, node_id, graph_path=graph_path)
    links = _patient_document_links(case, assignment)
    if links:
        blocks.append(_links_block(node_id, "source", links))
    return blocks


def _patient_assignment_row(
    case: dict[str, Any],
    node_id: str,
    *,
    graph_path: str | Path | None,
) -> dict[str, Any] | None:
    embedded = case.get("patient_assignments") if isinstance(case.get("patient_assignments"), dict) else {}
    row = embedded.get(node_id) if isinstance(embedded, dict) else None
    if isinstance(row, dict) and row.get("quotes"):
        return row
    recording = case.get("recording") if isinstance(case.get("recording"), dict) else {}
    signal_id = str(recording.get("signal_id") or "").strip()
    graph_rel = str(graph_path or (case.get("graph") or {}).get("path") or "").strip()
    if not signal_id or not graph_rel:
        return None
    try:
        from app.config import settings
        from app.patient_assignment_cache import load_assignment_cache
        from app.patients import identities_for_signals

        patient_id, _name = identities_for_signals(
            settings.signal_root_resolved,
            settings.uploaded_root_resolved,
        ).get(signal_id, ("", ""))
        if not patient_id:
            return None
        cached = load_assignment_cache(graph_rel, patient_id, signal_id)
    except Exception:
        return None
    if cached is None:
        return None
    assignments = cached.get("assignments") if isinstance(cached, dict) else None
    if not isinstance(assignments, list):
        return None
    for item in assignments:
        if isinstance(item, dict) and str(item.get("node_name") or "") == node_id:
            return item
    return None


def _patient_document_links(
    case: dict[str, Any],
    assignment: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not isinstance(assignment, dict):
        return []
    quotes = assignment.get("quotes") if isinstance(assignment.get("quotes"), list) else []
    spans = assignment.get("spans") if isinstance(assignment.get("spans"), list) else []
    if not quotes or not spans:
        return []
    from app.patient_quote_spans import document_name_for_link

    documents = _case_documents(case)
    items: list[dict[str, Any]] = []
    for span in spans:
        if not isinstance(span, dict):
            continue
        doc_id = str(span.get("doc_id") or "").strip()
        start = span.get("start")
        end = span.get("end")
        if not doc_id or not isinstance(start, int) or not isinstance(end, int) or end <= start:
            continue
        doc_name = document_name_for_link(documents, doc_id)
        item = _link_item(
            "document",
            doc_name,
            label=doc_name,
            relation="source",
            direction="to",
        )
        item["highlights"] = [{"start": start, "end": end}]
        items.append(item)
    return items


def _case_documents(case: dict[str, Any]) -> list[dict[str, Any]]:
    reads = case_reads(case).get("documents")
    if not isinstance(reads, dict):
        return []
    docs: list[dict[str, Any]] = []
    for item in reads.values():
        if isinstance(item, dict):
            docs.append(
                {
                    "name": item.get("name"),
                    "link": item.get("link"),
                    "text": item.get("text"),
                }
            )
    return docs


def _document_case_blocks(node_id: str, *, case: dict[str, Any]) -> list[dict[str, Any]]:
    payload = _loads_inspect(read_document(case, node_id))
    if payload is None:
        return []
    return [
        {
            "id": node_id,
            "kind": "document_span",
            "text": payload.get("text") or "",
            "name": payload.get("name") or node_id,
            "ref": payload.get("ref"),
            "highlights": [],
        }
    ]


def _signal_case_blocks(page_id: str, *, case: dict[str, Any]) -> list[dict[str, Any]]:
    recording = case.get("recording") if isinstance(case.get("recording"), dict) else {}
    signal_id = str(recording.get("signal_id") or "").strip()
    node_id = page_id or signal_id or "signal"
    items: list[dict[str, Any]] = []
    if signal_id:
        items.append({"key": "signal_id", "value": signal_id})
    for key in ("window_start_s", "window_end_s"):
        if recording.get(key) is not None:
            items.append({"key": key, "value": recording.get(key)})
    beat_index = case.get("beat_index") if isinstance(case.get("beat_index"), dict) else {}
    if beat_index.get("count") is not None:
        items.append({"key": "beats", "value": beat_index.get("count")})
    elif isinstance(beat_index.get("ordinals"), list):
        items.append({"key": "beats", "value": len(beat_index.get("ordinals") or [])})
    if not items:
        return []
    return [_facts_block(node_id, items)]


def _rule_result_block(rule_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    block: dict[str, Any] = {
        "id": rule_id,
        "kind": "rule_result",
        "status": payload.get("status"),
        "scope": payload.get("scope"),
        "output_runs": payload.get("output_runs"),
        "ref": payload.get("ref"),
    }
    if payload.get("formula") is not None:
        block["formula"] = payload.get("formula")
    if payload.get("beat_inputs"):
        block["beat_inputs"] = payload.get("beat_inputs")
    if payload.get("patient_inputs"):
        block["patient_inputs"] = payload.get("patient_inputs")
    if "output" in payload:
        block["output"] = payload.get("output")
    if "satisfied" in payload:
        block["satisfied"] = payload.get("satisfied")
    return block


def _require_type(graph: nx.DiGraph, node_id: str, expected: str, *, page_type: str) -> None:
    if not graph.has_node(node_id) or _node_type(graph, node_id) != expected:
        raise WikiPageNotFound(page_type, node_id)


def _resolve_feature_node(graph: nx.DiGraph, node_id: str) -> str | None:
    if graph.has_node(node_id) and _node_type(graph, node_id) == "ECG":
        return node_id
    stem, _lead = split_feature_id(node_id)
    matches = _feature_nodes_for_stem(graph, stem or node_id)
    if len(matches) == 1:
        return matches[0]
    if node_id in matches:
        return node_id
    return matches[0] if matches else None


def _feature_nodes_for_stem(graph: nx.DiGraph, stem: str) -> list[str]:
    wanted = str(stem or "").strip()
    if not wanted:
        return []
    found: list[str] = []
    for name, data in graph.nodes(data=True):
        if not isinstance(data, dict) or data.get("type") != "ECG":
            continue
        node_stem, _lead = split_feature_id(str(name))
        if str(name) == wanted or node_stem == wanted:
            found.append(str(name))
    found.sort()
    return found


def _graph_fact_items(graph: nx.DiGraph, node_id: str) -> list[dict[str, Any]]:
    data = dict(graph.nodes[node_id]) if graph.has_node(node_id) else {}
    node_type = str(data.get("type") or "").strip()
    items: list[dict[str, Any]] = []
    if node_type:
        items.append({"key": "type", "value": node_type})
    skip = {"quote", "sources", "name", "label", "Name", "id", "type"}
    preferred = ("description", "formula", "unit", "datatype", "allowed_values", "feature_script", "feature_scope", "text")
    for key in preferred:
        if key in skip:
            continue
        value = data.get(key)
        if key == ALLOWED_VALUES_ATTR:
            try:
                decoded = decode_allowed_values(value)
            except ValueError:
                decoded = None
            if decoded:
                value = decoded
        if value in (None, "", [], {}):
            continue
        items.append({"key": key, "value": _jsonish(value)})
        skip.add(key)
    for key, value in sorted(data.items(), key=lambda item: str(item[0])):
        if key in skip or value in (None, "", [], {}):
            continue
        if isinstance(value, (dict, list)) and key.lower() in {"quote", "quotes", "effect", "condition", "targets"}:
            items.append({"key": str(key), "value": _jsonish(value)})
            continue
        if isinstance(value, (str, int, float, bool)):
            items.append({"key": str(key), "value": value})
    return items


def _relation_link_blocks(graph: nx.DiGraph, node_id: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for source, target, data in graph.edges(data=True):
        relation = _edge_relation(data)
        if not relation:
            continue
        if source == node_id:
            grouped.setdefault((relation, "out"), []).append(
                _link_item(_wiki_type_for_node(graph, str(target)), str(target), graph=graph, relation=relation, direction="out")
            )
        if target == node_id:
            grouped.setdefault((relation, "in"), []).append(
                _link_item(_wiki_type_for_node(graph, str(source)), str(source), graph=graph, relation=relation, direction="in")
            )
    blocks: list[dict[str, Any]] = []
    for (relation, direction), items in grouped.items():
        if relation == "subtype_of":
            mapped_direction = "parent" if direction == "out" else "child"
            for item in items:
                item["direction"] = mapped_direction
            existing = next((block for block in blocks if block.get("relation") == "subtype_of"), None)
            if existing is not None:
                existing["items"] = list(existing.get("items") or []) + items
                continue
            blocks.append(_links_block(node_id, "subtype_of", items))
            continue
        blocks.append(_links_block(node_id, relation, items))
    return blocks


def _source_link_block(graph: nx.DiGraph, node_id: str) -> dict[str, Any]:
    sources = _node_sources(graph, node_id)
    items = [_link_item("source", source_id, label=source_id, relation="source") for source_id in sources]
    return _links_block(node_id, "source", items)


def _nodes_citing_source(graph: nx.DiGraph, source_id: str) -> list[str]:
    wanted = str(source_id or "").strip()
    found: list[str] = []
    seen: set[str] = set()
    for name, data in graph.nodes(data=True):
        if wanted in coerce_sources(data.get("sources") if isinstance(data, dict) else None):
            key = str(name)
            if key not in seen:
                seen.add(key)
                found.append(key)
    for source, target, data in graph.edges(data=True):
        if wanted in coerce_sources(data.get("sources") if isinstance(data, dict) else None):
            for name in (str(source), str(target)):
                if name not in seen:
                    seen.add(name)
                    found.append(name)
    found.sort()
    return found


def _node_sources(graph: nx.DiGraph, node_id: str) -> list[str]:
    data = graph.nodes[node_id] if graph.has_node(node_id) else {}
    return coerce_sources(data.get("sources") if isinstance(data, dict) else None)


def _edge_relation(data: Mapping[str, Any] | None) -> str:
    if not isinstance(data, Mapping):
        return ""
    payload: Mapping[str, Any] = data
    if 0 in payload and isinstance(payload.get(0), Mapping):
        payload = payload[0]  # type: ignore[index]
    return str(payload.get("relationship") or payload.get("relation") or "").strip().lower()


def _node_type(graph: nx.DiGraph, node_id: str) -> str:
    data = graph.nodes[node_id] if graph.has_node(node_id) else {}
    if not isinstance(data, dict):
        return ""
    return str(data.get("type") or "").strip()


def _node_title(graph: nx.DiGraph, node_id: str) -> str:
    data = graph.nodes[node_id] if graph.has_node(node_id) else {}
    if isinstance(data, dict):
        for key in ("Name", "name", "label"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return str(node_id)


def _wiki_type_for_node(graph: nx.DiGraph, node_id: str) -> str:
    mapping = {
        "Diagnosis": "diagnosis",
        "Rule": "rule",
        "ECG": "feature",
        "Patient": "patient",
        "Qualifier": "qualifier",
    }
    return mapping.get(_node_type(graph, node_id), "node")


def _link_item(
    page_type: str,
    node_id: str,
    *,
    graph: nx.DiGraph | None = None,
    label: str | None = None,
    relation: str = "",
    direction: str = "",
) -> dict[str, Any]:
    title = label
    if title is None and graph is not None:
        title = _node_title(graph, node_id)
    item: dict[str, Any] = {"type": page_type, "id": node_id, "label": title or node_id}
    if relation:
        item["relation"] = relation
    if direction:
        item["direction"] = direction
    return item


def _facts_block(node_id: str, items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = [dict(item) for item in items if item.get("key")]
    return {"id": node_id, "kind": "facts", "items": rows}


def _links_block(node_id: str, relation: str, items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = [dict(item) for item in items if item.get("id")]
    return {"id": node_id, "kind": "links", "relation": relation, "items": rows}


def _page(page_type: str, node_id: str, title: str, blocks: Iterable[dict[str, Any]]) -> dict[str, Any]:
    cleaned = [block for block in blocks if isinstance(block, dict)]
    cleaned = [block for block in cleaned if block.get("kind") != "links" or block.get("items")]
    cleaned = [block for block in cleaned if block.get("kind") != "facts" or block.get("items")]
    return {"type": page_type, "id": node_id, "title": title, "blocks": cleaned}


def _loads_inspect(text: str) -> dict[str, Any] | None:
    raw = str(text or "")
    if raw.startswith("Error:"):
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _id_from_ref(ref: Any) -> str:
    parsed = parse_ref(str(ref or "").strip())
    if parsed is not None:
        return parsed.id
    return ""


def _jsonish(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_jsonish(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonish(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonish(item) for key, item in value.items()}
    return str(value)


__all__ = [
    "WikiPageNotFound",
    "build_page",
    "clear_wiki_page_cache",
    "normalize_page_type",
]
