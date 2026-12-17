"""Agent-built patient-context tabs: block specs in, numbers filled from records."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import replace
from typing import Any, Callable, Mapping, Sequence

import networkx as nx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool

from app.patient_assignment import _MAX_DOCUMENT_CHARS
from app.patient_context_mapping import MISSING_CONTEXT_LINE
from app.patient_records import empty_records, stored_records
from kb.qualifier_fields import trigger_sources
from graph_building.run_state import thaw
from reasoning.case_reads import candidate_ids
from reasoning.errors import tool_error
from reasoning.generated_text import GENERATED_TEXT_KIND, check_generated_text
from reasoning.lead_worker import (
    STATUS_FINISHED,
    LeadWorker,
    WorkerKind,
    WorkerOutcome,
)
from reasoning.worker_spec import (
    WorkerOutput,
    WorkerPrompt,
    WorkerSpec,
    WorkerTaskMessage,
    WorkerTools,
)
from reasoning.run_state import CASE_STORE, CONTEXT_TABS_STORE, ReasoningRunState
from reasoning.tree_overrides import tree_nodes, tree_qualifier_ids

CONTEXT_TABS_KIND_NAME = "context_tabs"
CONTEXT_TABS_SYSTEM_ID = "reasoning-context-tabs-system"
CONTEXT_TABS_OWN_ID = "reasoning-context-tabs-own"
CONTEXT_TABS_PAGE_TYPE = "patient_context"
SIGNAL_CONTEXT_PAGE_TYPE = "signal_context"
CONTEXT_TABS_INDEX_ID = "index"
PATIENT_TAB_SCOPE = "patient_context"
SIGNAL_TAB_SCOPE = "signal_context"
CONTEXT_TABS_AGENT = "V8"
UNAVAILABLE_TAB_TEXT = "Context tabs are unavailable."
NO_EXTRA_TABS_LINE = "No extra tabs were generated."
MAPPING_BLOCK_ID = "mapping"
CONTEXT_ERROR_BLOCK_ID = "context-error"
NO_EXTRA_TABS_BLOCK_ID = "no-extra-tabs"
MAPPING_TABLE_COLUMNS = ("node", "value", "quote")
BLOCK_KINDS = ("table", "trend", "med_timeline", "quotes", "text")
RECORD_KINDS = ("labs", "meds", "visits")
_SLUG = re.compile(r"[^a-z0-9]+")


def blank_context_tabs() -> dict[str, Any]:
    return {"schema_version": 1, "tabs": []}


def load_context_tabs(state: ReasoningRunState) -> dict[str, Any]:
    payload = thaw(state.read().payload(CONTEXT_TABS_STORE))
    if not isinstance(payload, dict):
        return blank_context_tabs()
    tabs = [dict(item) for item in (payload.get("tabs") or []) if isinstance(item, dict)]
    return {"schema_version": 1, "tabs": tabs}


def save_context_tabs(state: ReasoningRunState, tabs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    body = {
        "schema_version": 1,
        "tabs": [dict(item) for item in tabs if isinstance(item, Mapping)],
    }
    with state.write("context_tabs") as tx:
        tx.replace(CONTEXT_TABS_STORE, body)
    return body


def indexed_records(records: Mapping[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    stored = stored_records(records) if records is not None else empty_records()
    out = empty_records()
    for kind in RECORD_KINDS:
        prefix = "lab" if kind == "labs" else "med" if kind == "meds" else "visit"
        rows: list[dict[str, Any]] = []
        for index, row in enumerate(stored.get(kind) or []):
            item = dict(row)
            item["record_id"] = f"{prefix}:{index}"
            rows.append(item)
        out[kind] = rows
    return out


def record_ids_of(records: Mapping[str, Any] | None) -> list[str]:
    indexed = indexed_records(records)
    ids: list[str] = []
    for kind in RECORD_KINDS:
        for row in indexed.get(kind) or []:
            ident = str(row.get("record_id") or "").strip()
            if ident:
                ids.append(ident)
    return ids


def metric_names(records: Mapping[str, Any] | None) -> list[str]:
    seen: set[str] = set()
    names: list[str] = []
    for row in indexed_records(records).get("labs") or []:
        metric = str(row.get("metric") or "").strip()
        if metric and metric not in seen:
            seen.add(metric)
            names.append(metric)
    return names


def drug_names(records: Mapping[str, Any] | None) -> list[str]:
    seen: set[str] = set()
    names: list[str] = []
    for row in indexed_records(records).get("meds") or []:
        drug = str(row.get("drug") or "").strip()
        if drug and drug not in seen:
            seen.add(drug)
            names.append(drug)
    return names


def _patient_name_keys(node_id: str, data: Mapping[str, Any] | None) -> list[str]:
    payload = data if isinstance(data, Mapping) else {}
    keys = [node_id]
    for field in ("Name", "name", "subject_key", "label"):
        value = payload.get(field)
        if value is not None and str(value).strip():
            keys.append(str(value).strip())
    return keys


def patient_nodes_for_metric(graph: nx.DiGraph | None, metric: str) -> list[str]:
    needle = str(metric or "").strip().lower()
    if not needle or graph is None:
        return []
    found: list[str] = []
    for node_id, data in graph.nodes(data=True):
        payload = data if isinstance(data, dict) else {}
        if str(payload.get("type") or "") != "Patient":
            continue
        names = _patient_name_keys(str(node_id), payload)
        if any(name.lower() == needle for name in names):
            found.append(str(node_id))
    return found


def _edge_rel(graph: nx.DiGraph, source: str, target: str) -> str:
    data = graph.get_edge_data(source, target) or {}
    return str(data.get("relationship") or data.get("relation") or "").strip()


def patient_node_links_diagnosis(
    graph: nx.DiGraph | None,
    case: Mapping[str, Any] | None,
    node_id: str,
    diagnosis: str,
) -> bool:
    name = str(node_id or "").strip()
    dx_id = str(diagnosis or "").strip()
    if not name or not dx_id:
        return False
    tree = tree_nodes(graph, dx_id, case=case)
    if name in tree:
        return True
    if graph is None:
        return False
    for qid in tree_qualifier_ids(graph, dx_id, case=case):
        if name in trigger_sources(graph, qid):
            return True
        if graph.has_edge(name, qid) and _edge_rel(graph, name, qid) in {"", "triggers"}:
            return True
    return False


def in_scope_candidate_ids(case: Mapping[str, Any] | None) -> list[str]:
    return candidate_ids(dict(case) if isinstance(case, Mapping) else None)


def trees_using_metric(
    graph: nx.DiGraph | None,
    case: Mapping[str, Any] | None,
    metric: str,
) -> list[str]:
    nodes = patient_nodes_for_metric(graph, metric)
    if not nodes:
        return []
    linked: list[str] = []
    seen: set[str] = set()
    for dx_id in in_scope_candidate_ids(case):
        if any(patient_node_links_diagnosis(graph, case, node_id, dx_id) for node_id in nodes):
            if dx_id not in seen:
                seen.add(dx_id)
                linked.append(dx_id)
    return linked


def ranked_metrics(
    graph: nx.DiGraph | None,
    case: Mapping[str, Any] | None,
    records: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Metrics whose KB Patient node links to an in-scope candidate come first."""
    rows: list[dict[str, Any]] = []
    for metric in metric_names(records):
        trees = trees_using_metric(graph, case, metric)
        nodes = patient_nodes_for_metric(graph, metric)
        rows.append(
            {
                "metric": metric,
                "linked_trees": len(trees),
                "trees": trees,
                "node": nodes[0] if nodes else None,
            }
        )
    rows.sort(key=lambda item: (-int(item["linked_trees"]), str(item["metric"])))
    return rows


def _quote_chars(rows: Sequence[Mapping[str, Any]]) -> int:
    total = 0
    for row in rows:
        total += len(str(row.get("quote") or ""))
    return total


def _docs_for_kind(indexed: Mapping[str, list[dict[str, Any]]], kind: str) -> set[str]:
    docs: set[str] = set()
    for row in indexed.get(kind) or []:
        span = row.get("span") if isinstance(row.get("span"), dict) else {}
        doc_id = str(span.get("doc_id") or "").strip()
        if doc_id:
            docs.add(doc_id)
    return docs


def worker_document_groups(records: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Split workers only for disjoint document sets that are each large.

    Kinds that share a document stay in one group. A group is large when its
    quote characters reach the existing assignment document clip
    (``_MAX_DOCUMENT_CHARS``). Two or more large disjoint groups become
    separate workers; otherwise one agent builds every tab.
    """
    indexed = indexed_records(records)
    kind_docs = {kind: _docs_for_kind(indexed, kind) for kind in RECORD_KINDS}
    parent = {kind: kind for kind in RECORD_KINDS}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    kinds_with_docs = [kind for kind, docs in kind_docs.items() if docs]
    for index, left in enumerate(kinds_with_docs):
        for right in kinds_with_docs[index + 1 :]:
            if kind_docs[left] & kind_docs[right]:
                union(left, right)
    grouped: dict[str, list[str]] = {}
    for kind in RECORD_KINDS:
        if not (indexed.get(kind) or []):
            continue
        grouped.setdefault(find(kind), []).append(kind)
    groups: list[dict[str, Any]] = []
    for kinds in grouped.values():
        rows: list[dict[str, Any]] = []
        docs: set[str] = set()
        for kind in kinds:
            rows.extend(indexed.get(kind) or [])
            docs |= kind_docs[kind]
        groups.append(
            {
                "item": "+".join(kinds),
                "kinds": kinds,
                "docs": sorted(docs),
                "record_count": len(rows),
                "quote_chars": _quote_chars(rows),
            }
        )
    large = [group for group in groups if int(group["quote_chars"]) >= _MAX_DOCUMENT_CHARS]
    if len(large) > 1:
        return large
    if groups:
        return [
            {
                "item": "tabs",
                "kinds": list(RECORD_KINDS),
                "docs": sorted({doc for group in groups for doc in group["docs"]}),
                "record_count": sum(int(group["record_count"]) for group in groups),
                "quote_chars": sum(int(group["quote_chars"]) for group in groups),
            }
        ]
    return [{"item": "tabs", "kinds": list(RECORD_KINDS), "docs": [], "record_count": 0, "quote_chars": 0}]


def filter_records_for_group(
    records: Mapping[str, Any] | None,
    group: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    indexed = indexed_records(records)
    kinds = set(group.get("kinds") or RECORD_KINDS)
    docs = set(group.get("docs") or [])
    out = empty_records()
    for kind in RECORD_KINDS:
        if kind not in kinds:
            continue
        kept: list[dict[str, Any]] = []
        for row in indexed.get(kind) or []:
            span = row.get("span") if isinstance(row.get("span"), dict) else {}
            doc_id = str(span.get("doc_id") or "").strip()
            if docs and doc_id and doc_id not in docs:
                continue
            kept.append(row)
        out[kind] = kept
    return out


def records_have_rows(records: Mapping[str, Any] | None) -> bool:
    stored = stored_records(records) if records is not None else empty_records()
    return any(stored.get(kind) for kind in RECORD_KINDS)


def load_typed_records(
    state: ReasoningRunState,
    records: Mapping[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    if isinstance(records, dict) and any(key in records for key in RECORD_KINDS):
        return stored_records(records)
    case = state.read().payload(CASE_STORE)
    injected = case.get("patient_records")
    if injected is None:
        injected = case.get("records")
    if isinstance(injected, dict):
        nested = injected.get("records") if isinstance(injected.get("records"), dict) else injected
        if any(key in nested for key in RECORD_KINDS):
            return stored_records(nested)
    try:
        from app.config import settings
        from app.patient_assignment import get_patient_records
        from fastapi import HTTPException

        recording = case.get("recording") if isinstance(case.get("recording"), dict) else {}
        graph_meta = case.get("graph") if isinstance(case.get("graph"), dict) else {}
        signal_id = str(case.get("signal_id") or recording.get("signal_id") or "").strip()
        graph_path = str(case.get("graph_path") or graph_meta.get("path") or "").strip()
        patient_id = str(case.get("patient_id") or recording.get("patient_id") or "").strip()
        if not patient_id or not signal_id:
            return empty_records()
        payload = get_patient_records(
            settings.graph_root_resolved,
            settings.signal_root_resolved,
            settings.uploaded_root_resolved,
            patient_id,
            signal_id,
            graph_path or None,
        )
        body = payload.get("records") if isinstance(payload, dict) else None
        if body is None:
            return empty_records()
        return stored_records(body)
    except (HTTPException, OSError, ValueError, TypeError, KeyError):
        return empty_records()


def _parse_date_range(raw: Any) -> tuple[str | None, str | None] | str:
    if raw is None or raw == "":
        return (None, None)
    if isinstance(raw, dict):
        start = str(raw.get("start") or raw.get("from") or "").strip() or None
        end = str(raw.get("end") or raw.get("to") or "").strip() or None
        return (start, end)
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        start = str(raw[0] or "").strip() or None
        end = str(raw[1] or "").strip() or None
        return (start, end)
    text = str(raw).strip()
    if not text:
        return (None, None)
    for sep in (" to ", "/", ":", ".."):
        if sep in text:
            left, right = text.split(sep, 1)
            start = left.strip() or None
            end = right.strip() or None
            return (start, end)
    return tool_error(
        "date_range",
        "needs a start and end",
        '{"start": "2019-01-01", "end": "2020-01-01"}',
    )


def _in_range(value: str, start: str | None, end: str | None) -> bool:
    text = str(value or "").strip()
    if not text:
        return not start and not end
    if start and text < start:
        return False
    if end and text > end:
        return False
    return True


def _row_in_date_range(row: Mapping[str, Any], start: str | None, end: str | None) -> bool:
    if not start and not end:
        return True
    date = str(row.get("date") or "").strip()
    if date:
        return _in_range(date, start, end)
    begin = str(row.get("start") or "").strip()
    stop = str(row.get("stop") or "").strip()
    if not begin and not stop:
        return False
    if end and begin and begin > end:
        return False
    if start and stop and stop < start:
        return False
    return True


def _date_bounds(rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> list[str] | None:
    dates: list[str] = []
    for row in rows:
        for key in keys:
            text = str(row.get(key) or "").strip()
            if text:
                dates.append(text)
    if not dates:
        return None
    return [min(dates), max(dates)]


def list_records_payload(
    records: Mapping[str, Any] | None,
    kind: Any,
    metric: Any = None,
) -> str:
    bucket = str(kind or "").strip().lower()
    aliases = {"lab": "labs", "med": "meds", "visit": "visits", "medication": "meds"}
    bucket = aliases.get(bucket, bucket)
    if bucket not in RECORD_KINDS:
        return tool_error("kind", "unknown record kind", RECORD_KINDS)
    indexed = indexed_records(records)
    rows = list(indexed.get(bucket) or [])
    needle = str(metric or "").strip()
    if needle:
        if bucket == "labs":
            rows = [row for row in rows if str(row.get("metric") or "").strip() == needle]
        elif bucket == "meds":
            rows = [row for row in rows if str(row.get("drug") or "").strip() == needle]
        if not rows:
            allowed = metric_names(records) if bucket == "labs" else drug_names(records)
            field = "metric" if bucket == "labs" else "drug"
            return tool_error(field, f"{needle} is not in the record store", allowed or "(none)")
    if bucket == "labs":
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault(str(row.get("metric") or ""), []).append(row)
        metrics = []
        for name in sorted(groups):
            group = groups[name]
            metrics.append(
                {
                    "metric": name,
                    "count": len(group),
                    "date_range": _date_bounds(group, ("date",)),
                    "ids": [str(item.get("record_id") or "") for item in group],
                }
            )
        payload = {
            "kind": bucket,
            "count": len(rows),
            "date_range": _date_bounds(rows, ("date",)),
            "metrics": metrics,
        }
    elif bucket == "meds":
        groups = {}
        for row in rows:
            groups.setdefault(str(row.get("drug") or ""), []).append(row)
        drugs = []
        for name in sorted(groups):
            group = groups[name]
            drugs.append(
                {
                    "drug": name,
                    "count": len(group),
                    "date_range": _date_bounds(group, ("start", "stop")),
                    "ids": [str(item.get("record_id") or "") for item in group],
                }
            )
        payload = {
            "kind": bucket,
            "count": len(rows),
            "date_range": _date_bounds(rows, ("start", "stop")),
            "drugs": drugs,
        }
    else:
        payload = {
            "kind": bucket,
            "count": len(rows),
            "date_range": _date_bounds(rows, ("date",)),
            "ids": [str(item.get("record_id") or "") for item in rows],
        }
    return json.dumps(payload, ensure_ascii=False)


def ranked_metrics_payload(
    graph: nx.DiGraph | None,
    case: Mapping[str, Any] | None,
    records: Mapping[str, Any] | None,
) -> str:
    rows = ranked_metrics(graph, case, records)
    return json.dumps(
        {
            "metrics": [
                {
                    "metric": item["metric"],
                    "linked_trees": item["linked_trees"],
                    "node": item["node"],
                }
                for item in rows
            ],
            "in_scope": in_scope_candidate_ids(case),
        },
        ensure_ascii=False,
    )


def _by_id(records: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    indexed = indexed_records(records)
    for kind in RECORD_KINDS:
        for row in indexed.get(kind) or []:
            ident = str(row.get("record_id") or "").strip()
            if ident:
                found[ident] = dict(row)
                found[ident]["_kind"] = kind
    return found


def _select_rows(
    records: Mapping[str, Any] | None,
    *,
    kinds: Sequence[str],
    metric: str = "",
    drug: str = "",
    record_ids: Sequence[str] | None = None,
    start: str | None = None,
    end: str | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    by_id = _by_id(records)
    if record_ids is not None:
        rows: list[dict[str, Any]] = []
        for ident in record_ids:
            key = str(ident or "").strip()
            if key not in by_id:
                return None, tool_error("record_ids", f"{key} is not in the record store", record_ids_of(records) or "(none)")
            row = by_id[key]
            if row.get("_kind") not in kinds:
                return None, tool_error("record_ids", f"{key} is the wrong kind for this block", record_ids_of(records) or "(none)")
            rows.append(row)
        return rows, None
    indexed = indexed_records(records)
    rows = []
    for kind in kinds:
        for row in indexed.get(kind) or []:
            if metric and str(row.get("metric") or "").strip() != metric:
                continue
            if drug and str(row.get("drug") or "").strip() != drug:
                continue
            if not _row_in_date_range(row, start, end):
                continue
            rows.append(row)
    return rows, None


def _coerce_record_ids(raw: Any) -> list[str] | None | str:
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.startswith("["):
            try:
                raw = json.loads(text)
            except json.JSONDecodeError:
                return [text]
        else:
            return [item.strip() for item in text.split(",") if item.strip()]
    if not isinstance(raw, list):
        return tool_error("record_ids", "needs a list of ids", "lab:0")
    return [str(item).strip() for item in raw if str(item).strip()]


def _block_id(kind: str, metric: str, drug: str, used: set[str]) -> str:
    base = _SLUG.sub("_", (metric or drug or kind).strip().lower()).strip("_") or kind
    candidate = base
    suffix = len(used)
    while candidate in used:
        suffix += 1
        candidate = f"{base}_{suffix}"
    used.add(candidate)
    return candidate


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _span_payload(row: Mapping[str, Any]) -> dict[str, Any] | None:
    span = row.get("span")
    if not isinstance(span, dict):
        return None
    doc_id = str(span.get("doc_id") or "").strip()
    start = span.get("start")
    end = span.get("end")
    if not doc_id or not isinstance(start, int) or not isinstance(end, int) or end <= start:
        return None
    return {"doc_id": doc_id, "start": start, "end": end}


def case_with_record_numbers(
    case: Mapping[str, Any] | None,
    records: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Expose lab values as patient reads so AI1 can check cited numbers."""
    out = copy.deepcopy(dict(case) if isinstance(case, Mapping) else {})
    reads = dict(out.get("reads") or {})
    patient = dict(reads.get("patient") or {})
    for row in indexed_records(records).get("labs") or []:
        metric = str(row.get("metric") or "").strip()
        number = _numeric(row.get("value"))
        if not metric or number is None:
            continue
        current = dict(patient.get(metric) or {})
        values = [item for item in (current.get("values") or []) if isinstance(item, (int, float))]
        existing = _numeric(current.get("value"))
        if existing is not None and existing not in values:
            values.append(existing)
        if number not in values:
            values.append(number)
        current["id"] = metric
        current["present"] = True
        current["value"] = number
        current["values"] = values
        patient[metric] = current
    reads["patient"] = patient
    out["reads"] = reads
    return out


def fill_block(
    spec: Mapping[str, Any],
    *,
    records: Mapping[str, Any] | None,
    case: Mapping[str, Any] | None,
    graph: nx.DiGraph | None,
    used_ids: set[str],
) -> tuple[dict[str, Any] | None, str | None]:
    kind = str(spec.get("kind") or "").strip()
    if kind not in BLOCK_KINDS:
        return None, tool_error("kind", "unknown block kind", BLOCK_KINDS)
    metric = str(spec.get("metric") or "").strip()
    drug = str(spec.get("drug") or "").strip()
    parsed_range = _parse_date_range(spec.get("date_range"))
    if isinstance(parsed_range, str):
        return None, parsed_range
    start, end = parsed_range
    record_ids = _coerce_record_ids(spec.get("record_ids"))
    if isinstance(record_ids, str):
        return None, record_ids
    block_id = _block_id(kind, metric, drug, used_ids)
    if kind == "table":
        if metric and metric not in metric_names(records):
            return None, tool_error("metric", f"{metric} is not in the record store", metric_names(records) or "(none)")
        rows, err = _select_rows(
            records,
            kinds=("labs",),
            metric=metric,
            record_ids=record_ids,
            start=start,
            end=end,
        )
        if err:
            return None, err
        filled_rows = []
        for row in rows or []:
            filled_rows.append(
                {
                    "record_id": row.get("record_id"),
                    "date": row.get("date"),
                    "value": row.get("value"),
                    "unit": row.get("unit") or "",
                    "span": _span_payload(row),
                }
            )
        filled_rows.sort(key=lambda item: str(item.get("date") or ""))
        return {
            "id": block_id,
            "kind": "table",
            "metric": metric,
            "columns": ["date", "value", "unit"],
            "rows": filled_rows,
        }, None
    if kind == "trend":
        if not metric:
            return None, tool_error("metric", "a metric is required for a trend", metric_names(records) or "(none)")
        if metric not in metric_names(records):
            return None, tool_error("metric", f"{metric} is not in the record store", metric_names(records) or "(none)")
        rows, err = _select_rows(
            records,
            kinds=("labs",),
            metric=metric,
            record_ids=record_ids,
            start=start,
            end=end,
        )
        if err:
            return None, err
        points: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        unit = ""
        ordered = sorted(rows or [], key=lambda item: str(item.get("date") or ""))
        for row in ordered:
            number = _numeric(row.get("value"))
            if number is None:
                continue
            date = str(row.get("date") or "").strip()
            points.append({"ordinal": len(points), "value": number, "at": date or None})
            if date:
                events.append({"at": date, "label": str(row.get("value"))})
            unit = str(row.get("unit") or unit)
        range_text = ""
        bounds = _date_bounds(ordered, ("date",))
        if bounds:
            range_text = f"{bounds[0]} to {bounds[1]}"
        return {
            "id": block_id,
            "kind": "trend",
            "metric": metric,
            "feature": metric,
            "unit": unit,
            "range": range_text,
            "points": points,
            "events": events,
        }, None
    if kind == "med_timeline":
        if drug and drug not in drug_names(records):
            return None, tool_error("drug", f"{drug} is not in the record store", drug_names(records) or "(none)")
        rows, err = _select_rows(
            records,
            kinds=("meds",),
            drug=drug,
            record_ids=record_ids,
            start=start,
            end=end,
        )
        if err:
            return None, err
        items = []
        for row in rows or []:
            items.append(
                {
                    "record_id": row.get("record_id"),
                    "drug": row.get("drug"),
                    "dose": row.get("dose") or "",
                    "start": row.get("start"),
                    "stop": row.get("stop"),
                    "span": _span_payload(row),
                }
            )
        items.sort(key=lambda item: str(item.get("start") or ""))
        return {"id": block_id, "kind": "med_timeline", "drug": drug, "items": items}, None
    if kind == "quotes":
        kinds = RECORD_KINDS
        if metric:
            kinds = ("labs",)
        elif drug:
            kinds = ("meds",)
        rows, err = _select_rows(
            records,
            kinds=kinds,
            metric=metric,
            drug=drug,
            record_ids=record_ids,
            start=start,
            end=end,
        )
        if err:
            return None, err
        items = []
        for row in rows or []:
            items.append(
                {
                    "record_id": row.get("record_id"),
                    "quote": str(row.get("quote") or ""),
                    "span": _span_payload(row),
                }
            )
        return {"id": block_id, "kind": "quotes", "items": items}, None
    text = str(spec.get("text") or spec.get("body") or "")
    check_case = case_with_record_numbers(case, records)
    errors = check_generated_text(
        text,
        page={"type": CONTEXT_TABS_PAGE_TYPE, "id": block_id},
        graph=graph,
        case=check_case,
        evidence={},
        ledger={},
    )
    if errors:
        return None, errors[0]
    return {
        "id": block_id,
        "kind": GENERATED_TEXT_KIND,
        "text": text,
        "check_errors": [],
        "valid": True,
    }, None


def _tab_slug(title: str, existing: set[str]) -> str:
    base = _SLUG.sub("_", str(title or "").strip().lower()).strip("_") or "tab"
    candidate = base
    suffix = len(existing)
    while candidate in existing:
        suffix += 1
        candidate = f"{base}_{suffix}"
    existing.add(candidate)
    return candidate


def propose_tab_payload(
    state: ReasoningRunState,
    title: Any,
    blocks: Any,
    *,
    records: Mapping[str, Any] | None,
    graph: nx.DiGraph | None,
    holder: dict[str, Any],
) -> str:
    heading = str(title or "").strip()
    if not heading:
        return tool_error("title", "a tab title is required", "Potassium history")
    raw_blocks = blocks
    if isinstance(raw_blocks, str):
        try:
            raw_blocks = json.loads(raw_blocks)
        except json.JSONDecodeError:
            return tool_error(
                "blocks",
                "needs a list of block specs",
                '[{"kind": "table", "metric": "potassium"}]',
            )
    if not isinstance(raw_blocks, list) or not raw_blocks:
        return tool_error(
            "blocks",
            "needs a non-empty list of block specs",
            '[{"kind": "table", "metric": "potassium"}]',
        )
    case = state.read().payload(CASE_STORE)
    used_ids: set[str] = set()
    filled: list[dict[str, Any]] = []
    for spec in raw_blocks:
        if not isinstance(spec, dict):
            return tool_error(
                "blocks",
                "each block is an object",
                '{"kind": "table", "metric": "potassium"}',
            )
        block, err = fill_block(spec, records=records, case=case, graph=graph, used_ids=used_ids)
        if err:
            return err
        if block is not None:
            filled.append(block)
    stored = load_context_tabs(state)
    existing = {str(item.get("id") or "") for item in stored.get("tabs") or []}
    draft = holder.setdefault("tabs", [])
    if not isinstance(draft, list):
        draft = []
        holder["tabs"] = draft
    for item in draft:
        if isinstance(item, dict) and item.get("id"):
            existing.add(str(item.get("id")))
    tab_id = _tab_slug(heading, existing)
    tab: dict[str, Any] = {"id": tab_id, "title": heading, "blocks": filled}
    scope = str(holder.get("scope") or "").strip()
    if scope:
        tab["scope"] = scope
    draft.append(tab)
    stored_tabs = [dict(item) for item in stored.get("tabs") or [] if isinstance(item, dict)]
    if not any(str(item.get("id") or "") == tab_id for item in stored_tabs):
        stored_tabs.append(tab)
        save_context_tabs(state, stored_tabs)
    on_tab = holder.get("on_tab")
    if callable(on_tab):
        on_tab(tab)
    return json.dumps(
        {
            "id": tab_id,
            "title": heading,
            "blocks": [str(item.get("kind") or "") for item in filled],
        },
        ensure_ascii=False,
    )


def finish_tabs_payload(state: ReasoningRunState, holder: dict[str, Any]) -> str:
    if holder.get("kind") == "finished":
        return tool_error("finish_tabs", "was already called", "stop after a successful finish_tabs")
    draft = holder.get("tabs") if isinstance(holder.get("tabs"), list) else []
    stored = load_context_tabs(state)
    tabs = [dict(item) for item in (stored.get("tabs") or []) if isinstance(item, dict)]
    seen = {str(item.get("id") or "") for item in tabs}
    for item in draft:
        if not isinstance(item, dict):
            continue
        ident = str(item.get("id") or "").strip()
        if not ident or ident in seen:
            continue
        tabs.append(dict(item))
        seen.add(ident)
    save_context_tabs(state, tabs)
    holder["kind"] = "finished"
    holder["payload"] = {
        "tabs": [{"id": item.get("id"), "title": item.get("title")} for item in tabs]
    }
    return json.dumps(holder["payload"], ensure_ascii=False)


def make_context_tabs_tools(
    state: ReasoningRunState,
    holder: dict[str, Any],
    *,
    item: Any = None,
    worker: Any = None,
    records: Mapping[str, Any] | None = None,
    **_: Any,
) -> list[Any]:
    del item
    graph = getattr(worker, "graph", None) if worker is not None else None
    typed = records if records is not None else getattr(worker, "context_records", None)
    if not isinstance(typed, dict):
        typed = holder.get("records")
    if not isinstance(typed, dict):
        typed = load_typed_records(state)
    scope = str(
        (getattr(worker, "context_scope", None) if worker is not None else None)
        or holder.get("scope")
        or ""
    ).strip()
    if scope:
        holder["scope"] = scope
    on_tab = (
        getattr(worker, "context_on_tab", None) if worker is not None else None
    ) or holder.get("on_tab")
    if callable(on_tab):
        holder["on_tab"] = on_tab

    @tool("list_records")
    def list_records(kind: str, metric: str = "") -> str:
        """Counts and date ranges for one record kind. Values stay in code.

        Example: {"kind": "labs"}
        Example: {"kind": "labs", "metric": "potassium"}
        """
        return list_records_payload(typed, kind, metric)

    @tool("ranked_metrics")
    def ranked_metrics_tool() -> str:
        """Metrics linked to in-scope candidate trees first, then the rest.

        Example: {}
        """
        case = state.read().payload(CASE_STORE)
        return ranked_metrics_payload(graph, case, typed)

    @tool("propose_tab")
    def propose_tab(title: str, blocks: list[dict[str, Any]]) -> str:
        """Store one tab. Code fills every number and span from the record store.

        Example: {"title": "Potassium history", "blocks": [{"kind": "table", "metric": "potassium"}, {"kind": "trend", "metric": "potassium"}]}
        Example: {"title": "Medications", "blocks": [{"kind": "med_timeline"}]}
        """
        return propose_tab_payload(
            state,
            title,
            blocks,
            records=typed,
            graph=graph,
            holder=holder,
        )

    @tool("finish_tabs")
    def finish_tabs() -> str:
        """Keep the proposed tabs and end this worker.

        Example: {}
        """
        return finish_tabs_payload(state, holder)

    tools: list[Any] = [list_records, propose_tab, finish_tabs]
    if scope != PATIENT_TAB_SCOPE:
        tools.insert(1, ranked_metrics_tool)
    return tools


def _own_message(state: ReasoningRunState, item: Any, worker: Any = None, **_: Any) -> HumanMessage:
    del item
    scope = str(getattr(worker, "context_scope", None) or "").strip() if worker is not None else ""
    if scope == PATIENT_TAB_SCOPE:
        return HumanMessage(
            content=(
                "Build patient-context tabs from this patient's records alone. "
                "Work from the records only; candidate diagnoses and the current recording stay out of this job. "
                "Call finish_tabs when the set is enough."
            ),
            id=CONTEXT_TABS_OWN_ID,
        )
    case = state.read().payload(CASE_STORE)
    extra = getattr(worker, "context_candidates", None)
    if isinstance(extra, (list, tuple)) and extra:
        names = [str(item).strip() for item in extra if str(item).strip()]
    else:
        names = in_scope_candidate_ids(case)
    listed = ", ".join(names) if names else "(none)"
    if scope == SIGNAL_TAB_SCOPE:
        return HumanMessage(
            content=(
                "Build signal-context tabs from the mapped context of this recording "
                f"and these in-scope candidate diagnoses: {listed}. "
                "Start with ranked_metrics. Call finish_tabs when the set is enough."
            ),
            id=CONTEXT_TABS_OWN_ID,
        )
    return HumanMessage(
        content=(
            "Build patient-context tabs for this case. "
            f"In-scope candidate diagnoses: {listed}. "
            "Start with ranked_metrics. Propose table and trend blocks for the "
            "metrics those trees use. Call finish_tabs when the set is enough."
        ),
        id=CONTEXT_TABS_OWN_ID,
    )


def _parse_outcome(
    holder: dict[str, Any],
    *,
    item: Any,
    worker_id: str,
    wave: Any = None,
    worker: Any = None,
    **_: Any,
) -> WorkerOutcome | None:
    del worker
    if holder.get("kind") != "finished":
        return None
    payload = holder.get("payload") if isinstance(holder.get("payload"), dict) else {}
    return WorkerOutcome(
        diagnosis=str(item),
        worker_id=worker_id,
        wave=wave,
        status=STATUS_FINISHED,
        argument=json.dumps(payload, ensure_ascii=False),
    )


def _started_payload(item: Any, **_: Any) -> dict[str, Any]:
    return {"item": str(item)}


CONTEXT_TABS_KIND = WorkerKind(
    name=CONTEXT_TABS_KIND_NAME,
    prompt_file="context_tabs",
    skill_names=("patient_context",),
    role="worker",
    system_id=CONTEXT_TABS_SYSTEM_ID,
    include_shared_case=False,
    no_result_error="context tabs worker returned no result",
    worker_id_for=lambda item: f"context_tabs:{item}",
    make_tools=make_context_tabs_tools,
    own_message=_own_message,
    parse_outcome=_parse_outcome,
    started_payload=_started_payload,
)

CONTEXT_TABS_KIND_PATIENT = replace(
    CONTEXT_TABS_KIND,
    name="context_tabs_patient",
    prompt_file="context_tabs_patient",
    skill_names=(),
    worker_id_for=lambda item: f"context_tabs_patient:{item}",
)

CONTEXT_TABS_KIND_SIGNAL = replace(
    CONTEXT_TABS_KIND,
    name="context_tabs_signal",
    prompt_file="context_tabs_signal",
    skill_names=(),
    worker_id_for=lambda item: f"context_tabs_signal:{item}",
)

CONTEXT_TABS_SPEC = WorkerSpec(
    name=CONTEXT_TABS_KIND_NAME,
    prompt=WorkerPrompt(file="context_tabs", system_id=CONTEXT_TABS_SYSTEM_ID),
    skills=("patient_context",),
    tools=WorkerTools(make_tools=make_context_tabs_tools),
    output=WorkerOutput(parse_outcome=_parse_outcome),
    task_message=WorkerTaskMessage(own_message=_own_message, started_payload=_started_payload),
    include_shared_case=False,
)

CONTEXT_TABS_SPEC_PATIENT = replace(
    CONTEXT_TABS_SPEC,
    name="context_tabs_patient",
    prompt=WorkerPrompt(file="context_tabs_patient", system_id=CONTEXT_TABS_SYSTEM_ID),
    skills=(),
)

CONTEXT_TABS_SPEC_SIGNAL = replace(
    CONTEXT_TABS_SPEC,
    name="context_tabs_signal",
    prompt=WorkerPrompt(file="context_tabs_signal", system_id=CONTEXT_TABS_SYSTEM_ID),
    skills=(),
)


def kind_for_scope(
    scope: str | None,
    agent_name: str = CONTEXT_TABS_AGENT,
) -> WorkerKind | WorkerSpec:
    token = str(scope or "").strip()
    del agent_name
    if token == PATIENT_TAB_SCOPE:
        return CONTEXT_TABS_SPEC_PATIENT
    if token == SIGNAL_TAB_SCOPE:
        return CONTEXT_TABS_SPEC_SIGNAL
    return CONTEXT_TABS_SPEC


def context_tab_prompt_text(scope: str | None, agent_name: str = CONTEXT_TABS_AGENT) -> str:
    return kind_for_scope(scope, agent_name=agent_name).system_prompt_text(agent_name)


def linked_metric_names(
    graph: nx.DiGraph | None,
    case: Mapping[str, Any] | None,
    records: Mapping[str, Any] | None,
) -> list[str]:
    """Metrics whose KB Patient node links to an in-scope candidate."""
    names: list[str] = []
    for metric in metric_names(records):
        if trees_using_metric(graph, case, metric):
            names.append(metric)
    return names


class IdleContextTabsModel(BaseChatModel):
    """Finish with no tabs. Separate from the lead's scripted fake."""

    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "idle-context-tabs"

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        token_usage = {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0}
        if self.cursor == 0:
            self.cursor += 1
            message: Any = AIMessage(
                content="No extra context tabs.",
                tool_calls=[
                    {
                        "name": "finish_tabs",
                        "args": {},
                        "id": "ct-finish",
                        "type": "tool_call",
                    }
                ],
                response_metadata={"token_usage": token_usage},
            )
        else:
            self.cursor += 1
            message = AIMessage(
                content="Context tabs finished.",
                response_metadata={"token_usage": token_usage},
            )
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": token_usage},
        )

    def bind_tools(self, tools: Sequence[BaseTool | dict], **kwargs: Any) -> "IdleContextTabsModel":
        del tools, kwargs
        return self

    def with_config(self, config: dict | None = None, **kwargs: Any) -> "IdleContextTabsModel":
        del config, kwargs
        return self


def _llm_for_context_tabs(llm: Any, context_tabs_llm: Any) -> Any:
    if context_tabs_llm is not None:
        return context_tabs_llm
    return llm


def run_context_tabs_worker(
    state: ReasoningRunState,
    item: str = "tabs",
    *,
    llm: Any,
    model_name: str = "",
    agent_name: str = CONTEXT_TABS_AGENT,
    graph: nx.DiGraph | None = None,
    records: Mapping[str, Any] | None = None,
    scope: str | None = None,
    on_tab: Callable[[Mapping[str, Any]], None] | None = None,
    candidates: Sequence[str] | None = None,
) -> WorkerOutcome:
    worker = LeadWorker(
        state,
        kind_for_scope(scope, agent_name=agent_name),
        llm,
        model_name,
        agent_name=agent_name,
        graph=graph,
    )
    if records is not None:
        worker.context_records = stored_records(records)
    if scope:
        worker.context_scope = str(scope)
    if on_tab is not None:
        worker.context_on_tab = on_tab
    if candidates is not None:
        worker.context_candidates = [str(item).strip() for item in candidates if str(item).strip()]
    return worker.start(item)


def run_context_tabs_phase(
    state: ReasoningRunState,
    *,
    llm: Any,
    model_name: str = "",
    agent_name: str = CONTEXT_TABS_AGENT,
    graph: nx.DiGraph | None = None,
    records: Mapping[str, Any] | None = None,
    context_tabs_llm: Any = None,
) -> list[WorkerOutcome]:
    typed = load_typed_records(state, records)
    if not records_have_rows(typed):
        return []
    model = _llm_for_context_tabs(llm, context_tabs_llm)
    outcomes: list[WorkerOutcome] = []
    for group in worker_document_groups(typed):
        slice_records = filter_records_for_group(typed, group)
        outcomes.append(
            run_context_tabs_worker(
                state,
                str(group.get("item") or "tabs"),
                llm=model,
                model_name=model_name,
                agent_name=agent_name,
                graph=graph,
                records=slice_records,
            )
        )
    return outcomes


def tabs_from_case(case: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(case, Mapping):
        return []
    raw = case.get("context_tabs") or case.get("patient_context_tabs")
    if isinstance(raw, dict):
        rows = raw.get("tabs")
    else:
        rows = raw
    if not isinstance(rows, list):
        return []
    return [dict(item) for item in rows if isinstance(item, dict)]


def load_tabs_for_page(
    *,
    run_dir: Any = None,
    case: Mapping[str, Any] | None = None,
    tabs: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if tabs is not None:
        return [dict(item) for item in tabs if isinstance(item, Mapping)]
    if run_dir is not None:
        state = ReasoningRunState.for_run(run_dir)
        return list(load_context_tabs(state).get("tabs") or [])
    return tabs_from_case(case)


def _tabs_for_scope(tabs: Sequence[Mapping[str, Any]], page_type: str) -> list[dict[str, Any]]:
    kind = str(page_type or CONTEXT_TABS_PAGE_TYPE).strip() or CONTEXT_TABS_PAGE_TYPE
    matched: list[dict[str, Any]] = []
    for item in tabs:
        if not isinstance(item, Mapping):
            continue
        scope = str(item.get("scope") or CONTEXT_TABS_PAGE_TYPE).strip() or CONTEXT_TABS_PAGE_TYPE
        if scope == kind:
            matched.append(dict(item))
    return matched


def _unavailable_page(page_type: str, page_id: str, title: str) -> dict[str, Any]:
    from reasoning.wiki_pages import _page

    ident = str(page_id or "").strip() or CONTEXT_TABS_INDEX_ID
    return _page(
        page_type,
        ident,
        title,
        [{"id": "unavailable", "kind": "text", "text": UNAVAILABLE_TAB_TEXT}],
    )


def _missing_context_page(page_type: str, page_id: str, title: str) -> dict[str, Any]:
    from reasoning.wiki_pages import _page

    ident = str(page_id or "").strip() or CONTEXT_TABS_INDEX_ID
    return _page(
        page_type,
        ident,
        title,
        [{"id": "missing-context", "kind": "text", "text": MISSING_CONTEXT_LINE}],
    )


def _mapping_quote(item: Mapping[str, Any]) -> str:
    quotes = item.get("quotes")
    if isinstance(quotes, str):
        return quotes.strip()
    if not isinstance(quotes, list):
        return ""
    texts = [str(quote).strip() for quote in quotes if str(quote).strip()]
    if not texts:
        return ""
    if len(texts) == 1:
        return texts[0]
    return " ".join(texts)


def mapping_table_block(assignments: Sequence[Mapping[str, Any]] | None) -> dict[str, Any] | None:
    """One table row per accepted mapping node: value and source quote. No model call."""
    rows: list[dict[str, Any]] = []
    for item in assignments or []:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("node_name") or item.get("id") or "").strip()
        if not name:
            continue
        label = str(item.get("label") or name).strip() or name
        value = item.get("value")
        resolution = item.get("clinician_resolution")
        if isinstance(resolution, Mapping) and value is not None:
            value = f"{value} (confirmed by clinician; superseded: {', '.join(str(v) for v in resolution.get('superseded_values') or []) or 'none'})"
        rows.append(
            {
                "record_id": name,
                "node": label,
                "value": "" if value is None else value,
                "quote": _mapping_quote(item),
            }
        )
    if not rows:
        return None
    return {
        "id": MAPPING_BLOCK_ID,
        "kind": "table",
        "columns": list(MAPPING_TABLE_COLUMNS),
        "rows": rows,
    }


def _text_block(block_id: str, text: str) -> dict[str, Any]:
    return {"id": block_id, "kind": "text", "text": text}


def build_context_tab_page(
    page_id: str,
    *,
    page_type: str = CONTEXT_TABS_PAGE_TYPE,
    run_dir: Any = None,
    case: Mapping[str, Any] | None = None,
    tabs: Sequence[Mapping[str, Any]] | None = None,
    unavailable: bool = False,
    missing_context: bool = False,
    mapping: Sequence[Mapping[str, Any]] | None = None,
    context_error: str = "",
) -> dict[str, Any]:
    from reasoning.wiki_pages import WikiPageNotFound, _links_block, _page

    kind = str(page_type or CONTEXT_TABS_PAGE_TYPE).strip() or CONTEXT_TABS_PAGE_TYPE
    title = "Patient context" if kind == CONTEXT_TABS_PAGE_TYPE else "Signal context"
    loaded = load_tabs_for_page(run_dir=run_dir, case=case, tabs=tabs)
    scoped = _tabs_for_scope(loaded, kind)
    ident = str(page_id or "").strip() or CONTEXT_TABS_INDEX_ID
    if ident == CONTEXT_TABS_INDEX_ID:
        blocks: list[dict[str, Any]] = []
        if kind == CONTEXT_TABS_PAGE_TYPE:
            mapping_block = mapping_table_block(mapping)
            if mapping_block is not None:
                blocks.append(mapping_block)
        reason = str(context_error or "").strip()
        if unavailable:
            blocks.append(_text_block(CONTEXT_ERROR_BLOCK_ID, reason or UNAVAILABLE_TAB_TEXT))
        elif missing_context and kind == CONTEXT_TABS_PAGE_TYPE and not scoped:
            blocks.append(_text_block("missing-context", MISSING_CONTEXT_LINE))
        elif not scoped:
            blocks.append(_text_block(NO_EXTRA_TABS_BLOCK_ID, NO_EXTRA_TABS_LINE))
        items = [
            {
                "type": kind,
                "id": str(tab.get("id") or ""),
                "label": str(tab.get("title") or tab.get("id") or ""),
            }
            for tab in scoped
            if str(tab.get("id") or "").strip()
        ]
        if items:
            blocks.append(_links_block(CONTEXT_TABS_INDEX_ID, "tabs", items))
        return _page(kind, CONTEXT_TABS_INDEX_ID, title, blocks)
    for tab in scoped:
        if str(tab.get("id") or "") == ident:
            blocks = [dict(item) for item in (tab.get("blocks") or []) if isinstance(item, dict)]
            return _page(
                kind,
                ident,
                str(tab.get("title") or ident),
                blocks,
            )
    if unavailable:
        return _unavailable_page(kind, ident, ident)
    raise WikiPageNotFound(kind, ident)


def build_patient_context_page(
    page_id: str,
    *,
    run_dir: Any = None,
    case: Mapping[str, Any] | None = None,
    tabs: Sequence[Mapping[str, Any]] | None = None,
    unavailable: bool = False,
    missing_context: bool = False,
    mapping: Sequence[Mapping[str, Any]] | None = None,
    context_error: str = "",
    page_type: str = CONTEXT_TABS_PAGE_TYPE,
) -> dict[str, Any]:
    return build_context_tab_page(
        page_id,
        page_type=page_type,
        run_dir=run_dir,
        case=case,
        tabs=tabs,
        unavailable=unavailable,
        missing_context=missing_context,
        mapping=mapping,
        context_error=context_error,
    )


def session_tabs_present(case: Mapping[str, Any] | None, state: ReasoningRunState | None = None) -> list[dict[str, Any]]:
    if isinstance(case, Mapping):
        raw = case.get("context_tabs") or case.get("patient_context_tabs")
        if isinstance(raw, dict) and raw.get("from_session"):
            rows = raw.get("tabs")
            if isinstance(rows, list):
                return [dict(item) for item in rows if isinstance(item, dict)]
            return []
    found = tabs_from_case(case)
    if found:
        return found
    if state is not None:
        return list(load_context_tabs(state).get("tabs") or [])
    return []


def reuse_session_tabs(state: ReasoningRunState, tabs: Sequence[Mapping[str, Any]]) -> None:
    save_context_tabs(state, tabs)


def builtin_context_tabs_fn(session: Any, request: Mapping[str, Any]) -> dict[str, Any]:
    """Production context-tabs agent. Tests inject ``context_tabs_fn`` instead.

    ``request["run_dir"]`` is required and must be a session-owned folder.
    The run is kept. Callers are the case route, the case CLI, and the demo
    path through ``start_case_session``, which sets ``run_dir``.
    """
    from pathlib import Path

    from reasoning.harness import seed_zero_beat_run
    from reasoning.run_state import CASE_STORE, discard_reasoning_run_state

    kind = str(request.get("kind") or PATIENT_TAB_SCOPE)
    on_tab = request.get("on_tab")
    records = request.get("records") if isinstance(request.get("records"), dict) else None
    candidates = request.get("candidates") if isinstance(request.get("candidates"), list) else []
    graph = request.get("graph")
    llm = request.get("llm")
    run_dir_text = str(request.get("run_dir") or "").strip()
    if not run_dir_text:
        raise ValueError("context tabs require request['run_dir']")
    run_dir = Path(run_dir_text)
    from app.case_session_records import session_record_open

    if not session_record_open(session):
        return {"tabs": [], "status": "stopped"}
    run_dir.mkdir(parents=True, exist_ok=True)
    if llm is None:
        llm = _llm_for_builtin()
    try:
        state, _fixture = seed_zero_beat_run(run_dir)
        case: dict[str, Any] = {}
        if records is not None:
            case["patient_records"] = records
        if kind == PATIENT_TAB_SCOPE:
            case["candidates"] = []
        elif candidates:
            case["candidates"] = [{"id": str(item)} for item in candidates]
        mapped = request.get("mapped_context")
        if isinstance(mapped, dict) and kind == SIGNAL_TAB_SCOPE:
            case["patient_values"] = dict(mapped)
        with state.write("session-context-tabs") as tx:
            current = dict(tx.current(CASE_STORE) or {})
            current.update(case)
            tx.replace(CASE_STORE, current)
        outcome = run_context_tabs_worker(
            state,
            kind,
            llm=llm,
            model_name=str(getattr(llm, "model_name", "") or "context-tabs"),
            graph=graph,
            records=records,
            scope=kind,
            on_tab=on_tab if callable(on_tab) else None,
            candidates=candidates if kind == SIGNAL_TAB_SCOPE else [],
        )
        tabs = list(load_context_tabs(state).get("tabs") or [])
        error = str(getattr(outcome, "error", "") or "").strip()
        payload: dict[str, Any] = {"tabs": tabs, "status": getattr(outcome, "status", "")}
        if error:
            payload["error"] = error
        return payload
    finally:
        discard_reasoning_run_state(run_dir)


def context_tabs_llm(request: Mapping[str, Any] | None = None) -> tuple[Any, str]:
    """The LLM the tabs worker will call, and that LLM's model name.

    ``request["llm"]`` wins. Otherwise this builds the diagnosis-reasoning
    client. A client that cannot be built yields ``(None, "")``; the caller
    fills the model id from the connection without placing a call.
    """
    llm = request.get("llm") if isinstance(request, Mapping) else None
    if llm is None:
        try:
            llm = _llm_for_builtin()
        except Exception:
            llm = None
    model_id = ""
    if llm is not None:
        model_id = str(
            getattr(llm, "model_name", None) or getattr(llm, "model", None) or ""
        )
    return llm, model_id


def _llm_for_builtin() -> Any:
    from ecgpipeline.llm_settings import chat_openai
    from ecgpipeline.paid_attempt import scope_each_call

    return scope_each_call(chat_openai("diagnosis_reasoning", timeout=120, max_retries=2))


__all__ = [
    "BLOCK_KINDS",
    "CONTEXT_TABS_INDEX_ID",
    "CONTEXT_TABS_KIND",
    "CONTEXT_TABS_KIND_NAME",
    "CONTEXT_TABS_KIND_PATIENT",
    "CONTEXT_TABS_KIND_SIGNAL",
    "CONTEXT_TABS_SPEC",
    "CONTEXT_TABS_SPEC_PATIENT",
    "CONTEXT_TABS_SPEC_SIGNAL",
    "CONTEXT_TABS_PAGE_TYPE",
    "CONTEXT_TABS_STORE",
    "IdleContextTabsModel",
    "PATIENT_TAB_SCOPE",
    "SIGNAL_CONTEXT_PAGE_TYPE",
    "SIGNAL_TAB_SCOPE",
    "UNAVAILABLE_TAB_TEXT",
    "NO_EXTRA_TABS_LINE",
    "MISSING_CONTEXT_LINE",
    "mapping_table_block",
    "blank_context_tabs",
    "build_context_tab_page",
    "build_patient_context_page",
    "builtin_context_tabs_fn",
    "case_with_record_numbers",
    "CONTEXT_TABS_AGENT",
    "context_tab_prompt_text",
    "context_tabs_llm",
    "fill_block",
    "indexed_records",
    "kind_for_scope",
    "linked_metric_names",
    "list_records_payload",
    "load_context_tabs",
    "load_typed_records",
    "make_context_tabs_tools",
    "ranked_metrics",
    "ranked_metrics_payload",
    "records_have_rows",
    "reuse_session_tabs",
    "run_context_tabs_phase",
    "run_context_tabs_worker",
    "save_context_tabs",
    "session_tabs_present",
    "worker_document_groups",
]
