"""Assign leaf Patient-node values from a patient's context documents."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from app.graph_service import validate_graph_path
from app.patient_assignment_cache import (
    cached_patient_values,
    load_any_assignment_cache,
    load_assignment_cache,
    merge_assignments,
    save_assignment_cache,
    values_from_assignments,
)
from app.patient_records import (
    empty_records,
    records_response,
)
from symptom_detection.rule_cache import delete_rule_cache, patient_values_key
from app.patients import documents_for_signal, identities_for_signals
from kb.patient_datatypes import ALLOWED_VALUES_ATTR, decode_allowed_values
from symptom_detection.patient_values import normalize_patient_datatype

def patient_values_version() -> str:
    """Paid-cache version name: ``patient_values_default`` from the registry.

    Not a second hard-coded token. The registry default is the only name.
    """
    from app.evaluation_agents import default_version

    return default_version("patient_values")


def __getattr__(name: str) -> str:
    if name == "PATIENT_VALUES_VERSION":
        return patient_values_version()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_MAX_DOCUMENT_CHARS = 12_000
_WS = re.compile(r"\s+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def apply_patient_value_overrides(
    subject: dict[str, Any] | None,
    values: dict[str, Any] | None,
) -> dict[str, Any]:
    """Copy ``subject`` and lay accepted Patient values on top.

    Recording files stay unchanged. An empty override leaves the copy as it was.
    """
    merged = dict(subject or {})
    if not values:
        return merged
    for key, value in values.items():
        name = str(key).strip()
        if not name or value is None:
            continue
        merged[name] = value
    return merged


def leaf_patient_nodes(graph_path: Path) -> list[dict[str, Any]]:
    """Patient nodes a person can answer. Formula nodes are computed from those."""
    import io

    import networkx as nx

    try:
        graph = nx.read_graphml(io.BytesIO(Path(graph_path).read_bytes()))
    except Exception:
        return []
    rows: list[dict[str, Any]] = []
    for node_id, data in graph.nodes(data=True):
        if str(data.get("type") or "") != "Patient":
            continue
        if str(data.get("formula") or "").strip():
            continue
        name = str(node_id)
        datatype = normalize_patient_datatype(data.get("datatype"))
        row: dict[str, Any] = {
            "node_name": name,
            "label": str(data.get("Name") or data.get("name") or name),
            "datatype": datatype,
            "subject_key": str(data.get("subject_key") or name).strip() or name,
            "description": str(data.get("description") or "").strip(),
            "unit": str(data.get("unit") or data.get("Unit") or "").strip(),
        }
        if datatype == "enum":
            values = decode_allowed_values(data.get(ALLOWED_VALUES_ATTR))
            if not values:
                raise ValueError(f"enum Patient node {name!r} is missing allowed_values")
            row[ALLOWED_VALUES_ATTR] = values
        rows.append(row)
    rows.sort(key=lambda item: item["node_name"])
    return rows


def require_assignment_target(
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    graph_path: str,
    patient_id: str,
    signal_id: str,
) -> Path:
    path = validate_graph_path(graph_path, graph_root)
    owner_id, _owner_name = identities_for_signals(signal_root, uploaded_root).get(signal_id, ("", ""))
    if owner_id != patient_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Choose a signal that belongs to this patient",
        )
    return path


_KEEP = object()


def _store(
    graph_path: str,
    patient_id: str,
    signal_id: str,
    assignments: list[dict[str, Any]],
    records: Any = _KEEP,
    flagged: Any = _KEEP,
) -> dict[str, Any]:
    previous = cached_patient_values(graph_path, patient_id, signal_id)
    existing = None
    if records is _KEEP or flagged is _KEEP:
        existing = load_assignment_cache(graph_path, patient_id, signal_id)
    if records is _KEEP:
        records = existing.get("records") if isinstance(existing, dict) else None
    if flagged is _KEEP:
        flagged = existing.get("flagged") if isinstance(existing, dict) else None
    saved = save_assignment_cache(
        graph_path,
        patient_id,
        signal_id,
        assignments,
        records=records,
        flagged=flagged,
    )
    current = values_from_assignments(assignments)
    if patient_values_key(previous) != patient_values_key(current):
        delete_rule_cache(signal_id, graph_path, patient_id)
    payload: dict[str, Any] = {"assignments": assignments}
    if "records" in saved:
        payload["records"] = saved["records"]
        payload["flagged"] = saved.get("flagged") or []
    return payload


def assign_patient_nodes(
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    graph_path: str,
    patient_id: str,
    signal_id: str,
    cost_limit_usd: float | None = None,
) -> dict[str, Any]:
    path = require_assignment_target(graph_root, signal_root, uploaded_root, graph_path, patient_id, signal_id)
    nodes = leaf_patient_nodes(path)
    if not nodes:
        return _store(graph_path, patient_id, signal_id, [], records=empty_records(), flagged=[])
    documents = documents_for_signal(signal_id, signal_root, uploaded_root)
    from app.mapping_service import (
        app_mapping_budget,
        assignment_rows_from_artifact,
        run_patient_mapping,
    )
    from ecgpipeline.llm_settings import connection_for

    model = connection_for("patient_assignment").model
    with app_mapping_budget(signal_id, limit_usd=cost_limit_usd):
        artifact = run_patient_mapping(
            documents,
            nodes,
            model=model,
            graph_path=graph_path,
            patient_id=patient_id,
            signal_id=signal_id,
            publish=True,
            graph=None,
        )
    if artifact.get("status") != "complete":
        return {
            "status": artifact.get("status") or "incomplete",
            "reason": artifact.get("reason"),
            "assignments": [],
        }
    rows = assignment_rows_from_artifact(nodes, artifact)
    return _store(
        graph_path,
        patient_id,
        signal_id,
        rows,
        records=artifact.get("records"),
        flagged=artifact.get("flagged"),
    )


def get_patient_records(
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    patient_id: str,
    signal_id: str,
    graph_path: str | None = None,
) -> dict[str, Any]:
    owner_id, _owner_name = identities_for_signals(signal_root, uploaded_root).get(signal_id, ("", ""))
    if owner_id != patient_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Choose a signal that belongs to this patient",
        )
    if graph_path:
        validate_graph_path(graph_path, graph_root)
        cached = load_assignment_cache(graph_path, patient_id, signal_id)
    else:
        cached = load_any_assignment_cache(patient_id, signal_id)
    return records_response(cached)


def get_cached_patient_assignments(
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    graph_path: str,
    patient_id: str,
    signal_id: str,
) -> dict[str, Any]:
    path = require_assignment_target(graph_root, signal_root, uploaded_root, graph_path, patient_id, signal_id)
    cached = load_assignment_cache(graph_path, patient_id, signal_id)
    if cached is None:
        return {"assignments": None}
    nodes = leaf_patient_nodes(path)
    rows = cached.get("assignments") if isinstance(cached, dict) else None
    documents = documents_for_signal(signal_id, signal_root, uploaded_root)
    from app.patient_quote_spans import ensure_assignment_spans

    merged = merge_assignments(nodes, rows if isinstance(rows, list) else [])
    return {"assignments": ensure_assignment_spans(merged, documents)}


def put_cached_patient_assignments(
    graph_root: Path,
    signal_root: Path,
    uploaded_root: Path,
    graph_path: str,
    patient_id: str,
    signal_id: str,
    assignments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Store accepted Patient values, keeping rows this request does not mention."""
    require_assignment_target(graph_root, signal_root, uploaded_root, graph_path, patient_id, signal_id)
    existing = load_assignment_cache(graph_path, patient_id, signal_id)
    cached_rows = existing.get("assignments") if isinstance(existing, dict) else None
    by_name: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for item in cached_rows or []:
        if not isinstance(item, dict) or not item.get("node_name"):
            continue
        name = str(item["node_name"])
        if name not in by_name:
            order.append(name)
        by_name[name] = item
    for item in assignments:
        if not isinstance(item, dict) or not item.get("node_name"):
            continue
        name = str(item["node_name"])
        if name not in by_name:
            order.append(name)
        by_name[name] = item
    stored = _store(graph_path, patient_id, signal_id, [by_name[name] for name in order])
    from app.case_session import notify_patient_edit

    notify_patient_edit(
        patient_id,
        signal_id,
        graph_path,
        values_from_assignments(stored.get("assignments") if isinstance(stored, dict) else None),
    )
    return stored



def _normalize_ws(text: str) -> str:
    """Collapse every whitespace run, including newlines, to one space."""
    return _WS.sub(" ", str(text).replace("\r\n", "\n").replace("\r", "\n")).strip()


def _quote_in_context(quote: str, context: str) -> bool:
    needle = _normalize_ws(quote)
    if not needle:
        return False
    return needle in _normalize_ws(context)


def _sentences(context: str) -> list[str]:
    parts = _SENTENCE_SPLIT.split(str(context).replace("\r\n", "\n").replace("\r", "\n"))
    return [part.strip() for part in parts if part.strip()]


def _closest_sentence(quote: str, context: str) -> str:
    sentences = _sentences(context)
    if not sentences:
        return ""
    needle = _normalize_ws(quote)
    best = sentences[0]
    best_score = -1.0
    for sentence in sentences:
        score = SequenceMatcher(None, needle, _normalize_ws(sentence)).ratio()
        if score > best_score:
            best = sentence
            best_score = score
    return best
