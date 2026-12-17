"""Read-only load of Patient Context evidence from A2 cache and assignment picks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.patient_assignment import apply_patient_value_overrides
from app.patient_assignment_cache import load_assignment_cache, values_from_assignments
from app.patients import documents_for_signal
from mapping.cache import MappingExtractionCache
from mapping.evidence import documents_with_evidence, evidence_documents_block
from mapping.quotes import document_id_of
from mapping.types import STATUS_READ, DocumentResult


def load_patient_context_evidence(
    *,
    graph_path: str,
    patient_id: str,
    signal_id: str,
    signal_root: Path,
    uploaded_root: Path,
    cache: MappingExtractionCache | None = None,
) -> list[dict[str, Any]]:
    """Compose per-document evidence cards. Writes nothing."""
    documents = _tagged_documents(signal_id, signal_root, uploaded_root)
    results = _cached_results(patient_id, documents, cache or MappingExtractionCache())
    cached = load_assignment_cache(graph_path, patient_id, signal_id)
    rows = cached.get("assignments") if isinstance(cached, dict) else None
    applied = apply_patient_value_overrides(
        {},
        values_from_assignments(rows if isinstance(rows, list) else None),
    )
    rows = documents_with_evidence(documents, results, applied_values=applied)
    return annotate_evidence_run_ids(rows, results)


def annotate_evidence_run_ids(
    rows: list[dict[str, Any]],
    results: list[DocumentResult],
) -> list[dict[str, Any]]:
    """Attach each document's mapping run id. The client does not build paths."""
    from app.inspector_service import run_id_for_path

    by_id = {str(result.document_id): str(result.run_dir or "") for result in results}
    for row in rows:
        row["inspector_run_id"] = run_id_for_path(by_id.get(str(row.get("document_id") or ""), ""))
    return rows


def attach_patient_evidence(page: dict[str, Any], documents: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Put the evidence block first on a Patient Context wiki page. No writes."""
    block = evidence_documents_block(documents)
    if block is None:
        return page
    attached = dict(page)
    blocks = [block, *[item for item in (page.get("blocks") or []) if isinstance(item, dict)]]
    attached["blocks"] = blocks
    return attached


def _tagged_documents(signal_id: str, signal_root: Path, uploaded_root: Path) -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = []
    for item in documents_for_signal(signal_id, signal_root, uploaded_root):
        row = dict(item)
        if not str(row.get("source") or "").strip():
            row["source"] = "patient"
        loaded.append(row)
    return loaded


def _cached_results(
    patient_id: str,
    documents: list[dict[str, Any]],
    cache: MappingExtractionCache,
) -> list[DocumentResult]:
    wanted = {document_id_of(item) for item in documents}
    names = {str(item.get("name") or "").strip(): document_id_of(item) for item in documents}
    by_id: dict[str, tuple[float, DocumentResult]] = {}
    for path, payload in cache.iter_payloads():
        owner = str(payload.get("patient_id") or "")
        if owner and owner != patient_id:
            continue
        doc_id = str(payload.get("document_id") or "").strip()
        name = str(payload.get("document_name") or "").strip()
        key = doc_id if doc_id in wanted else names.get(name, "")
        if not key:
            continue
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        result = DocumentResult.from_payload(payload, cache_key=str(payload.get("cache_key") or ""))
        previous = by_id.get(key)
        if previous is None or mtime >= previous[0]:
            by_id[key] = (mtime, result)
    results: list[DocumentResult] = []
    for item in documents:
        doc_id = document_id_of(item)
        hit = by_id.get(doc_id)
        if hit is None:
            results.append(
                DocumentResult(
                    document_id=doc_id,
                    document_name=str(item.get("name") or doc_id),
                    status=STATUS_READ,
                )
            )
            continue
        results.append(hit[1])
    return results
