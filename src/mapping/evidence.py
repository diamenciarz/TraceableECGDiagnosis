"""Read-only Patient Context evidence cards, grouped per document (STA-337 A8)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from mapping.quotes import document_id_of
from mapping.types import (
    CONFLICT_POLARITIES,
    STATUS_FAILED,
    STATUS_READ,
    DocumentResult,
)

USAGE_USED = "used"
USAGE_OVERRIDDEN = "not used / overridden"
SOURCE_PATIENT = "patient"
SOURCE_SIGNAL = "signal"
CARD_KIND_VALUE = "value"
EVIDENCE_NOTE_CARD = "note"
NOTE_NOT_IN_RULES = "context note, not used in rules until confirmed"
EMPTY_DOCUMENT_LINE = "No assignments from this document."
EVIDENCE_BLOCK_ID = "patient-evidence"
EVIDENCE_BLOCK_KIND = "patient_evidence"


def documents_with_evidence(
    documents: Sequence[Mapping[str, Any]],
    results: Sequence[DocumentResult],
    *,
    applied_values: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Group A2 values and notes under each document, with A3 used/overridden badges.

    ``not_mentioned`` is not shown as evidence. Document order is patient first,
    then signal. Quote spans stay the stored offsets; this function does not
    search document text.
    """
    applied = dict(applied_values or {})
    ordered = _ordered_documents(documents)
    by_document = _index_results(results)
    multi_docs = _subjects_with_several_documents(results)
    rows: list[dict[str, Any]] = []
    used: set[int] = set()
    for document in ordered:
        result = _result_for(document, by_document, used)
        doc_id = str(result.document_id if result is not None else document_id_of(dict(document)))
        name = str(
            (result.document_name if result is not None else "") or document.get("name") or doc_id
        ).strip() or doc_id
        status = STATUS_FAILED if result is not None and result.status == STATUS_FAILED else STATUS_READ
        cards = _cards_for_document(result, doc_id=doc_id, status=status, applied=applied, multi_docs=multi_docs)
        rows.append(
            {
                "document_id": doc_id,
                "document_name": name,
                "source": _source_of(document),
                "status": status,
                "text": str(document.get("text") or ""),
                "cards": cards,
            }
        )
    return rows


def evidence_documents_block(documents: Sequence[Mapping[str, Any]] | None) -> dict[str, Any] | None:
    """Wiki block for the Patient Context tab. Omits the block when there are no documents."""
    rows = [dict(item) for item in documents or [] if isinstance(item, Mapping)]
    if not rows:
        return None
    return {
        "id": EVIDENCE_BLOCK_ID,
        "kind": EVIDENCE_BLOCK_KIND,
        "documents": rows,
    }


def _ordered_documents(documents: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    patient: list[Mapping[str, Any]] = []
    signal: list[Mapping[str, Any]] = []
    for item in documents:
        if _source_of(item) == SOURCE_SIGNAL:
            signal.append(item)
        else:
            patient.append(item)
    return [*patient, *signal]


def _source_of(document: Mapping[str, Any]) -> str:
    raw = str(document.get("source") or "").strip().lower()
    return SOURCE_SIGNAL if raw == SOURCE_SIGNAL else SOURCE_PATIENT


def _index_results(results: Sequence[DocumentResult]) -> list[DocumentResult]:
    return [item for item in results if isinstance(item, DocumentResult)]


def _result_for(
    document: Mapping[str, Any],
    results: Sequence[DocumentResult],
    used: set[int],
) -> DocumentResult | None:
    doc_id = document_id_of(dict(document))
    name = str(document.get("name") or "").strip()
    for result in results:
        marker = id(result)
        if marker in used:
            continue
        if result.document_id == doc_id:
            used.add(marker)
            return result
    for result in results:
        marker = id(result)
        if marker in used:
            continue
        if name and result.document_name == name:
            used.add(marker)
            return result
    return None


def _subjects_with_several_documents(results: Sequence[DocumentResult]) -> set[str]:
    by_subject: dict[str, set[str]] = defaultdict(set)
    for result in results:
        for row in result.candidates:
            if not isinstance(row, dict):
                continue
            if str(row.get("polarity") or "") not in CONFLICT_POLARITIES:
                continue
            subject = str(row.get("subject_key") or "").strip()
            if subject:
                by_subject[subject].add(result.document_id)
    return {key for key, docs in by_subject.items() if len(docs) > 1}


def _cards_for_document(
    result: DocumentResult | None,
    *,
    doc_id: str,
    status: str,
    applied: Mapping[str, Any],
    multi_docs: set[str],
) -> list[dict[str, Any]]:
    if result is None:
        return []
    cards: list[dict[str, Any]] = []
    for index, row in enumerate(result.candidates):
        if not isinstance(row, dict):
            continue
        polarity = str(row.get("polarity") or "").strip()
        if polarity not in CONFLICT_POLARITIES:
            continue
        subject = str(row.get("subject_key") or "").strip()
        if not subject:
            continue
        node_name = str(row.get("node_name") or subject)
        card: dict[str, Any] = {
            "id": f"value:{doc_id}:{subject}:{index}",
            "kind": CARD_KIND_VALUE,
            "subject_key": subject,
            "node_name": node_name,
            "label": str(row.get("label") or node_name),
            "value": row.get("value"),
            "unit": str(row.get("unit") or "").strip(),
            "measured_date": str(row.get("measured_date") or "").strip(),
            "polarity": polarity,
            "quotes": _quote_list(row.get("quotes")),
            "spans": _spans_for_document(row.get("spans"), doc_id),
            "document_status": status,
        }
        motivation = str(row.get("motivation") or "").strip()
        if motivation:
            card["motivation"] = motivation
        usage = _usage_badge(subject, row.get("value"), applied, subject in multi_docs)
        if usage is not None:
            card["usage"] = usage
        cards.append(card)
    for index, note in enumerate(result.notes):
        if not isinstance(note, dict):
            continue
        note_id = str(note.get("note_id") or f"{index}")
        why = str(note.get("why_relevant") or "").strip()
        card = {
            "id": f"note:{doc_id}:{note_id}",
            "kind": EVIDENCE_NOTE_CARD,
            "label": NOTE_NOT_IN_RULES,
            "text": str(note.get("text") or "").strip(),
            "quotes": _quote_list(note.get("quotes")),
            "spans": _spans_for_document(note.get("spans"), doc_id),
            "document_status": status,
        }
        if why:
            card["why_relevant"] = why
            card["motivation"] = why
        cards.append(card)
    return cards


def _usage_badge(subject: str, value: Any, applied: Mapping[str, Any], multi: bool) -> str | None:
    if not multi:
        return None
    if subject not in applied:
        return USAGE_OVERRIDDEN
    if applied[subject] == value:
        return USAGE_USED
    return USAGE_OVERRIDDEN


def _spans_for_document(raw: Any, doc_id: str) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    spans: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        if str(item.get("doc_id") or "").strip() != doc_id:
            continue
        start = item.get("start")
        end = item.get("end")
        if not isinstance(start, int) or not isinstance(end, int) or end <= start:
            continue
        spans.append({"doc_id": doc_id, "start": start, "end": end})
    return spans


def _quote_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else []
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if str(item or "").strip()]
