"""Map verbatim patient-assignment quotes to document character spans."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from kb.document_spans import find_normalized_span, normalize_ws as _normalize_ws

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ContextBlock:
    doc_id: str
    doc_name: str
    header: str
    clipped: str
    block: str


def _context_blocks(documents: list[dict[str, Any]]) -> list[_ContextBlock]:
    """Span search uses the full document. Mapping and reports do not clip it."""
    blocks: list[_ContextBlock] = []
    for item in documents:
        text = str(item.get("text") or "")
        if not text.strip():
            continue
        name = str(item.get("name") or "document")
        header = f"# {name}\n"
        doc_id = str(item.get("link") or name).strip() or name
        blocks.append(
            _ContextBlock(
                doc_id=doc_id,
                doc_name=name,
                header=header,
                clipped=text,
                block=f"{header}{text}",
            )
        )
    return blocks


def find_span(quote: str, documents: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return ``{doc_id, start, end}`` offsets in the original document text, or ``None``."""
    needle = _normalize_ws(quote)
    if not needle:
        return None
    for segment in _context_blocks(documents):
        found = find_normalized_span(quote, segment.block)
        if found is None:
            continue
        raw_start, raw_end = found
        header_len = len(segment.header)
        if raw_end <= header_len:
            continue
        doc_start = max(raw_start, header_len) - header_len
        doc_end = raw_end - header_len
        doc_end = min(doc_end, len(segment.clipped))
        if doc_start >= doc_end:
            continue
        return {"doc_id": segment.doc_id, "start": doc_start, "end": doc_end}
    return None


def spans_for_quotes(
    quotes: list[str],
    documents: list[dict[str, Any]],
) -> list[dict[str, Any] | None]:
    return [find_span(str(quote), documents) for quote in quotes]


def document_name_for_link(documents: list[dict[str, Any]], link: str) -> str:
    wanted = str(link or "").strip()
    for item in documents:
        if str(item.get("link") or "").strip() == wanted:
            name = str(item.get("name") or "").strip()
            if name:
                return name
    for item in documents:
        if str(item.get("name") or "").strip() == wanted:
            return wanted
    return wanted


def ensure_assignment_spans(
    rows: list[dict[str, Any]],
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fill missing ``spans`` on cached rows using the same text matching as assignment."""
    enriched: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        quotes = item.get("quotes") if isinstance(item.get("quotes"), list) else []
        if item.get("value") is None or not quotes:
            item["spans"] = []
            enriched.append(item)
            continue
        existing = item.get("spans") if isinstance(item.get("spans"), list) else []
        if (
            len(existing) == len(quotes)
            and quotes
            and all(
                isinstance(span, dict) and str(span.get("doc_id") or "").strip()
                for span in existing
            )
        ):
            enriched.append(item)
            continue
        spans = spans_for_quotes([str(quote) for quote in quotes], documents)
        stored: list[dict[str, Any]] = []
        node_name = str(item.get("node_name") or "")
        for quote, span in zip(quotes, spans, strict=False):
            if span is None:
                logger.info(
                    "patient_quote_span_unmatched node=%s doc_id=",
                    node_name,
                )
                continue
            stored.append(span)
        item["spans"] = stored
        enriched.append(item)
    return enriched
