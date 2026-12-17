"""Quote spans for mapping tools: full document, same matcher as assignment."""

from __future__ import annotations

from typing import Any

from kb.document_spans import find_normalized_span


def document_id_of(document: dict[str, Any]) -> str:
    name = str(document.get("name") or "document").strip() or "document"
    return str(document.get("link") or name).strip() or name


def quote_not_found_error(doc: str) -> str:
    return f"Error: quote not found in {doc}"


def find_span(quote: str, documents: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return ``{doc_id, start, end}`` in the original document text, or ``None``.

    Unlike assignment's clipped concatenator, this searches each document in
    full so a paging worker can quote anywhere in its document.
    """
    for item in documents:
        text = str(item.get("text") or "")
        found = find_normalized_span(quote, text)
        if found is None:
            continue
        start, end = found
        return {"doc_id": document_id_of(item), "start": start, "end": end}
    return None


def resolve_quotes(
    quotes: Any,
    documents: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], str | None]:
    """Validate every quote through ``find_span``. On miss, a fixable error."""
    items = _quote_list(quotes)
    spans: list[dict[str, Any]] = []
    stored: list[str] = []
    doc = document_id_of(documents[0]) if documents else "document"
    for quote in items:
        span = find_span(quote, documents)
        if span is None:
            return [], [], quote_not_found_error(doc)
        stored.append(quote)
        spans.append(span)
    return stored, spans, None


def _quote_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        text = raw.strip()
        return [text] if text else []
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text:
            out.append(text)
    return out
