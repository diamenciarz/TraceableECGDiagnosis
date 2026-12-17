"""Stored quote spans on a built KB graph.

``end`` is an exclusive character offset. ``span_kind`` comes from section metadata.
The agent does not choose it. A failure names the span and a short window, never the whole section.
``states_certainty`` is optional on a span. True means that sentence itself states how
certain or likely the diagnosis is. A span without the field is unchanged (false).
``stated_figures`` is an optional list of ``{label, value}`` copied from the quote text.

Builder ``quote()`` verification against the literature section store stays in
``graph_building.quote_spans``.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from typing import Any, Callable

Lookup = Callable[[str], Any]

LEGACY_MAP_ERROR = (
    "Error: cite a finding id from ask_sections. "
    "Do not pass {source_id: substring} or type offsets or quote text. "
    "Allowed: findings: [\"worker-001/f1\", ...]. "
    "Code expands each id to stored quote spans."
)


@dataclass(frozen=True)
class SectionRecord:
    """One section's text plus the metadata a span needs. ``text`` is the offset base."""

    section_id: str
    text: str
    source_id: str = ""
    source_version: str = ""
    section: str = ""
    page_start: int | None = None
    page_end: int | None = None
    scanned: bool = False
    table_number: str | None = None
    figure_number: str | None = None
    span_kinds: tuple[str, ...] | None = None


def record_from_document(document: Any, section_id: str = "") -> SectionRecord | None:
    """Build a record from a literature document, a dict, or a section row."""
    if document is None:
        return None
    if isinstance(document, SectionRecord):
        if section_id and document.section_id != section_id:
            return SectionRecord(
                section_id=section_id,
                text=document.text,
                source_id=document.source_id,
                source_version=document.source_version,
                section=document.section,
                page_start=document.page_start,
                page_end=document.page_end,
                scanned=document.scanned,
                table_number=document.table_number,
                figure_number=document.figure_number,
                span_kinds=document.span_kinds,
            )
        return document
    meta: dict[str, Any]
    text: str
    if isinstance(document, dict) and "metadata" not in document and "page_content" not in document:
        meta = document
        text = str(document.get("text") or "")
    else:
        raw_meta = getattr(document, "metadata", None)
        if raw_meta is None and isinstance(document, dict):
            raw_meta = document.get("metadata")
        meta = dict(raw_meta or {})
        page = getattr(document, "page_content", None)
        if page is None and isinstance(document, dict):
            page = document.get("page_content")
        text = str(page or "")
    citation = str(section_id or _citation_id(meta) or "")
    if not citation:
        return None
    kinds = meta.get("span_kinds")
    span_kinds = tuple(str(kind) for kind in kinds) if isinstance(kinds, (list, tuple)) else None
    literature_id = str(meta.get("literature_source_id") or "")
    if not literature_id:
        path_source = citation.split("/")[0] if "/" in citation else ""
        stored = str(meta.get("source_id") or "")
        literature_id = path_source if stored == citation or not stored else stored
    heading = str(meta.get("heading_path") or meta.get("section") or meta.get("title") or "")
    return SectionRecord(
        section_id=citation,
        text=text,
        source_id=literature_id,
        source_version=str(meta.get("source_version") or ""),
        section=heading,
        page_start=_page(meta.get("page_start") if meta.get("page_start") is not None else meta.get("start_page")),
        page_end=_page(meta.get("page_end")),
        scanned=bool(meta.get("scanned")),
        table_number=_optional_label(meta.get("table_number")),
        figure_number=_optional_label(meta.get("figure_number")),
        span_kinds=span_kinds,
    )


def coerce_section(section_id: str, raw: Any) -> SectionRecord | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return SectionRecord(section_id=str(section_id), text=raw)
    return record_from_document(raw, section_id)


def is_span_dict(raw: Any) -> bool:
    if not isinstance(raw, dict) or "section_id" not in raw:
        return False
    return any(key in raw for key in ("start", "end", "span_kind", "text", "quote", "source_version"))


def is_span_payload(raw: Any) -> bool:
    """True for one span, a non-empty list of spans, or the JSON/repr of those."""
    parsed = _unwrap(raw)
    if isinstance(parsed, dict):
        return is_span_dict(parsed)
    if isinstance(parsed, list) and parsed:
        return all(is_span_dict(item) for item in parsed)
    return False


def spans_from(raw: Any) -> list[dict[str, Any]]:
    """Span dicts in ``raw``. An excerpt map is not a span payload and yields nothing."""
    parsed = _unwrap(raw)
    if isinstance(parsed, dict) and is_span_dict(parsed):
        return [dict(parsed)]
    if isinstance(parsed, list):
        return [dict(item) for item in parsed if is_span_dict(item)]
    return []


def union_spans(*groups: Any) -> list[dict[str, Any]]:
    """Keep the first span for each (section_id, start, end, text)."""
    merged: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for group in groups:
        for span in spans_from(group):
            key = (span.get("section_id"), span.get("start"), span.get("end"), span.get("text"))
            if key in seen:
                continue
            seen.add(key)
            merged.append(span)
    return merged


def copy_stated_figures(raw: Any) -> list[dict[str, str]] | None:
    """Copy ``[{label, value}, ...]`` when present. Missing or empty is None.

    GraphML may store the list as JSON or a Python repr; both unwrap. Spans
    without the field stay unchanged.
    """
    payload = _unwrap(raw) if isinstance(raw, str) else raw
    if payload in (None, "", [], ()):
        return None
    if not isinstance(payload, list):
        return None
    figures: list[dict[str, str]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        if "label" not in item or "value" not in item:
            continue
        figures.append({"label": str(item["label"]), "value": str(item["value"])})
    return figures or None


def coerce_stored_quotes(raw: Any, sources: Any = None) -> Any:
    """Restore a graph attribute. Span lists stay lists. Excerpt maps are dropped."""
    del sources
    parsed = _unwrap(raw)
    if parsed in (None, "", {}, []):
        return []
    if is_span_payload(parsed):
        return spans_from(parsed)
    return []


_WS = frozenset(" \t\r\n\f\v")

QUOTE_EMPTY = "quote text is empty"
QUOTE_NOT_FOUND = (
    "quote text was not found in the section; pass the exact quote, or a longer quote if it is short"
)
QUOTE_AMBIGUOUS = (
    "quote text matches more than one place in the section; pass a longer quote that occurs once"
)


_INLINE_REF_DASHES = frozenset({"–", "-"})


def _skip_inline_reference_run(text: str, index: int) -> int:
    """Skip a glued inline reference number run (e.g. ``120`` or ``31,118–120``)."""
    cursor = index
    length = len(text)
    if cursor >= length or not text[cursor].isdigit():
        return index
    while cursor < length:
        if not text[cursor].isdigit():
            break
        while cursor < length and text[cursor].isdigit():
            cursor += 1
        if cursor < length and text[cursor] == ",":
            cursor += 1
            if cursor >= length or not text[cursor].isdigit():
                break
            continue
        if cursor < length and text[cursor] in _INLINE_REF_DASHES:
            cursor += 1
            if cursor >= length or not text[cursor].isdigit():
                break
            while cursor < length and text[cursor].isdigit():
                cursor += 1
            break
        break
    return cursor if cursor > index else index


def _skip_hyphen_break(text: str, index: int) -> int | None:
    """Index after a hyphenation-at-line-break, or None."""
    if index >= len(text) or text[index] != "-":
        return None
    cursor = index + 1
    while cursor < len(text) and text[cursor] in " \t":
        cursor += 1
    if cursor >= len(text) or text[cursor] not in "\r\n":
        return None
    if text[cursor] == "\r" and cursor + 1 < len(text) and text[cursor + 1] == "\n":
        cursor += 2
    else:
        cursor += 1
    while cursor < len(text) and text[cursor] in _WS:
        cursor += 1
    return cursor


def normalize_quote_text(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Collapse whitespace and drop hyphenation-at-line-break, with original offsets.

    Each normalized character maps to an ``(start, end)`` slice of ``text``.
    """
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    index = 0
    length = len(text)
    while index < length:
        skipped = _skip_hyphen_break(text, index)
        if skipped is not None:
            index = skipped
            continue
        if text[index] in _WS:
            start = index
            while index < length and text[index] in _WS:
                index += 1
            if chars and chars[-1] != " ":
                chars.append(" ")
                spans.append((start, index))
            continue
        ch = text[index]
        chars.append(ch)
        spans.append((index, index + 1))
        index += 1
        period_at = index - 1
        if ch == "." and (period_at == 0 or not text[period_at - 1].isdigit()):
            skipped = _skip_inline_reference_run(text, index)
            if skipped > index:
                index = skipped
    while chars and chars[0] == " ":
        chars.pop(0)
        spans.pop(0)
    while chars and chars[-1] == " ":
        chars.pop()
        spans.pop()
    return "".join(chars), spans


def find_quote_offsets(section_text: str, quote: str) -> list[tuple[int, int]]:
    """Original ``(start, end)`` matches of ``quote`` in ``section_text``.

    Matching ignores whitespace, line-break, and hyphenation-at-line-break
    differences, then maps each hit back onto the original offsets.
    """
    needle, _needle_spans = normalize_quote_text(quote)
    if not needle:
        return []
    haystack, mapping = normalize_quote_text(section_text)
    if not haystack or not mapping:
        return []
    matches: list[tuple[int, int]] = []
    start = 0
    width = len(needle)
    while True:
        at = haystack.find(needle, start)
        if at < 0:
            return matches
        orig_start = mapping[at][0]
        orig_end = mapping[at + width - 1][1]
        matches.append((orig_start, orig_end))
        start = at + 1


def quote_text_from_span(span: dict[str, Any]) -> str:
    """Quote string from a worker span. ``text`` or ``quote``; empty if missing."""
    for key in ("text", "quote"):
        value = span.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def resolve_quote_offsets(section_text: str, quote: str) -> tuple[int, int] | str:
    """One ``(start, end)`` pair, or an ``Error:`` reason without the prefix."""
    if not str(quote or "").strip() or not normalize_quote_text(quote)[0]:
        return QUOTE_EMPTY
    matches = find_quote_offsets(section_text, quote)
    if not matches:
        return QUOTE_NOT_FOUND
    if len(matches) > 1:
        return QUOTE_AMBIGUOUS
    return matches[0]


def format_span_display(span: Any) -> str:
    """Verbatim text in quotation marks. Other kinds name the source object.

    ``page_transcription`` is never wrapped in quotation marks.
    """
    if not isinstance(span, dict):
        return str(span or "")
    kind = str(span.get("span_kind") or "")
    if kind == "page_transcription":
        page = span.get("page")
        page_text = "" if page is None or page == "" else str(page)
        if page_text:
            return f"transcribed from p. {page_text}"
        return "transcribed from a page"
    if kind == "table_transcription":
        return _attribution("transcribed", "table", "Table", span.get("table_number"), span.get("page"))
    if kind == "figure_description":
        return _attribution("described", "figure", "Figure", span.get("figure_number"), span.get("page"))
    return f"\"{span.get('text') or ''}\""


def _attribution(verb: str, noun: str, title: str, label: Any, page: Any) -> str:
    name = str(label or "").strip()
    page_text = "" if page is None or page == "" else str(page)
    if name and page_text:
        return f"{verb} from {title} {name}, p. {page_text}"
    if page_text:
        return f"{verb} from a {noun}, p. {page_text}"
    if name:
        return f"{verb} from {title} {name}"
    return f"{verb} from a {noun}"


def _citation_id(meta: dict[str, Any]) -> str:
    stored = str(meta.get("source_id") or "")
    if "/" in stored:
        return stored
    file_name = str(meta.get("file_name") or "")
    version = str(meta.get("version") or meta.get("extractor_version") or "")
    index = meta.get("index")
    if file_name and version and index is not None and not isinstance(index, bool):
        return f"{file_name}/{version}/{index}"
    return stored


def _page(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _optional_label(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _unwrap(raw: Any) -> Any:
    if isinstance(raw, str):
        return _parse_literal(raw)
    return raw


def _parse_literal(text: str) -> Any:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return text
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(stripped)
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError, MemoryError):
            continue
    return text


unwrap_stored = _unwrap
