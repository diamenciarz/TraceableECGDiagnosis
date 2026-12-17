"""Builder quote() tool and literature verification of stored spans.

Stored-span parse/display lives in ``kb.quote_spans``. This module talks to the
literature section store (layer 2) and stays with the KB builder.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from langchain.tools import tool

from graph_building.sources import coerce_sources, is_builtin_source
from graph_building.tool_descriptions import QUOTE
from kb.quote_spans import (
    LEGACY_MAP_ERROR,
    Lookup,
    SectionRecord,
    coerce_section,
    copy_stated_figures,
    is_span_dict,
    record_from_document,
    unwrap_stored as _unwrap,
)
from literature.extractor.page_media import figure_regions, image_table_regions
from literature.sections import SPAN_KINDS, span_kinds_for_text

WINDOW_RADIUS = 24

WINDOW_CAP = 80


def record_from_corpus(section_id: str) -> SectionRecord | None:
    """Load one section by citation id. Returns None when the id is not in the corpus."""
    from graph_building.corpus import load_section_by_source_id

    document = load_section_by_source_id(section_id)
    if document is None:
        return None
    return record_from_document(document, section_id)


def run_quote(lookup: Lookup, section_id: str, start: Any, end: Any) -> str:
    """JSON span on success, or an ``Error:`` string. Never includes the whole section."""
    record = _lookup_record(lookup, section_id)
    if record is None:
        return _unknown(section_id)
    result = _resolve(record, start, end, stored=None, node="", proposal="")
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False)


def verify_quote_span(
    lookup: Lookup,
    span: Any,
    *,
    node: str = "",
    proposal: str = "",
) -> dict[str, Any] | str:
    """Check one stored span. Return the canonical span, or an actionable error."""
    parsed = _unwrap(span)
    if not isinstance(parsed, dict) or not is_span_dict(parsed):
        return _fail(node, proposal, "", None, None, LEGACY_MAP_ERROR.removeprefix("Error: "))
    section_id = str(parsed.get("section_id") or "").strip()
    record = _lookup_record(lookup, section_id)
    if record is None:
        return _fail(node, proposal, section_id, parsed.get("start"), parsed.get("end"), _unknown(section_id).removeprefix("Error: "))
    if "text" not in parsed or not isinstance(parsed.get("text"), str) or parsed.get("text") == "":
        return _fail(
            node,
            proposal,
            section_id,
            parsed.get("start"),
            parsed.get("end"),
            "stored text is missing. Allowed: cite a finding id from ask_sections; code fills the quote text.",
            length=len(record.text),
        )
    return _resolve(
        record,
        parsed.get("start"),
        parsed.get("end"),
        stored=parsed,
        node=node,
        proposal=proposal,
    )


def prepare_write_quotes(
    lookup: Lookup,
    quote: Any,
    sources: Any = None,
    *,
    node: str = "",
    proposal: str = "",
    require_any: bool = True,
) -> tuple[list[str], list[dict[str, Any]], str | None]:
    """Verify every span before a write. One failure returns an error and no spans."""
    explicit = coerce_sources(sources)
    parsed = _parse_quote_input(quote)
    if isinstance(parsed, str):
        return [], [], parsed
    resolved: list[dict[str, Any]] = []
    errors: list[str] = []
    for span in parsed:
        result = verify_quote_span(lookup, span, node=node, proposal=proposal)
        if isinstance(result, str):
            errors.append(result)
        else:
            resolved.append(result)
    if errors:
        return [], [], "\n".join(errors)
    derived = [str(span["section_id"]) for span in resolved]
    combined = _union_ids(explicit, derived)
    literature = [sid for sid in combined if not is_builtin_source(sid)]
    if require_any and not combined:
        return [], [], "Error: cite a finding id from ask_sections."
    have = {str(span["section_id"]) for span in resolved}
    missing = [sid for sid in literature if sid not in have]
    if missing:
        return [], [], (
            "Error: findings must cover each literature source. "
            f"Missing quotes for: {missing}."
        )
    return combined, resolved, None


def lookup_from_documents(documents: Sequence[Any] | None):
    """Index the documents already loaded. The corpus is opened only when an id is missing."""
    index: dict[str, SectionRecord] = {}
    for document in documents or []:
        record = record_from_document(document)
        if record is not None and record.section_id:
            index[record.section_id] = record

    def lookup(section_id: str) -> SectionRecord | None:
        found = index.get(str(section_id))
        if found is not None:
            return found
        return record_from_corpus(section_id)

    lookup.section_ids = list(index)
    return lookup


def make_quote_tool(lookup: Lookup):
    """LangChain tool. ``lookup(section_id)`` returns a section record, text, or None."""

    @tool(description=QUOTE)
    def quote(section_id: str, start: int, end: int) -> str:
        """Return the exact text of one character span in a section."""
        return run_quote(lookup, section_id, start, end)

    return quote


def _resolve(
    record: SectionRecord,
    start: Any,
    end: Any,
    *,
    stored: dict[str, Any] | None,
    node: str,
    proposal: str,
) -> dict[str, Any] | str:
    parsed_start = _parse_offset(start, "start")
    if isinstance(parsed_start, str):
        return _fail(node, proposal, record.section_id, start, end, parsed_start.removeprefix("Error: "), length=len(record.text))
    parsed_end = _parse_offset(end, "end")
    if isinstance(parsed_end, str):
        return _fail(node, proposal, record.section_id, start, end, parsed_end.removeprefix("Error: "), length=len(record.text))
    bounds = _check_bounds(record.text, parsed_start, parsed_end)
    if bounds is not None:
        return _fail(node, proposal, record.section_id, parsed_start, parsed_end, bounds, length=len(record.text), text=record.text)
    kind = _classify(record, parsed_start, parsed_end)
    if kind.startswith("Error:"):
        return _fail(
            node,
            proposal,
            record.section_id,
            parsed_start,
            parsed_end,
            kind.removeprefix("Error: "),
            length=len(record.text),
            text=record.text,
        )
    given = None if stored is None else stored.get("span_kind")
    if given not in (None, ""):
        if str(given) not in SPAN_KINDS:
            return _fail(
                node,
                proposal,
                record.section_id,
                parsed_start,
                parsed_end,
                f"span_kind {given!r} is not allowed. Allowed: {', '.join(SPAN_KINDS)}. "
                "span_kind is set from the section; cite a finding id from ask_sections.",
                length=len(record.text),
            )
        if str(given) != kind:
            return _fail(
                node,
                proposal,
                record.section_id,
                parsed_start,
                parsed_end,
                f"span_kind {given!r} does not match the section metadata ({kind}). "
                "span_kind is set from the section; cite a finding id from ask_sections. "
                f"Allowed: {kind}.",
                length=len(record.text),
            )
    slice_text = record.text[parsed_start:parsed_end]
    if stored is not None and stored.get("text") != slice_text:
        return _fail(
            node,
            proposal,
            record.section_id,
            parsed_start,
            parsed_end,
            "stored text does not equal the section slice. "
            f"Stored: {_preview(str(stored.get('text') or ''))!r}. "
            f"Span text: {_preview(slice_text)!r}. "
            "Allowed: cite a finding id from ask_sections; code fills the quote text.",
            length=len(record.text),
            text=record.text,
        )
    source_version = str(record.source_version or "").strip()
    if not source_version:
        return _fail(
            node,
            proposal,
            record.section_id,
            parsed_start,
            parsed_end,
            "section metadata has no source_version. "
            "Allowed: a section whose literature source record has a version.",
            length=len(record.text),
        )
    if stored is not None:
        given_version = str(stored.get("source_version") or "").strip()
        if given_version != source_version:
            return _fail(
                node,
                proposal,
                record.section_id,
                parsed_start,
                parsed_end,
                f"source_version {given_version!r} does not match the section metadata {source_version!r}. "
                "Allowed: the source_version on the literature source record. Cite a finding id from ask_sections.",
                length=len(record.text),
            )
    source_id = _filled_id(
        record.source_id,
        None if stored is None else stored.get("source_id"),
        fallback=_path_source(record.section_id),
        field="source_id",
    )
    if source_id.startswith("Error:"):
        return _fail(node, proposal, record.section_id, parsed_start, parsed_end, source_id.removeprefix("Error: "), length=len(record.text))
    heading = _filled_id(
        record.section,
        None if stored is None else stored.get("section"),
        fallback=record.section_id,
        field="section",
    )
    if heading.startswith("Error:"):
        return _fail(node, proposal, record.section_id, parsed_start, parsed_end, heading.removeprefix("Error: "), length=len(record.text))
    span = _public_span(
        section_id=record.section_id,
        source_id=str(source_id or ""),
        source_version=source_version,
        section=str(heading or record.section_id),
        start=parsed_start,
        end=parsed_end,
        span_kind=kind,
        text=slice_text,
        page=record.page_start,
        table_number=_region_number(record.text, parsed_start, parsed_end, "table_transcription")
        if kind == "table_transcription"
        else None,
        figure_number=_region_number(record.text, parsed_start, parsed_end, "figure_description")
        if kind == "figure_description"
        else None,
    )
    if stored is not None and stored.get("states_certainty") is True:
        span["states_certainty"] = True
    figures = copy_stated_figures(None if stored is None else stored.get("stated_figures"))
    if figures:
        span["stated_figures"] = figures
    return span


def _classify(record: SectionRecord, start: int, end: int) -> str:
    kinds = record.span_kinds
    if kinds is None:
        kinds = span_kinds_for_text(record.text, scanned=record.scanned)
    else:
        kinds = tuple(kind for kind in SPAN_KINDS if kind in set(kinds))
    if not kinds:
        return (
            "Error: this section has no quotable span kind. "
            f"Allowed: {', '.join(SPAN_KINDS)}."
        )
    if len(kinds) == 1:
        return kinds[0]
    kind = _kind_for_slice(record.text, start, end, kinds)
    if kind is None:
        return (
            "Error: this span crosses span kinds or does not lie inside one region. "
            "The slice must sit wholly inside one verbatim, page_transcription, "
            "table_transcription, or figure_description region. "
            f"This section allows: {', '.join(kinds)}."
        )
    return kind


def _kind_for_slice(text: str, start: int, end: int, kinds: tuple[str, ...]) -> str | None:
    inside: set[str] = set()
    partial = False
    for region_start, region_end, kind, _number in _vision_regions(text):
        if end <= region_start or start >= region_end:
            continue
        if start >= region_start and end <= region_end:
            inside.add(kind)
        else:
            partial = True
    if partial or len(inside) > 1:
        return None
    if len(inside) == 1:
        return next(iter(inside))
    if "verbatim" in kinds:
        return "verbatim"
    if "page_transcription" in kinds:
        return "page_transcription"
    return None


def _vision_regions(text: str) -> list[tuple[int, int, str, str | None]]:
    regions = [
        (start, end, "figure_description", number)
        for start, end, number in figure_regions(text or "")
    ]
    regions.extend(
        (start, end, "table_transcription", number)
        for start, end, number in image_table_regions(text or "")
    )
    regions.sort(key=lambda region: (region[0], region[1], region[2]))
    return regions


def _region_number(text: str, start: int, end: int, kind: str) -> str | None:
    """Number of the one region of ``kind`` that fully contains the slice.

    A region with no number, or a slice inside two regions, stores none.
    Verbatim and page transcription are not regions and store none.
    """
    if kind not in {"table_transcription", "figure_description"}:
        return None
    found: list[str | None] = []
    for region_start, region_end, region_kind, number in _vision_regions(text):
        if region_kind != kind:
            continue
        if start >= region_start and end <= region_end:
            found.append(number)
    if len(found) != 1:
        return None
    number = found[0]
    if number is None:
        return None
    token = str(number).strip()
    return token or None


def _check_bounds(text: str, start: int, end: int) -> str | None:
    if end < start:
        return (
            f"offsets are reversed: start={start} end={end}. "
            "end is exclusive and must be greater than start."
        )
    if start == end:
        return (
            f"empty span: start={start} end={end}. "
            "end is exclusive and must be greater than start."
        )
    if start < 0 or end > len(text):
        return (
            f"offsets are out of range: start={start} end={end}. "
            f"Nearby: {_window(text, start, end)!r}."
        )
    return None


def _parse_offset(value: Any, name: str) -> int | str:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return f"Error: {name} must be an integer character offset, got {value!r}."
    if isinstance(value, int):
        return value
    stripped = value.strip()
    if stripped.lstrip("-").isdigit() and stripped not in {"", "-", "+"}:
        return int(stripped)
    return f"Error: {name} must be an integer character offset, got {value!r}."


def _window(text: str, start: int, end: int) -> str:
    length = len(text)
    if length == 0:
        return ""
    focus_lo = min(max(int(start), 0), length)
    focus_hi = min(max(int(end), 0), length)
    if focus_hi < focus_lo:
        focus_lo, focus_hi = focus_hi, focus_lo
    left = max(0, focus_lo - WINDOW_RADIUS)
    right = min(length, max(focus_hi, focus_lo) + WINDOW_RADIUS)
    snippet = text[left:right]
    if len(snippet) <= WINDOW_CAP:
        return snippet
    mid = min(max((focus_lo + focus_hi) // 2, 0), length)
    half = WINDOW_CAP // 2
    left = max(0, mid - half)
    right = min(length, left + WINDOW_CAP)
    left = max(0, right - WINDOW_CAP)
    return text[left:right]


def _preview(text: str) -> str:
    if len(text) <= WINDOW_CAP:
        return text
    return text[:WINDOW_CAP] + "…"


def _unknown(section_id: str) -> str:
    shown = section_id if str(section_id).strip() else "(empty)"
    return (
        f"Error: unknown section {shown!r}. "
        "Allowed: a section_id from the section tools. "
        "Pass the section id to ask_sections."
    )


def _fail(
    node: str,
    proposal: str,
    section_id: str,
    start: Any,
    end: Any,
    reason: str,
    *,
    length: int | None = None,
    text: str | None = None,
) -> str:
    where = []
    if str(node or "").strip():
        where.append(f"node {node}")
    if str(proposal or "").strip():
        where.append(f"proposal {proposal}")
    place = "quote span"
    if where:
        place = "quote span for " + ", ".join(where)
    span = f"section_id={section_id!r} start={start!r} end={end!r}"
    extra = f" Section length is {length}." if length is not None else ""
    # ``reason`` already includes a short window when the offsets are the problem.
    _ = text
    detail = reason if reason.startswith("Error:") else f"{reason}"
    return f"Error: {place}: span {span}: {detail}{extra}"


def _filled_id(metadata: str, given: Any, *, fallback: str, field: str) -> str:
    """Use metadata when the record has it. A text-only lookup does not override the span."""
    meta = str(metadata or "").strip()
    supplied = "" if given is None else str(given).strip()
    if meta and supplied and meta != supplied:
        return (
            f"Error: {field} {supplied!r} does not match the section metadata {meta!r}. "
            "Allowed: the value from the cited finding. Cite a finding id from ask_sections."
        )
    if meta:
        return meta
    return supplied or str(fallback or "").strip()


def _public_span(
    *,
    section_id: str,
    source_id: str,
    source_version: str,
    section: str,
    start: int,
    end: int,
    span_kind: str,
    text: str,
    page: int | None,
    table_number: str | None,
    figure_number: str | None,
) -> dict[str, Any]:
    span: dict[str, Any] = {
        "section_id": section_id,
        "source_id": source_id,
        "source_version": source_version,
        "section": section,
        "start": start,
        "end": end,
        "span_kind": span_kind,
        "text": text,
    }
    if page is not None:
        span["page"] = page
    if table_number:
        span["table_number"] = table_number
    if figure_number:
        span["figure_number"] = figure_number
    return span


def _parse_quote_input(raw: Any) -> list[dict[str, Any]] | str:
    parsed = _unwrap(raw)
    if parsed is None or parsed == "" or parsed == {} or parsed == []:
        return []
    if isinstance(parsed, dict):
        if is_span_dict(parsed):
            return [parsed]
        return LEGACY_MAP_ERROR
    if isinstance(parsed, list):
        if all(is_span_dict(item) for item in parsed):
            return [dict(item) for item in parsed]
        return LEGACY_MAP_ERROR
    return LEGACY_MAP_ERROR


def _lookup_record(lookup: Lookup, section_id: str) -> SectionRecord | None:
    if lookup is None or not str(section_id or "").strip():
        return None
    try:
        raw = lookup(str(section_id))
    except Exception:
        return None
    return coerce_section(str(section_id), raw)


def _union_ids(left: list[str], right: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for source_id in list(left) + list(right):
        if source_id in seen:
            continue
        seen.add(source_id)
        out.append(source_id)
    return out


def _path_source(section_id: str) -> str:
    parts = str(section_id).split("/")
    return parts[0] if parts and parts[0] else str(section_id)
