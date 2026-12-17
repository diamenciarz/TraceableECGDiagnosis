"""Shared section structure for list_sections and graph wiring hints.

One place for heading path, index neighbours, and table/box/figure markers.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from kb.quote_spans import record_from_document
from graph_building.sources import parse_source_id, section_identity

_TABLE_TITLE_RE = re.compile(r"\bTable\s+(\S+)", re.IGNORECASE)
_BOX_TITLE_RE = re.compile(r"\bBOX(?:\s+(\S+))?", re.IGNORECASE)
_FIGURE_TITLE_RE = re.compile(r"\bFigure\s+(\S+)", re.IGNORECASE)
_HEADING_SEP = " > "


@dataclass(frozen=True)
class SectionStructure:
    section_id: str
    heading_path: str
    prev_section_id: str
    next_section_id: str
    table_number: str
    figure_number: str
    is_box: bool
    file_name: str
    version: str
    index: int | None


def _document_metadata(document: Any) -> dict[str, Any]:
    raw = getattr(document, "metadata", None)
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(document, Mapping) and "metadata" not in document:
        return dict(document)
    if isinstance(document, dict):
        nested = document.get("metadata")
        if isinstance(nested, Mapping):
            return dict(nested)
    return {}


def _title_blob(meta: Mapping[str, Any], heading_path: str) -> str:
    return " ".join(part for part in (str(meta.get("title") or ""), heading_path) if part)


def _table_number(meta: Mapping[str, Any], blob: str) -> str:
    table = str(meta.get("table_number") or "").strip()
    if not table:
        match = _TABLE_TITLE_RE.search(blob)
        if match:
            table = match.group(1).rstrip(".:)")
    return table


def _figure_number(meta: Mapping[str, Any], blob: str) -> str:
    figure = str(meta.get("figure_number") or "").strip()
    if not figure:
        match = _FIGURE_TITLE_RE.search(blob)
        if match:
            figure = match.group(1).rstrip(".:)")
    return figure


def _is_box(blob: str) -> bool:
    return bool(_BOX_TITLE_RE.search(blob))


def _citation_from_meta(meta: Mapping[str, Any], *, fallback: str = "") -> str:
    citation = str(meta.get("source_id") or fallback or "").strip()
    if citation:
        return citation
    file_name = str(meta.get("file_name") or "").strip()
    version = str(meta.get("version") or meta.get("source_version") or "").strip()
    index = meta.get("index")
    if file_name and version and index is not None:
        try:
            return f"{file_name}/{version}/{int(index)}"
        except (TypeError, ValueError):
            pass
    return fallback


def _parsed_identity(section_id: str) -> tuple[str, str, str, int] | None:
    parsed = parse_source_id(section_id)
    if parsed is None:
        return None
    file_name, version, index = parsed
    identity = section_identity(section_id) or section_id
    return identity, file_name, version.upper(), int(index)


def section_structure_from_document(
    document: Any,
    ordered: Sequence[Any],
    position: int,
) -> SectionStructure | None:
    meta = _document_metadata(document)
    heading = str(meta.get("heading_path") or "").strip()
    blob = _title_blob(meta, heading)
    prev_id = ""
    if position > 0:
        prev_id = _citation_from_meta(_document_metadata(ordered[position - 1]))
    next_id = ""
    if position + 1 < len(ordered):
        next_id = _citation_from_meta(_document_metadata(ordered[position + 1]))
    section_id = _citation_from_meta(meta)
    if not section_id:
        record = record_from_document(document)
        if record is not None:
            section_id = record.section_id
    if not section_id:
        return None
    identity = section_identity(section_id) or section_id
    parsed = parse_source_id(identity)
    file_name = parsed[0] if parsed else str(meta.get("file_name") or "")
    version = parsed[1].upper() if parsed else str(meta.get("version") or meta.get("source_version") or "").upper()
    index_value: int | None
    try:
        index_value = int(meta.get("index"))
    except (TypeError, ValueError):
        index_value = parsed[2] if parsed else None
    return SectionStructure(
        section_id=identity,
        heading_path=heading,
        prev_section_id=prev_id,
        next_section_id=next_id,
        table_number=_table_number(meta, blob),
        figure_number=_figure_number(meta, blob),
        is_box=_is_box(blob),
        file_name=file_name,
        version=version,
        index=index_value,
    )


def section_structure_from_section_id(section_id: str, raw: Any = None) -> SectionStructure | None:
    record = record_from_document(raw, section_id=section_id) if raw is not None else None
    if record is not None:
        meta = {
            "title": "",
            "heading_path": str(record.section or "").strip(),
            "table_number": record.table_number or "",
            "figure_number": record.figure_number or "",
            "source_id": record.section_id,
            "index": None,
        }
        parsed = parse_source_id(record.section_id)
        if parsed:
            meta["file_name"] = parsed[0]
            meta["version"] = parsed[1]
            meta["index"] = parsed[2]
        heading = str(meta.get("heading_path") or "").strip()
        blob = _title_blob(meta, heading)
        identity = section_identity(record.section_id) or record.section_id
        file_name = parsed[0] if parsed else str(record.source_id or "")
        version = parsed[1].upper() if parsed else str(record.source_version or "").upper()
        index_value = parsed[2] if parsed else None
        return SectionStructure(
            section_id=identity,
            heading_path=heading,
            prev_section_id="",
            next_section_id="",
            table_number=_table_number(meta, blob),
            figure_number=_figure_number(meta, blob),
            is_box=_is_box(blob),
            file_name=file_name,
            version=version,
            index=index_value,
        )
    parsed_fields = _parsed_identity(section_id)
    if parsed_fields is None:
        identity = section_identity(section_id) or str(section_id or "").strip()
        if not identity:
            return None
        return SectionStructure(
            section_id=identity,
            heading_path="",
            prev_section_id="",
            next_section_id="",
            table_number="",
            figure_number="",
            is_box=False,
            file_name="",
            version="",
            index=None,
        )
    identity, file_name, version, index = parsed_fields
    return SectionStructure(
        section_id=identity,
        heading_path="",
        prev_section_id="",
        next_section_id="",
        table_number="",
        figure_number="",
        is_box=False,
        file_name=file_name,
        version=version,
        index=index,
    )


def format_list_sections_structure_suffix(structure: SectionStructure) -> str:
    """Heading path, neighbours, and table/box/figure — no section text."""
    bits: list[str] = []
    if structure.heading_path:
        bits.append(f"heading_path: {structure.heading_path}")
    if structure.prev_section_id:
        bits.append(f"prev: {structure.prev_section_id}")
    if structure.next_section_id:
        bits.append(f"next: {structure.next_section_id}")
    if structure.table_number:
        bits.append(f"table: {structure.table_number}")
    if structure.figure_number:
        bits.append(f"figure: {structure.figure_number}")
    if structure.is_box:
        bits.append("box")
    if not bits:
        return ""
    return " | " + " | ".join(bits)


def build_section_structure_index_from_documents(
    documents: Sequence[Any] | None,
) -> dict[str, SectionStructure]:
    ordered = list(documents or [])
    index: dict[str, SectionStructure] = {}
    for position, document in enumerate(ordered):
        structure = section_structure_from_document(document, ordered, position)
        if structure is None:
            continue
        index[structure.section_id] = structure
        citation = _citation_from_meta(_document_metadata(document))
        if citation:
            index[citation] = structure
    return index


def build_section_structure_index_from_ledger(ledger: dict[str, Any]) -> dict[str, SectionStructure]:
    sections = ledger.get("sections")
    if not isinstance(sections, dict):
        return {}
    index: dict[str, SectionStructure] = {}
    for section_id in sections:
        structure = section_structure_from_section_id(str(section_id), None)
        if structure is None:
            continue
        index[structure.section_id] = structure
        index[str(section_id)] = structure
    return index


def build_section_structure_index_from_lookup(lookup: Any) -> dict[str, SectionStructure]:
    if lookup is None:
        return {}
    section_ids = getattr(lookup, "section_ids", None)
    if not section_ids:
        return {}
    index: dict[str, SectionStructure] = {}
    for section_id in section_ids:
        sid = str(section_id or "").strip()
        if not sid:
            continue
        try:
            raw = lookup(sid)
        except Exception:
            raw = None
        structure = section_structure_from_section_id(sid, raw)
        if structure is None:
            continue
        index[structure.section_id] = structure
        index[sid] = structure
    return index


def parent_heading(path: str) -> str:
    text = str(path or "").strip()
    if not text:
        return ""
    if _HEADING_SEP in text:
        return text.rsplit(_HEADING_SEP, 1)[0].strip()
    return ""


def related_section_ids(section_id: str, index: dict[str, SectionStructure]) -> set[str]:
    wanted = section_identity(section_id) or str(section_id or "").strip()
    if not wanted:
        return set()
    structure = index.get(wanted) or index.get(section_id)
    related: set[str] = {wanted}
    if structure is None:
        return related
    for neighbor in (structure.prev_section_id, structure.next_section_id):
        ident = section_identity(neighbor) or str(neighbor or "").strip()
        if ident:
            related.add(ident)
    for other in index.values():
        oid = other.section_id
        if oid in related:
            continue
        if (
            structure.file_name
            and structure.version
            and other.file_name == structure.file_name
            and other.version == structure.version
            and structure.index is not None
            and other.index is not None
            and abs(int(other.index) - int(structure.index)) == 1
        ):
            related.add(oid)
        parent = parent_heading(structure.heading_path)
        other_parent = parent_heading(other.heading_path)
        if parent and parent == other_parent:
            related.add(oid)
        if structure.table_number and structure.table_number == other.table_number:
            related.add(oid)
        if structure.is_box and other.is_box and parent and parent == other_parent:
            related.add(oid)
    return related
