"""Section loader. Source fields are joined from ``source.json``, not copied onto each row."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ecgpipeline.jsonl import read_jsonl_dicts
from literature.extractor.page_media import (
    FIGURE_OPEN,
    FIGURE_RE,
    figure_regions,
    image_table_regions,
    line_has_image_table,
)
from literature.packages import (
    GENERATED_DIRNAME,
    load_preferred_versions,
    pick_preferred_version,
    version_dirs,
)
from literature.source_metadata import SourceMetadata, load_source_metadata

SPAN_KINDS = ("verbatim", "page_transcription", "table_transcription", "figure_description")
BOOK_DOCUMENTS_FILENAME = "book_documents.jsonl"
SCANNED_SECTIONS_FILENAME = "scanned_sections.jsonl"

# Scanned-page sections use this offset so their indexes do not collide with
# heading sections. Own choice: heading indexes in this corpus stay far below it.
SCANNED_SECTION_INDEX_BASE = 1_000_000


@dataclass(frozen=True)
class SectionView:
    """One section as the builder and later checkers should see it.

    ``citation_id`` is the existing ``file/version/index`` address.
    ``source_id`` and ``source_version`` come from the package ``source.json``.
    """

    citation_id: str
    index: int
    title: str
    heading_path: str
    page_start: int | None
    page_end: int | None
    span_kinds: tuple[str, ...]
    page_content: str
    file_name: str
    extractor_version: str
    source_id: str
    source_version: str | None
    year: int | None
    document_type: str | None
    scanned: bool = False
    table_number: str | None = None
    figure_number: str | None = None

    def as_metadata(self) -> dict[str, Any]:
        return {
            "source_id": self.citation_id,
            "literature_source_id": self.source_id,
            "source_version": self.source_version,
            "year": self.year,
            "document_type": self.document_type,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "heading_path": self.heading_path,
            "span_kinds": list(self.span_kinds),
            "table_number": self.table_number,
            "figure_number": self.figure_number,
            "index": self.index,
            "title": self.title,
            "file_name": self.file_name,
            "version": self.extractor_version,
            "scanned": self.scanned,
        }


def _page(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _object_number(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _without_vision_blocks(text: str) -> str:
    """Drop figure descriptions and vision table blocks. Layout text stays."""
    cleaned = FIGURE_RE.sub(" ", text)
    kept: list[str] = []
    in_table = False
    for line in cleaned.splitlines():
        if line_has_image_table(line):
            in_table = True
            continue
        if in_table:
            stripped = line.strip()
            if not stripped:
                in_table = False
                continue
            if stripped.startswith("-"):
                continue
            if stripped.startswith(FIGURE_OPEN):
                in_table = False
                continue
            in_table = False
        kept.append(line)
    return "\n".join(kept)


def span_kinds_for_text(text: str, *, scanned: bool = False) -> tuple[str, ...]:
    """Which quote span kinds this body can support.

    ``table_transcription`` and ``figure_description`` follow the vision-model
    markers. PDF-layout tables stay ``verbatim``: their wording is the text
    layer. A scanned page has no text layer. Plain text on that page is
    ``page_transcription`` and is never ``verbatim``.
    """
    raw = text or ""
    present: set[str] = set()
    if image_table_regions(raw):
        present.add("table_transcription")
    if figure_regions(raw):
        present.add("figure_description")
    if _without_vision_blocks(raw).strip():
        present.add("page_transcription" if scanned else "verbatim")
    return tuple(kind for kind in SPAN_KINDS if kind in present)


def package_dir_from_version(version_dir: Path) -> Path | None:
    version_dir = Path(version_dir)
    generated = version_dir.parent
    if generated.name != GENERATED_DIRNAME:
        return None
    return generated.parent


def resolve_version_dir(package_dir: Path, version: str | None = None) -> Path:
    """Preferred extractor edition, else the highest ``Vn`` that has sections."""
    package_dir = Path(package_dir)
    generated = package_dir / GENERATED_DIRNAME
    if version:
        path = generated / version
        if not (path / BOOK_DOCUMENTS_FILENAME).is_file():
            raise FileNotFoundError(f"No {BOOK_DOCUMENTS_FILENAME} in {path}")
        return path
    names = [
        item.name
        for item in version_dirs(package_dir)
        if (item / BOOK_DOCUMENTS_FILENAME).is_file()
    ]
    if not names:
        raise FileNotFoundError(f"No extracted sections in {package_dir}")
    chosen = pick_preferred_version(package_dir.name, names, load_preferred_versions())
    return generated / chosen


def _positive_page(value: Any) -> int | None:
    page = _page(value)
    if page is None or page < 1:
        return None
    return page


def _page_objects_last_page(path: Path) -> int | None:
    """Highest 1-based ``page`` in ``page_objects.json``, or None.

    A missing file, a non-list, or a list with no page number does not give
    a count. The sidecar lists one object per source page, so the highest
    page number is the source's last page.
    """
    from literature.extractor.page_media import read_page_objects

    try:
        rows = read_page_objects(path)
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    if not rows:
        return None
    pages = [_positive_page(row.get("page")) for row in rows]
    counted = [page for page in pages if page is not None]
    if not counted:
        return None
    return max(counted)


def source_last_page(version_dir: Path | None) -> int | None:
    """Last 1-based page of this edition, or None when the count is unknown.

    ``page_objects.json`` in the version directory wins when it lists a page
    number. Otherwise the original PDF's page count, then ``raw_source.docx``.
    """
    if version_dir is None:
        return None
    version_dir = Path(version_dir)
    counted = _page_objects_last_page(version_dir / "page_objects.json")
    if counted is not None:
        return counted

    package = package_dir_from_version(version_dir)
    if package is not None:
        from literature.packages import original_file

        original = original_file(package)
        if original is not None and original.suffix.lower() == ".pdf":
            from literature.extractor.pdf import page_count

            try:
                counted = _positive_page(page_count(original))
            except Exception:
                # A PDF that cannot be opened does not give a page count.
                counted = None
            if counted is not None:
                return counted

    from literature.extractor.docx_io import raw_source_page_count, resolve_raw_source_path

    raw = resolve_raw_source_path(version_dir)
    if not raw.is_file():
        return None
    try:
        return _positive_page(raw_source_page_count(raw))
    except Exception:
        # An unreadable dump does not give a page count.
        return None


def assign_page_ranges(
    metas: Sequence[dict[str, Any]],
    *,
    last_page: int | None = None,
) -> None:
    """Set ``page_start`` / ``page_end`` on each metadata dict.

    A heading section runs from its ``start_page`` through the next heading's
    page, because lines above that heading still belong to this section.
    The last plain section ends on ``last_page`` when that page is known and
    not before the section start. ``book_documents.jsonl`` does not store a
    closing page, so an unknown count leaves the last plain section on its
    start page. Scanned pages keep the ``end_page`` written at ingest.
    """
    known_last = _positive_page(last_page)
    plain = [meta for meta in metas if not meta.get("scanned")]
    for index, meta in enumerate(plain):
        start = _page(meta.get("start_page"))
        explicit = _page(meta.get("end_page"))
        if explicit is not None:
            end = explicit
        elif start is None:
            end = None
        elif index + 1 < len(plain):
            nxt = _page(plain[index + 1].get("start_page"))
            end = nxt if nxt is not None and nxt > start else start
        elif known_last is not None and start is not None and known_last >= start:
            end = known_last
        else:
            end = start
        meta["page_start"] = start
        meta["page_end"] = end
    for meta in metas:
        if not meta.get("scanned"):
            continue
        start = _page(meta.get("start_page"))
        end = _page(meta.get("end_page"))
        meta["page_start"] = start
        meta["page_end"] = start if end is None else end


def _version_dir_for_metadata(
    package_dir: Path | None,
    extractor_version: str,
    version_dir: Path | None,
) -> Path | None:
    if version_dir is not None:
        return Path(version_dir)
    if package_dir is None or not extractor_version:
        return None
    candidate = Path(package_dir) / GENERATED_DIRNAME / extractor_version
    if candidate.is_dir():
        return candidate
    return None


def attach_document_metadata(
    documents: Sequence[Any],
    *,
    package_dir: Path | None,
    file_name: str,
    extractor_version: str,
    version_dir: Path | None = None,
) -> None:
    """Join source metadata onto in-memory section documents. Does not write."""
    source = load_source_metadata(package_dir) if package_dir is not None else None
    metas = [document.metadata for document in documents]
    resolved_version = _version_dir_for_metadata(package_dir, extractor_version, version_dir)
    assign_page_ranges(metas, last_page=source_last_page(resolved_version))
    for document in documents:
        meta = document.metadata
        scanned = bool(meta.get("scanned"))
        meta["span_kinds"] = list(
            span_kinds_for_text(str(getattr(document, "page_content", "") or ""), scanned=scanned)
        )
        meta["year"] = None if source is None else source.year
        meta["document_type"] = None if source is None else source.document_type
        meta["source_version"] = None if source is None else source.version
        meta["literature_source_id"] = file_name if source is None else source.source_id
        meta.setdefault("file_name", file_name)
        meta.setdefault("version", extractor_version)


def _view_from_record(
    record: dict[str, Any],
    *,
    file_name: str,
    extractor_version: str,
    source: SourceMetadata | None,
    last_page: int | None = None,
) -> SectionView:
    meta = dict(record.get("metadata") or {})
    index = int(meta.get("index") or 0)
    scanned = bool(meta.get("scanned"))
    content = str(record.get("page_content") or "")
    start = _page(meta.get("page_start"))
    if start is None:
        start = _page(meta.get("start_page"))
    end = _page(meta.get("page_end"))
    if end is None:
        if scanned:
            end = _page(meta.get("end_page"))
        else:
            known = _positive_page(last_page)
            end = known if known is not None and start is not None and known >= start else start
    citation = f"{file_name}/{extractor_version}/{index}"
    source_id = file_name if source is None else source.source_id
    return SectionView(
        citation_id=citation,
        index=index,
        title=str(meta.get("title") or ""),
        heading_path=str(meta.get("heading_path") or ""),
        page_start=start,
        page_end=end,
        span_kinds=span_kinds_for_text(content, scanned=scanned),
        page_content=content,
        file_name=file_name,
        extractor_version=extractor_version,
        source_id=source_id,
        source_version=None if source is None else source.version,
        year=None if source is None else source.year,
        document_type=None if source is None else source.document_type,
        scanned=scanned,
        table_number=_object_number(meta.get("table_number")),
        figure_number=_object_number(meta.get("figure_number")),
    )


def load_sections(package_dir: Path, version: str | None = None) -> list[SectionView]:
    """Sections for one package edition, with source fields joined in.

    Reads ``book_documents.jsonl`` and, when present, ``scanned_sections.jsonl``.
    Year, document type, source id, and source version are not stored on those rows.
    """
    package_dir = Path(package_dir)
    version_dir = resolve_version_dir(package_dir, version)
    source = load_source_metadata(package_dir)
    file_name = package_dir.name
    extractor_version = version_dir.name
    records = read_jsonl_dicts(version_dir / BOOK_DOCUMENTS_FILENAME)
    records.extend(read_jsonl_dicts(version_dir / SCANNED_SECTIONS_FILENAME))
    metas = [dict(record.get("metadata") or {}) for record in records]
    for record, meta in zip(records, metas):
        record["metadata"] = meta
    last_page = source_last_page(version_dir)
    assign_page_ranges(metas, last_page=last_page)
    return [
        _view_from_record(
            record,
            file_name=file_name,
            extractor_version=extractor_version,
            source=source,
            last_page=last_page,
        )
        for record in records
    ]
