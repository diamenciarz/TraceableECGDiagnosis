"""Read/write/edit source.docx as numbered paragraphs with page markers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docx import Document

from literature.docx_split import is_page_break, parse_page_marker
from literature.extractor.page_media import (
    layout_table_numbers,
    read_page_objects,
    stamp_object_numbers,
)


RAW_SOURCE_DOCX = Path("raw_source.docx")


def stamp_section_metadata(
    metadata: dict[str, Any],
    text: str,
    *,
    pages: tuple[int, int] | None = None,
    page_objects_path: Path | None = None,
) -> None:
    """Write ``table_number`` and ``figure_number`` from extractor headers.

    The numbers are the header slot on an image table or a figure line. When
    ``pages`` is set and ``page_objects_path`` names a sidecar, layout tables
    on that inclusive span join the image-table numbers. Prose such as
    "Table 2" is not read. A missing sidecar leaves the header-only rule. A
    missing or disagreeing number is stored as None.
    """
    layout_tables = None
    if pages is not None and page_objects_path is not None:
        loaded = read_page_objects(page_objects_path)
        if loaded is not None:
            layout_tables = layout_table_numbers(loaded, pages[0], pages[1])
    stamp_object_numbers(metadata, text or "", layout_tables=layout_tables)


def paragraphs(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [para.text for para in Document(str(path)).paragraphs]


def _write_paragraphs(path: Path, lines: list[str]) -> None:
    document = Document()
    if not lines:
        document.add_paragraph("")
    for line in lines:
        document.add_paragraph(line)
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(path))


def format_lines(lines: list[str], start: int = 1, end: int | None = None) -> str:
    last = len(lines) if end is None else min(end, len(lines))
    first = max(1, start)
    numbered = [f"{index}|{lines[index - 1]}" for index in range(first, last + 1)]
    return "\n".join(numbered) if numbered else "(empty document)"


def page_spans(lines: list[str]) -> list[tuple[int, int, int]]:
    """List (page_number, start_line, end_line) 1-based inclusive."""
    page = 1
    start = 1
    spans: list[tuple[int, int, int]] = []
    for index, line in enumerate(lines, start=1):
        marked = parse_page_marker(line)
        if marked is not None or is_page_break(line):
            if index > start:
                spans.append((page, start, index - 1))
            page = marked if marked is not None else page + 1
            start = index + 1
    if start <= len(lines):
        spans.append((page, start, len(lines)))
    elif not spans:
        spans.append((1, 1, max(1, len(lines))))
    return spans


def lines_for_pages(lines: list[str], start_page: int, end_page: int) -> tuple[int, int]:
    spans = page_spans(lines)
    selected = [span for span in spans if start_page <= span[0] <= end_page]
    if not selected:
        return 1, len(lines)
    return selected[0][1], selected[-1][2]


def read_docx(
    path: Path,
    *,
    start_line: int | None = None,
    end_line: int | None = None,
    start_page: int | None = None,
    end_page: int | None = None,
) -> str:
    lines = paragraphs(path)
    if start_page is not None or end_page is not None:
        first, last = lines_for_pages(lines, start_page or 1, end_page or start_page or 1)
        return format_lines(lines, first, last)
    return format_lines(lines, start_line or 1, end_line)


def write_docx(path: Path, text: str, *, append: bool = False) -> str:
    incoming = text.splitlines()
    if append and path.is_file():
        incoming = paragraphs(path) + incoming
    _write_paragraphs(path, incoming)
    return f"Wrote {len(incoming)} paragraphs to {path.name}."


def edit_docx(
    path: Path,
    new_text: str,
    *,
    start_line: int | None = None,
    end_line: int | None = None,
    start_page: int | None = None,
    end_page: int | None = None,
) -> str:
    lines = paragraphs(path)
    if start_page is not None or end_page is not None:
        first, last = lines_for_pages(lines, start_page or 1, end_page or start_page or 1)
    else:
        first = max(1, start_line or 1)
        last = min(len(lines), end_line or first)
    replacement = new_text.splitlines()
    next_lines = lines[: first - 1] + replacement + lines[last:]
    _write_paragraphs(path, next_lines)
    return f"Replaced lines {first}-{last} with {len(replacement)} paragraph(s)."


def read_docx_plain_text(path: Path) -> str:
    return "\n".join(paragraphs(path))


def resolve_raw_source_path(version_dir: Path) -> Path:
    return version_dir / RAW_SOURCE_DOCX


def raw_source_has_text(path: Path) -> bool:
    """True when the dump has body text, not only blank lines or PAGE markers."""
    if not path.is_file():
        return False
    for line in paragraphs(path):
        if parse_page_marker(line) is not None or is_page_break(line):
            continue
        if line.strip():
            return True
    return False


def raw_source_page_count(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(str(path))
    lines = paragraphs(path)
    if not lines:
        return 0
    return max(span[0] for span in page_spans(lines))


def read_raw_source_pages(path: Path, start: int, end: int) -> str:
    """Return marked page slices from raw_source.docx (1-based inclusive)."""
    if not path.is_file():
        raise FileNotFoundError(str(path))
    lines = paragraphs(path)
    chunks: list[str] = []
    start = max(1, int(start))
    end = max(start, int(end))
    for page, first, last in page_spans(lines):
        if page < start or page > end:
            continue
        chunks.append(f"===== PAGE {page} =====")
        chunks.extend(lines[first - 1 : last])
    return "\n".join(chunks)
