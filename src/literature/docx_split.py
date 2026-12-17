"""Shared heading / page-break / list rules for literature .docx files."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document

SOURCE_DOCX = Path("source.docx")
ORIGINAL_PDF = Path("original.pdf")
ORIGINAL_TXT = Path("original.txt")

_PAGE_MARK_RE = re.compile(r"^=====\s*PAGE\s+(\d+)\s*=====\s*$", re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,6})\s*(.+)$")
_NUMBERED_ITEM_RE = re.compile(r"^\d+\.")
_ARTICLE_RE = re.compile(r"^\\article\{\d+\}")


def load_docx_lines(version_dir: Path) -> list[str]:
    source_path = Path(version_dir) / SOURCE_DOCX
    if not source_path.is_file():
        raise FileNotFoundError(f"source.docx not found: {source_path}")
    return [paragraph.text for paragraph in Document(str(source_path)).paragraphs]


def parse_page_marker(line: str) -> int | None:
    """Return the 1-based PDF page from `===== PAGE n =====`, else None."""
    match = _PAGE_MARK_RE.match(line.strip())
    if match:
        return int(match.group(1))
    return None


def is_page_break(line: str) -> bool:
    return parse_page_marker(line) is not None


def parse_heading(line: str) -> tuple[int, str] | None:
    match = _HEADING_RE.match(line)
    if not match:
        return None
    return len(match.group(1)), match.group(2).strip()


def merge_content_lines(raw_lines: list[str]) -> str:
    non_empty = [line for line in raw_lines if line.strip()]
    if not non_empty:
        return ""

    content = non_empty[0].strip()
    for line in non_empty[1:]:
        stripped = line.strip()
        if (
            stripped.startswith("-")
            or _NUMBERED_ITEM_RE.match(stripped)
            or _ARTICLE_RE.match(stripped)
        ):
            content += "\n" + stripped
        else:
            content += " " + stripped
    return content.strip()


def write_interface_py(version_dir: Path, book_title: str) -> Path:
    """Write a thin interface.py that uses this module."""
    title = book_title.replace("\\", "\\\\").replace('"', '\\"')
    path = Path(version_dir) / "interface.py"
    path.write_text(
        "from __future__ import annotations\n"
        "from pathlib import Path\n\n"
        "from literature.docx_split import (\n"
        "    is_page_break,\n"
        "    load_docx_lines,\n"
        "    merge_content_lines,\n"
        "    parse_heading,\n"
        "    parse_page_marker,\n"
        ")\n\n"
        f'BOOK_TITLE = "{title}"\n\n\n'
        "def load_lines(version_dir: Path) -> list[str]:\n"
        "    return load_docx_lines(version_dir)\n",
        encoding="utf-8",
    )
    return path
