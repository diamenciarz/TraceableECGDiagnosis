"""Deterministic Markdown → literature package converter.

For sources that arrive as Markdown (for example a web article converted to
``.md``) instead of a PDF/DOCX that needs the LLM extractor. The output is the
same ``generated_documents/Vn`` layout the builder and ``book_data`` read:
``documents.jsonl``, ``book_documents.jsonl``, ``section_index.txt``,
``book_section_index.txt``, ``hierarchy.json`` and ``interface.py``.

Rules (no model involved, same input → same output):

- ATX headings (``#`` … ``######`` followed by a space) become the hierarchy,
  ``#`` count = heading level. Headings inside fenced code blocks are text.
- Pipe-table rows, list items and block quotes stay as text, one per line.
- Lines of one paragraph are joined with a space; blocks are separated by a
  blank line.
- Standalone thematic breaks (``---``, ``***``, ``___``) are dropped.
- There are no pages, so every section has ``start_page`` 1 unless the file
  contains ``===== PAGE n =====`` markers.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

SOURCE_MD = Path("source.md")
ORIGINAL_MD = Path("original.md")

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*(?:[ \t]#+[ \t]*)?$")
_FENCE_RE = re.compile(r"^(```|~~~)")
_THEMATIC_BREAK_RE = re.compile(r"^(?:-[ \t]*){3,}$|^(?:\*[ \t]*){3,}$|^(?:_[ \t]*){3,}$")
_LIST_ITEM_RE = re.compile(r"^(?:[-*+][ \t]+|\d+[.)][ \t]+)")
_PAGE_MARK_RE = re.compile(r"^=====\s*PAGE\s+(\d+)\s*=====\s*$", re.IGNORECASE)


def _kind(line: str) -> str:
    if line.startswith("|"):
        return "table"
    if line.startswith(">"):
        return "quote"
    if _LIST_ITEM_RE.match(line):
        return "list"
    return "text"


def markdown_to_lines(text: str) -> list[str]:
    """Split Markdown into heading lines and content blocks.

    Each returned item is either a heading (``## Title``), a page marker, or a
    content block. Content blocks never start with ``#`` followed by a space,
    so a ``#`` that is text (inside a fence) cannot become a heading.
    """
    items: list[str] = []
    block: list[str] = []
    block_kind = ""
    in_fence = False
    fence_lines: list[str] = []

    def flush() -> None:
        nonlocal block, block_kind
        if block:
            if block_kind == "text":
                items.append(" ".join(block))
            else:
                items.append("\n".join(block))
        block = []
        block_kind = ""

    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()

        if in_fence:
            fence_lines.append(line)
            if _FENCE_RE.match(stripped):
                in_fence = False
                # One block; parse_heading rejects multi-line items.
                items.append("\n".join(fence_lines))
                fence_lines = []
            continue
        if _FENCE_RE.match(stripped):
            flush()
            in_fence = True
            fence_lines = [line]
            continue

        if not stripped:
            flush()
            continue
        if _PAGE_MARK_RE.match(stripped):
            flush()
            items.append(stripped)
            continue
        if _HEADING_RE.match(stripped):
            flush()
            items.append(stripped)
            continue
        if _THEMATIC_BREAK_RE.match(stripped):
            flush()
            continue

        kind = _kind(stripped)
        if kind == "text" and block_kind == "list" and raw[:1] in (" ", "\t"):
            # Indented continuation of a list item.
            block[-1] = f"{block[-1]} {stripped}"
            continue
        if kind != block_kind:
            flush()
            block_kind = kind
        block.append(stripped)
    if in_fence and fence_lines:
        items.append("\n".join(fence_lines))
    flush()
    return items


def load_markdown_lines(version_dir: Path) -> list[str]:
    source_path = Path(version_dir) / SOURCE_MD
    if not source_path.is_file():
        raise FileNotFoundError(f"source.md not found: {source_path}")
    return markdown_to_lines(source_path.read_text(encoding="utf-8"))


def parse_page_marker(line: str) -> int | None:
    match = _PAGE_MARK_RE.match(line.strip())
    return int(match.group(1)) if match else None


def is_page_break(line: str) -> bool:
    return parse_page_marker(line) is not None


def parse_heading(line: str) -> tuple[int, str] | None:
    if "\n" in line:
        return None
    match = _HEADING_RE.match(line.strip())
    if not match:
        return None
    return len(match.group(1)), match.group(2).strip()


def merge_content_lines(raw_lines: list[str]) -> str:
    """Join content blocks of one section, separated by a blank line."""
    blocks = [line.strip("\n") for line in raw_lines if line.strip()]
    return "\n\n".join(block.strip() if "\n" not in block else block for block in blocks).strip()


def first_heading_title(text: str) -> str | None:
    for item in markdown_to_lines(text):
        heading = parse_heading(item)
        if heading is not None:
            return heading[1]
    return None


def write_markdown_interface_py(version_dir: Path, book_title: str) -> Path:
    title = book_title.replace("\\", "\\\\").replace('"', '\\"')
    path = Path(version_dir) / "interface.py"
    path.write_text(
        "from __future__ import annotations\n\n"
        "from pathlib import Path\n\n"
        "from literature.markdown_split import (\n"
        "    is_page_break,\n"
        "    load_markdown_lines,\n"
        "    merge_content_lines,\n"
        "    parse_heading,\n"
        "    parse_page_marker,\n"
        ")\n\n"
        f'BOOK_TITLE = "{title}"\n\n\n'
        "def load_lines(version_dir: Path) -> list[str]:\n"
        "    return load_markdown_lines(version_dir)\n",
        encoding="utf-8",
    )
    return path


def convert_markdown_source(
    markdown_path: Path,
    package_dir: Path,
    book_title: str | None = None,
):
    """Create ``package_dir`` from a Markdown file and build a new ``Vn``.

    Copies the file to ``original.md`` and ``generated_documents/Vn/source.md``,
    writes ``interface.py`` and then runs the normal ``build_version``.
    """
    from literature.packages import next_version_dir
    from literature.pipeline import build_version

    markdown_path = Path(markdown_path)
    package_dir = Path(package_dir)
    text = markdown_path.read_text(encoding="utf-8")
    title = book_title or first_heading_title(text) or package_dir.name
    package_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(markdown_path, package_dir / ORIGINAL_MD)
    version_dir = next_version_dir(package_dir)
    shutil.copyfile(markdown_path, version_dir / SOURCE_MD)
    write_markdown_interface_py(version_dir, title)
    return build_version(version_dir)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Convert a Markdown source into a literature package.")
    parser.add_argument("markdown", type=Path)
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("--title", default=None)
    args = parser.parse_args(argv)
    result = convert_markdown_source(args.markdown, args.package_dir, args.title)
    print(f"{result.package}/{result.version}: {result.n_book_documents} sections → {result.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
