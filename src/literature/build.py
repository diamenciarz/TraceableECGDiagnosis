from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterable

from ecgpipeline.atomic_io import replace_file
from literature.docx_split import parse_page_marker as default_parse_page_marker
from literature.extractor.docx_io import stamp_section_metadata
from literature.sections import assign_page_ranges, source_last_page, span_kinds_for_text
from ecgpipeline.atomic_io import write_path_atomic

ProgressCallback = Callable[[str], None]


def build_hierarchy(
    interface: ModuleType,
    lines: Iterable[str],
    on_line: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Build a heading tree using the package interface's format rules."""
    book: dict[str, Any] = {
        "title": str(interface.BOOK_TITLE),
        "level": 0,
        "start_page": 1,
        "children": [],
        "raw_content_lines": [],
    }
    stack = [book]
    current_page = 1

    for raw_line in lines:
        if on_line is not None:
            on_line(raw_line)

        stripped = raw_line.strip()
        if not stripped:
            continue

        page_mark = default_parse_page_marker(raw_line)
        if page_mark is None:
            parse_mark = getattr(interface, "parse_page_marker", None)
            if callable(parse_mark):
                page_mark = parse_mark(raw_line)
        if page_mark is not None:
            current_page = int(page_mark)
            continue
        if interface.is_page_break(raw_line):
            current_page += 1
            continue

        heading = interface.parse_heading(stripped)
        if heading is not None:
            level, title = heading
            while len(stack) > 1 and stack[-1].get("level", 0) >= level:
                stack.pop()
            node: dict[str, Any] = {
                "level": level,
                "title": title,
                "start_page": current_page,
                "children": [],
                "raw_content_lines": [],
            }
            stack[-1]["children"].append(node)
            stack.append(node)
            continue

        stack[-1]["raw_content_lines"].append(raw_line)

    def merge_node(node: dict[str, Any]) -> None:
        node["content"] = interface.merge_content_lines(node.pop("raw_content_lines", []))
        for child in node.get("children", []):
            merge_node(child)

    merge_node(book)
    return book


def _walk_sections(
    book: dict[str, Any],
    include_empty: bool,
) -> list[tuple[dict[str, Any], list[str], bool]]:
    collected: list[tuple[dict[str, Any], list[str], bool]] = []

    def traverse(node: dict[str, Any], path: list[str]) -> None:
        current_path = path + [node["title"]]
        has_content = bool(str(node.get("content", "")).strip())
        if node["level"] > 0 and (include_empty or has_content):
            collected.append((node, current_path, has_content))
        for child in node.get("children", []):
            traverse(child, current_path)

    traverse(book, [])
    return collected


def _section_page_spans(
    book: dict[str, Any],
    *,
    last_page: int | None = None,
) -> dict[int, tuple[int, int]]:
    """Inclusive page span of every heading section, including empty ones.

    The span is the one ``assign_page_ranges`` will later show for
    ``book_documents.jsonl``: from this section's start page through the next
    heading's start page. The last plain section ends on ``last_page`` when
    that page count is known, and on its start page when it is not. The end
    is never before the start. Both record lists use this walk so an empty
    heading still bounds its neighbors.
    """
    walked = _walk_sections(book, include_empty=True)
    metas = [{"start_page": node.get("start_page")} for node, _path, _has in walked]
    assign_page_ranges(metas, last_page=last_page)
    spans: dict[int, tuple[int, int]] = {}
    for (node, _path, _has), meta in zip(walked, metas):
        start = meta.get("page_start")
        end = meta.get("page_end")
        if isinstance(start, bool) or not isinstance(start, int):
            continue
        if isinstance(end, bool) or not isinstance(end, int):
            end = start
        spans[id(node)] = (start, end)
    return spans


def _to_record(
    index: int,
    node: dict[str, Any],
    path: list[str],
    has_content: bool,
    *,
    pages: tuple[int, int] | None = None,
    page_objects_path: Path | None = None,
) -> dict[str, Any]:
    level = int(node["level"])
    content = str(node.get("content", "") or "")
    metadata: dict[str, Any] = {
        "index": index,
        "heading_level": level,
        "title": node["title"],
        "start_page": node["start_page"],
        "heading_path": " > ".join(path[1:]),
        "chunk_type": f"level_{level}",
        "has_content": has_content,
    }
    stamp_section_metadata(metadata, content, pages=pages, page_objects_path=page_objects_path)
    metadata["span_kinds"] = list(span_kinds_for_text(content, scanned=False))
    return {
        "metadata": metadata,
        "page_content": content,
    }


def build_document_records(
    book: dict[str, Any],
    include_empty: bool,
    *,
    page_objects_path: Path | None = None,
    last_page: int | None = None,
) -> list[dict[str, Any]]:
    """Flatten the heading tree into documents.jsonl / book_documents.jsonl records.

    ``page_objects_path`` is the ``page_objects.json`` written next to
    ``raw_source.docx``. A missing file leaves header-only numbers.
    ``last_page`` is the source's last page. When omitted and a sidecar path
    is given, it is read from that file's directory.
    """
    if last_page is None and page_objects_path is not None:
        last_page = source_last_page(Path(page_objects_path).parent)
    spans = _section_page_spans(book, last_page=last_page) if page_objects_path is not None else {}
    records = []
    for index, (node, path, has_content) in enumerate(_walk_sections(book, include_empty)):
        records.append(
            _to_record(
                index,
                node,
                path,
                has_content,
                pages=spans.get(id(node)),
                page_objects_path=page_objects_path,
            )
        )
    return records


def stamp_book_indexes(book: dict[str, Any]) -> None:
    """Write book_documents indexes onto the hierarchy tree (root stays unindexed)."""
    for index, (node, _path, _has_content) in enumerate(_walk_sections(book, include_empty=True)):
        node["index"] = index


def build_section_index(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"index": record["metadata"]["index"], "title": record["metadata"]["title"]}
        for record in records
        if "index" in record.get("metadata", {}) and "title" in record.get("metadata", {})
    ]


def save_generated_documents(
    output_dir: Path,
    book: dict[str, Any],
    documents: list[dict[str, Any]],
    book_documents: list[dict[str, Any]],
    on_file: ProgressCallback | None = None,
) -> dict[str, Path]:
    """Write the five generated_documents formats used by other repositories."""
    output_dir.mkdir(parents=True, exist_ok=True)
    section_index = build_section_index(documents)
    book_section_index = build_section_index(book_documents)
    written: dict[str, Path] = {}

    def emit(name: str) -> Path:
        path = output_dir / name
        if on_file is not None:
            on_file(name)
        return path

    def replace_written(path: Path, write) -> None:
        write_path_atomic(path, write)

    hierarchy_path = emit("hierarchy.json")

    def write_hierarchy(tmp: Path) -> None:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(book, handle, indent=2, ensure_ascii=False)

    replace_written(hierarchy_path, write_hierarchy)
    written["hierarchy.json"] = hierarchy_path

    for filename, records in (
        ("documents.jsonl", documents),
        ("book_documents.jsonl", book_documents),
    ):
        path = emit(filename)

        def write_jsonl(tmp: Path, rows=records) -> None:
            with tmp.open("w", encoding="utf-8") as handle:
                for record in rows:
                    json.dump(record, handle, ensure_ascii=False)
                    handle.write("\n")

        replace_written(path, write_jsonl)
        written[filename] = path

    for filename, index_rows in (
        ("section_index.txt", section_index),
        ("book_section_index.txt", book_section_index),
    ):
        path = emit(filename)

        def write_index(tmp: Path, rows=index_rows) -> None:
            with tmp.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(f"{row['title']} {row['index']}\n")

        replace_written(path, write_index)
        written[filename] = path

    return written
