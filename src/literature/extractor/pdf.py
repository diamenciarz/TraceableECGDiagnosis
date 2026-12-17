"""Read original PDF/text for the extractor agent."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path


def page_count(path: Path) -> int:
    if path.suffix.lower() in {".txt", ".md"}:
        return 1
    try:
        import pdfplumber
    except ImportError:
        return 1
    with pdfplumber.open(str(path)) as doc:
        return len(doc.pages)


def read_pages(path: Path, start: int, end: int) -> str:
    """1-based inclusive page range."""
    if path.suffix.lower() in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError("pdfplumber is required to read PDFs") from exc
    start = max(1, int(start))
    end = max(start, int(end))
    chunks: list[str] = []
    with pdfplumber.open(str(path)) as doc:
        last = min(end, len(doc.pages))
        for index in range(start - 1, last):
            text = doc.pages[index].extract_text() or ""
            chunks.append(f"===== PAGE {index + 1} =====\n{text}")
    return "\n\n".join(chunks)


def write_raw_from_original(
    original: Path,
    dest: Path,
    cancelled: Callable[[], bool] | None = None,
) -> str | None:
    """Dump pdfplumber extract_text() (or plain text) into raw_source.docx.

    Returns None if ``cancelled()`` becomes true before the file is written.
    """
    from docx import Document

    dest.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    collected: list[str] = []
    page_objects: list[dict] | None = None

    def add(line: str) -> None:
        document.add_paragraph(line)
        collected.append(line)

    def stop() -> bool:
        return bool(cancelled and cancelled())

    if original.suffix.lower() in {".txt", ".md"}:
        if stop():
            return None
        for line in original.read_text(encoding="utf-8", errors="replace").splitlines():
            add(line)
    else:
        import pdfplumber

        from literature.extractor.page_media import layout_page_objects

        page_objects = []
        with pdfplumber.open(str(original)) as pdf:
            for index, page in enumerate(pdf.pages, start=1):
                if stop():
                    return None
                add(f"===== PAGE {index} =====")
                for line in (page.extract_text() or "").splitlines():
                    add(line)
                objects = layout_page_objects(page)
                page_objects.append({"page": index, **objects})
    if stop():
        return None
    document.save(str(dest))
    if page_objects is not None:
        from ecgpipeline.atomic_io import replace_text

        replace_text(
            dest.with_name("page_objects.json"),
            json.dumps(page_objects, ensure_ascii=False, indent=2) + "\n",
        )
    return "\n".join(collected)
