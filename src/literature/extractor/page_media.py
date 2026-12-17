"""Recover tables and figures that a PDF text layer loses.

Per page:
1. Vector tables (drawn as text + lines) are read by pdfplumber and written as
   ``label: value`` bullets. Deterministic, no LLM.
2. Pages with embedded images are rendered to PNG (pypdfium2, via pdfplumber)
   and sent with the page text to a vision-capable LLM. Image tables are
   transcribed verbatim; figures get a description wrapped in FIGURE_OPEN ... ]
   so builder and reports can tell extractor wording from author wording.
3. ``completeness_report`` lists pages whose PDF numbers are missing from the output.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FIGURE_OPEN = "[Figure description (extractor, not source wording): "
# Optional "#N" is the extractor header's number slot, not a search of the prose.
FIGURE_RE = re.compile(
    r"\[Figure description \(extractor, not source wording\)(?: #([^:\s\]]+))?: (.*?)\]",
    re.S,
)
TABLE_HEADER = "[Table (extracted from PDF layout)]"
IMAGE_TABLE_HEADER = "[Table (transcribed from page image)]"
_TABLE_MARK = "[Table (transcribed from page image)"
_TABLE_NUMBERED = "[Table (transcribed from page image) #"
MIN_IMAGE_PT = 40  # ignore logos/rules smaller than this in both dimensions


def _number_token(number: str | None) -> str | None:
    if number is None:
        return None
    token = str(number).strip()
    if not token or any(char.isspace() for char in token) or any(char in token for char in "#]:"):
        raise ValueError("object number must be a single token")
    return token


def image_table_header(number: str | None = None) -> str:
    """Extractor header for one image table. ``number`` is omitted when the object has none."""
    token = _number_token(number)
    if token is None:
        return IMAGE_TABLE_HEADER
    return f"{_TABLE_NUMBERED}{token}]"


def figure_line(description: str, number: str | None = None) -> str:
    """One extractor figure line. ``number`` is omitted when the object has none."""
    token = _number_token(number)
    if token is None:
        return f"{FIGURE_OPEN}{description}]"
    return f"[Figure description (extractor, not source wording) #{token}: {description}]"


def header_at(text: str, start: int) -> tuple[str | None, int] | None:
    """If an image-table header starts at ``start``, return ``(number, end)``.

    ``number`` is None when the header has no number slot. A miss returns None.
    """
    if text.startswith(IMAGE_TABLE_HEADER, start):
        return None, start + len(IMAGE_TABLE_HEADER)
    if text.startswith(_TABLE_NUMBERED, start):
        rest = start + len(_TABLE_NUMBERED)
        end = text.find("]", rest)
        if end < 0:
            return None
        token = text[rest:end]
        if token and not any(char.isspace() for char in token) and "#" not in token and ":" not in token:
            return token, end + 1
    return None


def line_has_image_table(line: str) -> bool:
    start = line.find(_TABLE_MARK)
    return start >= 0 and header_at(line, start) is not None


def image_table_regions(text: str) -> list[tuple[int, int, str | None]]:
    """``(start, end, number)`` for each image-table block. ``end`` is exclusive."""
    regions: list[tuple[int, int, str | None]] = []
    raw = text or ""
    cursor = 0
    while cursor < len(raw):
        start = raw.find(_TABLE_MARK, cursor)
        if start < 0:
            break
        parsed = header_at(raw, start)
        if parsed is None:
            cursor = start + len(_TABLE_MARK)
            continue
        number, header_end = parsed
        line_end = raw.find("\n", start)
        if line_end < 0:
            regions.append((start, len(raw), number))
            break
        region_end = line_end
        pos = line_end + 1
        while pos <= len(raw):
            next_nl = raw.find("\n", pos)
            line = raw[pos: next_nl if next_nl >= 0 else len(raw)]
            stripped = line.strip()
            if not stripped or not stripped.startswith("-"):
                break
            region_end = next_nl if next_nl >= 0 else len(raw)
            if next_nl < 0:
                break
            pos = next_nl + 1
        regions.append((start, region_end, number))
        cursor = header_end
    return regions


def figure_regions(text: str) -> list[tuple[int, int, str | None]]:
    """``(start, end, number)`` for each extractor figure line."""
    return [
        (match.start(), match.end(), match.group(1) or None)
        for match in FIGURE_RE.finditer(text or "")
    ]


def _agreed_number(numbers: list[str | None]) -> str | None:
    """One number when every object of this kind carries that same number.

    A missing number, or two different numbers, stores none. The section does
    not pick one.
    """
    if not numbers or any(not number for number in numbers):
        return None
    unique = set(numbers)
    if len(unique) == 1:
        return next(iter(unique))
    return None


def object_numbers(
    text: str,
    layout_tables: Sequence[str | None] | None = None,
) -> tuple[str | None, str | None]:
    """``(table_number, figure_number)`` from headers plus any layout tables.

    Layout table numbers join the image-table headers. Figure numbers stay on
    the figure-header slot. A missing or disagreeing number stores none.
    """
    tables = [number for _start, _end, number in image_table_regions(text)]
    if layout_tables:
        tables.extend(layout_tables)
    figures = [number for _start, _end, number in figure_regions(text)]
    return _agreed_number(tables), _agreed_number(figures)


def stamp_object_numbers(
    metadata: dict[str, Any],
    text: str,
    *,
    layout_tables: Sequence[str | None] | None = None,
) -> None:
    """Set ``table_number`` and ``figure_number`` on a section metadata dict."""
    table_number, figure_number = object_numbers(text, layout_tables)
    metadata["table_number"] = table_number
    metadata["figure_number"] = figure_number


def read_page_objects(path: Path | None) -> list[dict[str, Any]] | None:
    """Parsed ``page_objects.json``, or None when that sidecar is absent."""
    if path is None or not Path(path).is_file():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        return []
    return [row for row in data if isinstance(row, dict)]


def _stored_number(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return _number_token(str(value))
    except ValueError:
        return None


def layout_table_numbers(
    page_objects: list[dict[str, Any]] | None,
    page_start: int,
    page_end: int,
) -> list[str | None]:
    """Numbers of layout tables on the inclusive page span.

    A table with no number contributes None, so agreement can fail closed.
    """
    if not page_objects or isinstance(page_start, bool) or isinstance(page_end, bool):
        return []
    start = int(page_start)
    end = int(page_end)
    if end < start:
        start, end = end, start
    numbers: list[str | None] = []
    for row in page_objects:
        page = row.get("page")
        if isinstance(page, bool) or not isinstance(page, int):
            continue
        if page < start or page > end:
            continue
        tables = row.get("tables")
        if not isinstance(tables, list):
            continue
        for table in tables:
            if not isinstance(table, dict) or table.get("origin") != "layout":
                continue
            numbers.append(_stored_number(table.get("number")))
    return numbers


def layout_page_objects(page: Any) -> dict[str, list[dict[str, Any]]]:
    """Tables and figures this PDF page's own objects carry.

    A pdfplumber table has no author number unless the object exposes
    ``number``. Images are not figures, and caption prose is not read.
    """
    tables: list[dict[str, Any]] = []
    for table in page.find_tables():
        try:
            rows = table.extract()
        except Exception:
            continue
        if not _is_real_table(rows):
            continue
        raw_number = getattr(table, "number", None)
        token = None
        if raw_number is not None and not isinstance(raw_number, bool):
            try:
                token = _number_token(str(raw_number))
            except ValueError:
                token = None
        tables.append({"origin": "layout", "number": token})
    return {"tables": tables, "figures": []}


def is_extractor_text(text: str) -> bool:
    """True if ``text`` lies inside an extractor-written figure description."""
    return bool(FIGURE_RE.search(text)) or text.lstrip().startswith(FIGURE_OPEN)


def quote_provenance(document: str, quote: str) -> str:
    """'source' or 'extractor' for a quote taken from extracted ``document`` text."""
    pos = document.find(quote)
    if pos < 0:
        return "source"
    for match in FIGURE_RE.finditer(document):
        if match.start() <= pos < match.end():
            return "extractor"
    return "source"


def _cell(value: Any) -> str:
    return " ".join(str(value or "").split())


def table_to_bullets(rows: list[list[Any]]) -> list[str]:
    """First row = header; each later row -> '- first: header: value; ...'."""
    rows = [[_cell(c) for c in row] for row in rows if any(_cell(c) for c in row)]
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    if not body:
        return ["- " + "; ".join(c for c in header if c)]
    out: list[str] = []
    for row in body:
        label = row[0] if row else ""
        parts = []
        for index, value in enumerate(row[1:], start=1):
            if not value:
                continue
            name = header[index] if index < len(header) and header[index] else ""
            parts.append(f"{name}: {value}" if name else value)
        if label and parts:
            out.append(f"- {label}: " + "; ".join(parts))
        elif label or parts:
            out.append("- " + (label or "; ".join(parts)))
    return out


def _is_real_table(rows: list[list[Any]]) -> bool:
    """Drop one-column frames (e.g. boxed manuscript text with line numbers)."""
    return sum(1 for row in rows if sum(1 for c in row if _cell(c)) >= 2) >= 2


def vector_tables(page: Any) -> list[list[list[Any]]]:
    return [rows for rows in (t.extract() for t in page.find_tables()) if _is_real_table(rows)]


def has_images(page: Any) -> bool:
    return any(
        float(i.get("width", 0)) >= MIN_IMAGE_PT and float(i.get("height", 0)) >= MIN_IMAGE_PT
        for i in page.images
    )


def render_png(page: Any, resolution: int = 200) -> bytes:
    import io

    buf = io.BytesIO()
    page.to_image(resolution=resolution).original.save(buf, format="PNG")
    return buf.getvalue()


VISION_PROMPT = (
    "You see one PDF page image and its text layer. The text layer misses anything "
    "drawn as an image. Return ONLY content that is in the image but NOT in the text layer.\n"
    "Leave the number slot out when no number is printed on the page.\n"
    "- Tables in images: start with the line '" + image_table_header() + "'. When the image "
    "shows a table number, use '" + image_table_header("N") + "' with that number in place of N. "
    "Do not invent a number. Then one bullet per row as '- row label: column: value; ...'. "
    "Copy wording, numbers, symbols (≥ < mm) and footnote marks exactly. Never paraphrase or add.\n"
    "- Figures/charts/ECG tracings: one line '" + figure_line("<neutral description>") + "'. "
    "When the image shows a figure number, use '"
    + figure_line("<neutral description>", "N")
    + "' with that number in place of N. Do not invent a number.\n"
    "- If nothing is missing, return an empty answer."
)


def llm_vision_page(png: bytes, page_text: str, llm: Any) -> tuple[str, Any]:
    from langchain_core.messages import HumanMessage, SystemMessage

    url = "data:image/png;base64," + base64.b64encode(png).decode()
    response = llm.invoke(
        [
            SystemMessage(content=VISION_PROMPT),
            HumanMessage(
                content=[
                    {"type": "text", "text": f"Text layer:\n{page_text}"},
                    {"type": "image_url", "image_url": {"url": url}},
                ]
            ),
        ]
    )
    return str(getattr(response, "content", response) or "").strip(), response


@dataclass
class PageExtraction:
    page: int
    text: str
    table_lines: list[str] = field(default_factory=list)
    vision_text: str = ""
    used_vision: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usd: float | None = None

    def lines(self) -> list[str]:
        out = [f"===== PAGE {self.page} =====", *self.text.splitlines()]
        if self.table_lines:
            out += [TABLE_HEADER, *self.table_lines]
        if self.vision_text:
            out += self.vision_text.splitlines()
        return out


def extract_page(pdf: Any, page_number: int, *, llm: Any | None = None) -> PageExtraction:
    """``pdf`` is an open pdfplumber PDF; ``page_number`` is 1-based."""
    page = pdf.pages[page_number - 1]
    result = PageExtraction(page=page_number, text=page.extract_text() or "")
    for rows in vector_tables(page):
        result.table_lines += table_to_bullets(rows)
    if llm is not None and has_images(page):
        text, response = llm_vision_page(render_png(page), result.text, llm)
        result.vision_text, result.used_vision = text, True
        try:
            from .cost import usage_from_response

            usage = usage_from_response(response)
            result.prompt_tokens = int(usage["prompt"])
            result.completion_tokens = int(usage["completion"])
            result.usd = usage["cost"]
        except Exception:
            pass
    return result


NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def numbers(text: str) -> list[str]:
    return [n.replace(",", ".") for n in NUMBER_RE.findall(text)]


def page_numbers(page: Any) -> set[str]:
    found = set(numbers(page.extract_text() or ""))
    for rows in vector_tables(page):
        for row in rows:
            for c in row:
                found.update(numbers(_cell(c)))
    return found


def completeness_report(pdf: Any, extractions: list[PageExtraction]) -> list[dict[str, Any]]:
    """Pages where a number in the PDF (text layer + table cells) is absent from the output."""
    report = []
    for item in extractions:
        expected = page_numbers(pdf.pages[item.page - 1])
        got = set(numbers("\n".join(item.lines()[1:])))
        missing = sorted(expected - got, key=lambda s: (len(s), s))
        if missing:
            report.append({"page": item.page, "missing": missing})
    return report


def write_page_outputs(out_dir: Path, pdf: Any, extractions: list[PageExtraction]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [line for item in extractions for line in item.lines()]
    (out_dir / "pages.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "pages": [
            {
                "page": e.page,
                "vector_table_lines": len(e.table_lines),
                "used_vision": e.used_vision,
                "prompt_tokens": e.prompt_tokens,
                "completion_tokens": e.completion_tokens,
                "usd": e.usd,
            }
            for e in extractions
        ],
        "missing_numbers": completeness_report(pdf, extractions),
    }
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def vision_llm(timeout: float | None = 180) -> Any:
    from ecgpipeline.llm_settings import chat_openai

    return chat_openai("source_vision", timeout=timeout)
