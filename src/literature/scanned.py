"""Opt-in vision ingest for PDF pages whose text layer is missing.

The default text dump does not call a model. ``ingest_scanned_pages`` sends
only near-empty pages through ``llm_vision_page`` when ``vision`` is true.
The client is passed in. This module does not construct one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import replace_text
from literature.extractor.cost import usage_from_response
from literature.extractor.docx_io import stamp_section_metadata
from literature.extractor.page_media import llm_vision_page, render_png
from literature.sections import (
    SCANNED_SECTION_INDEX_BASE,
    SCANNED_SECTIONS_FILENAME,
    resolve_version_dir,
    span_kinds_for_text,
)
from literature.source_metadata import load_source_metadata

# A page is near-empty when fewer than this many non-whitespace characters
# survive the text layer. Own choice. On a checked PDF the empty pages have
# 0 characters and the next shortest page has well over 100, so 40 selects
# only the pages with no text layer.
NEAR_EMPTY_TEXT_CHARS = 40


class ScanIngestError(ValueError):
    """Scanned-page ingest was asked to call a model without a client."""


@dataclass
class ScanIngestResult:
    package: str
    version: str
    pages: list[int]
    sections_path: Path | None
    called: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    run_dir: Path | None
    section_indexes: list[int] = field(default_factory=list)


def is_near_empty_text(text: str | None, *, min_chars: int = NEAR_EMPTY_TEXT_CHARS) -> bool:
    """True when the text layer is missing or shorter than ``min_chars``."""
    if min_chars < 1:
        raise ValueError("min_chars must be >= 1")
    count = 0
    for char in text or "":
        if not char.isspace():
            count += 1
            if count >= min_chars:
                return False
    return True


def near_empty_page_numbers(pdf: Any, *, min_chars: int = NEAR_EMPTY_TEXT_CHARS) -> list[int]:
    """1-based page numbers whose text layer is near-empty. ``pdf`` is an open pdfplumber PDF."""
    pages: list[int] = []
    for index, page in enumerate(pdf.pages, start=1):
        if is_near_empty_text(page.extract_text() or "", min_chars=min_chars):
            pages.append(index)
    return pages


def _model_name(llm: Any) -> str:
    for attr in ("model_name", "model"):
        value = getattr(llm, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _section_record(
    page: int,
    body: str,
    *,
    page_objects_path: Path | None = None,
) -> dict[str, Any]:
    text = body.strip()
    metadata: dict[str, Any] = {
        "index": SCANNED_SECTION_INDEX_BASE + page,
        "heading_level": 1,
        "title": f"Page {page}",
        "start_page": page,
        "end_page": page,
        "heading_path": f"Page {page}",
        "chunk_type": "scanned_page",
        "has_content": bool(text),
        "scanned": True,
    }
    stamp_section_metadata(
        metadata,
        text,
        pages=(page, page),
        page_objects_path=page_objects_path,
    )
    metadata["span_kinds"] = list(span_kinds_for_text(text, scanned=True))
    return {
        "metadata": metadata,
        "page_content": text,
    }


def _write_sections(path: Path, records: list[dict[str, Any]]) -> None:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    text = ("\n".join(lines) + "\n") if lines else ""
    replace_text(path, text)


def _vision_page(pdf: Any, page_number: int, llm: Any) -> tuple[str, dict[str, int], float | None]:
    page = pdf.pages[page_number - 1]
    text_layer = page.extract_text() or ""
    vision_text, response = llm_vision_page(render_png(page), text_layer, llm)
    usage = usage_from_response(response)
    tokens = {
        "prompt": int(usage.get("prompt") or 0),
        "completion": int(usage.get("completion") or 0),
    }
    cost = usage.get("cost")
    return str(vision_text or "").strip(), tokens, None if cost is None else float(cost)


def ingest_scanned_pages(
    package_dir: Path,
    *,
    vision: bool = False,
    llm: Any | None = None,
    run_dir: Path | None = None,
    version: str | None = None,
    min_chars: int = NEAR_EMPTY_TEXT_CHARS,
) -> ScanIngestResult:
    """Detect near-empty PDF pages and, when ``vision`` is set, transcribe them.

    ``vision`` defaults to false, so a call does not touch a model. Pass an
    ``llm`` with ``invoke``; this function does not build a client. Tokens and
    cost are written with the run-records API when a model is called.
    The log stores page numbers, span kinds, and counts, not page text or images.
    """
    package_dir = Path(package_dir)
    if not package_dir.is_dir():
        raise FileNotFoundError(f"Literature package not found: {package_dir}")
    if vision and llm is None:
        raise ScanIngestError("vision ingest requires an llm client")

    version_dir = resolve_version_dir(package_dir, version)
    original = package_dir / "original.pdf"
    pages: list[int] = []
    if original.is_file():
        import pdfplumber

        with pdfplumber.open(str(original)) as pdf:
            pages = near_empty_page_numbers(pdf, min_chars=min_chars)
            if not vision:
                return ScanIngestResult(
                    package=package_dir.name,
                    version=version_dir.name,
                    pages=pages,
                    sections_path=None,
                    called=0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    cost_usd=None,
                    run_dir=None,
                )
            return _ingest_open_pdf(
                pdf,
                pages,
                package_dir=package_dir,
                version_dir=version_dir,
                llm=llm,
                run_dir=run_dir,
            )

    return ScanIngestResult(
        package=package_dir.name,
        version=version_dir.name,
        pages=[],
        sections_path=None,
        called=0,
        prompt_tokens=0,
        completion_tokens=0,
        cost_usd=None,
        run_dir=None,
    )


def _ingest_open_pdf(
    pdf: Any,
    pages: list[int],
    *,
    package_dir: Path,
    version_dir: Path,
    llm: Any,
    run_dir: Path | None,
) -> ScanIngestResult:
    from run_records import add_provenance, finalize_manifest, log_tool_call, start_manifest

    source = load_source_metadata(package_dir)
    source_id = source.source_id if source is not None else package_dir.name
    source_version = source.version if source is not None and source.version else version_dir.name
    records_dir = Path(run_dir) if run_dir is not None else version_dir / "scan_ingest"
    model = _model_name(llm)
    start_manifest(
        records_dir,
        roles={"source_vision": {"model": model or "source_vision", "settings": {}}},
        sources=[{"id": source_id, "version": source_version or ""}],
        metadata={"package": package_dir.name, "extractor_version": version_dir.name},
        kind="scan_ingest",
        run_id=f"{package_dir.name}-scan",
        reset=True,
    )

    records: list[dict[str, Any]] = []
    prompt_tokens = 0
    completion_tokens = 0
    costs: list[float] = []
    status = "completed"
    page_objects_path = version_dir / "page_objects.json"
    try:
        for page in pages:
            body, tokens, cost = _vision_page(pdf, page, llm)
            prompt_tokens += tokens["prompt"]
            completion_tokens += tokens["completion"]
            if cost is not None:
                costs.append(cost)
            kinds = span_kinds_for_text(body, scanned=True)
            records.append(_section_record(page, body, page_objects_path=page_objects_path))
            log_tool_call(
                records_dir,
                agent_id="scan-ingest",
                role="source_vision",
                tool="vision_page",
                arguments={"source_id": source_id, "version": source_version, "page": page},
                result={"page": page, "span_kinds": list(kinds), "chars": len(body)},
                tokens=tokens,
                cost_usd=cost,
            )
    except Exception:
        status = "failed"
        raise
    finally:
        total_cost = round(sum(costs), 8) if costs else None
        try:
            finalize_manifest(
                records_dir,
                status=status,
                tokens={"prompt": prompt_tokens, "completion": completion_tokens},
                cost_usd=total_cost,
            )
        except Exception:
            if status == "completed":
                raise
        if status == "completed":
            try:
                add_provenance(
                    records_dir,
                    source_id,
                    version=source_version,
                    pages=len(pages) or None,
                    tokens=prompt_tokens + completion_tokens,
                    cost_usd=total_cost or 0.0,
                )
            except Exception:
                pass

    sections_path = version_dir / SCANNED_SECTIONS_FILENAME
    _write_sections(sections_path, records)
    return ScanIngestResult(
        package=package_dir.name,
        version=version_dir.name,
        pages=pages,
        sections_path=sections_path,
        called=len(pages),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=round(sum(costs), 8) if costs else None,
        run_dir=records_dir,
        section_indexes=[SCANNED_SECTION_INDEX_BASE + page for page in pages],
    )
