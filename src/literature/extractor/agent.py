"""Page-loop extractor: plan a TOC, then transcribe one raw page at a time."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Protocol

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from ecgpipeline.llm_cost import usage_from_response
from literature.docx_split import parse_heading, parse_page_marker, write_interface_py
from literature.extractor.cost import append_cost, cost_summary, load_cost_series, reset_cost_log
from literature.extractor.docx_io import (
    paragraphs,
    raw_source_has_text,
    raw_source_page_count,
    read_raw_source_pages,
    resolve_raw_source_path,
    write_docx,
)
from literature.extractor.prompts import CHAT_SYSTEM
from literature.extractor.store import load_extraction_prompt
from literature.pipeline import build_version

MEMORY_FILENAME = "memory.json"
NOTES_CHAR_CAP = 8000
_SKIP_TITLE_HINTS = (
    "acknowledg",
    "author",
    "affiliation",
    "keyword",
    "disclaimer",
    "copyright",
    "table of contents",
    "contents",
    "index",
)
_ROLE_LEVELS = {
    "title": 1,
    "part": 1,
    "chapter": 2,
    "section": 2,
    "subsection": 3,
    "box": 3,
    "front_matter": 2,
    "back_matter": 2,
}

ProgressFn = Callable[[dict[str, Any]], None]
CancelledFn = Callable[[], bool]


class ExtractionAborted(Exception):
    """Raised when the user stops an in-flight page loop."""


class HeadingCandidate(BaseModel):
    title: str
    role_guess: str = "section"


class OutlineEntry(BaseModel):
    title: str
    level: int = 2
    page: int = 1
    include: bool = True
    skip_reason: str | None = None
    role_guess: str = "section"


class MemoryNote(BaseModel):
    page: int
    text: str
    pin: bool = False


class ExtractorMemory(BaseModel):
    """Outline + comments shared across page calls. Not past prose."""

    document_kind: str = ""
    heading_scheme: str = ""
    outline: list[OutlineEntry] = Field(default_factory=list)
    notes: list[MemoryNote] = Field(default_factory=list)
    last_written_page: int = 0
    skip_until_new_section: bool = False
    skip_reason: str | None = None
    heading_stack: list[str] = Field(default_factory=list)


class OutlinePlan(BaseModel):
    document_kind: str = "mixed"
    heading_scheme: str = "# title; ## section; ### subsection"
    outline: list[OutlineEntry] = Field(default_factory=list)


class PlanPageResult(BaseModel):
    """Read-only scan of one page: heading candidates and notes, no body."""

    candidates: list[HeadingCandidate] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    pin_notes: bool = False
    skip_until_new_section: bool = False
    skip_reason: str | None = None
    heading_stack: list[str] = Field(default_factory=list)


class PageTransform(BaseModel):
    """LLM output for one PDF page. Not past prose — only this page plus carry-forward flags."""

    body: str = ""
    skip_until_new_section: bool = False
    skip_reason: str | None = None
    heading_stack: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    pin_notes: bool = False


class ExtractorState(BaseModel):
    """How earlier pages affect this page. No source text."""

    skip_until_new_section: bool = False
    skip_reason: str | None = None
    heading_stack: list[str] = Field(default_factory=list)


class PageTransformer(Protocol):
    def __call__(
        self,
        *,
        page_number: int,
        raw: str,
        instructions: str,
        state: ExtractorState,
        memory: ExtractorMemory,
    ) -> PageTransform:
        ...


class PlanTransformer(Protocol):
    def __call__(
        self,
        *,
        page_number: int,
        raw: str,
        instructions: str,
        state: ExtractorState,
        memory: ExtractorMemory,
    ) -> PlanPageResult:
        ...


class ConsolidateFn(Protocol):
    def __call__(
        self,
        *,
        candidates: list[OutlineEntry],
        notes: list[MemoryNote],
        instructions: str,
    ) -> OutlinePlan:
        ...


class SkeletonRequired(Exception):
    """Raised when Start extraction has no heading skeleton in source.docx."""


_CITE_REF = re.compile(
    r"(?:ref\.\s*)?\[(\d+(?:\s*[,–-]\s*\d+)*)\]",
    re.IGNORECASE,
)
_RANGE_SEP = re.compile(r"[–-]")


def expand_cite_ids(blob: str) -> list[str]:
    ids: list[int] = []
    for part in blob.split(","):
        token = part.strip()
        if _RANGE_SEP.search(token):
            left, right = _RANGE_SEP.split(token, 1)
            try:
                start, end = int(left), int(right)
            except ValueError:
                continue
            ids.extend(range(start, end + 1) if start <= end else range(end, start + 1))
        else:
            try:
                ids.append(int(token))
            except ValueError:
                continue
    return [str(item) for item in ids]


def normalize_citations(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        ids = expand_cite_ids(match.group(1))
        if not ids:
            return match.group(0)
        return "\\cite{" + ",".join(ids) + "}"

    return _CITE_REF.sub(replace, text)


def page_lines(page_number: int, result: PageTransform) -> list[str]:
    lines = [f"===== PAGE {page_number} ====="]
    body = result.body.strip()
    if body:
        lines.extend(line.rstrip() for line in body.splitlines())
    return lines


def apply_page_state(
    state: ExtractorState,
    result: PageTransform | PlanPageResult,
) -> ExtractorState:
    return ExtractorState(
        skip_until_new_section=result.skip_until_new_section,
        skip_reason=result.skip_reason if result.skip_until_new_section else None,
        heading_stack=list(result.heading_stack or state.heading_stack),
    )


def memory_path(version_dir: Path) -> Path:
    return Path(version_dir) / "extraction" / MEMORY_FILENAME


def load_memory(version_dir: Path) -> ExtractorMemory:
    path = memory_path(version_dir)
    if not path.is_file():
        return ExtractorMemory()
    try:
        return ExtractorMemory.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return ExtractorMemory()


def save_memory(version_dir: Path, memory: ExtractorMemory) -> None:
    path = memory_path(version_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(memory.model_dump_json(indent=2), encoding="utf-8")


def append_notes(memory: ExtractorMemory, page_number: int, notes: list[str], *, pin: bool = False) -> None:
    for text in notes:
        token = (text or "").strip()
        if not token:
            continue
        memory.notes.append(MemoryNote(page=page_number, text=token, pin=pin))


def parse_skeleton_lines(lines: list[str]) -> list[OutlineEntry]:
    page = 1
    entries: list[OutlineEntry] = []
    for raw in lines:
        marked = parse_page_marker(raw)
        if marked is not None:
            page = marked
            continue
        parsed = parse_heading(raw.strip())
        if parsed is None:
            continue
        level, title = parsed
        if not title:
            continue
        entries.append(OutlineEntry(title=title, level=level, page=page, include=True))
    return entries


def source_heading_entries(version_dir: Path) -> list[OutlineEntry]:
    path = Path(version_dir) / "source.docx"
    if not path.is_file():
        return []
    return parse_skeleton_lines(paragraphs(path))


def extraction_outline(version_dir: Path) -> list[OutlineEntry]:
    """Headings from source.docx, or the saved TOC if a stopped run emptied the file."""
    from_source = source_heading_entries(version_dir)
    if from_source:
        return from_source
    memory = load_memory(version_dir)
    return [item for item in memory.outline if item.include and (item.title or "").strip()]


def split_source_pages(lines: list[str]) -> dict[int, list[str]]:
    """Map 1-based page number to that page's lines, including the PAGE marker."""
    pages: dict[int, list[str]] = {}
    current = 0
    bucket: list[str] = []

    def flush() -> None:
        nonlocal current, bucket
        if current > 0:
            pages[current] = bucket
        bucket = []

    for line in lines:
        marked = parse_page_marker(line)
        if marked is not None:
            flush()
            current = marked
            bucket = [f"===== PAGE {current} ====="]
            continue
        if current == 0:
            current = 1
            bucket = ["===== PAGE 1 ====="]
        bucket.append(line)
    flush()
    return pages


def compose_source_pages(
    page_count: int,
    written: dict[int, list[str]],
    remainder: dict[int, list[str]],
) -> list[str]:
    """Finished pages first, then leftover skeleton/body for pages not yet written."""
    lines: list[str] = []
    total = max(1, int(page_count or 1))
    for page in range(1, total + 1):
        marker = f"===== PAGE {page} ====="
        chunk = written.get(page) or remainder.get(page) or [marker]
        if not chunk:
            lines.append(marker)
            continue
        if parse_page_marker(chunk[0]) == page:
            lines.append(marker)
            lines.extend(chunk[1:])
        else:
            lines.append(marker)
            lines.extend(line for line in chunk if parse_page_marker(line) is None)
    return lines


def skeleton_lines(page_count: int, outline: list[OutlineEntry]) -> list[str]:
    by_page: dict[int, list[OutlineEntry]] = {}
    for entry in outline:
        if not entry.include:
            continue
        by_page.setdefault(int(entry.page or 1), []).append(entry)
    lines: list[str] = []
    total = max(1, int(page_count or 1))
    for page in range(1, total + 1):
        lines.append(f"===== PAGE {page} =====")
        for entry in by_page.get(page, []):
            level = min(6, max(1, int(entry.level or 2)))
            lines.append(f"{'#' * level} {entry.title.strip()}")
    return lines


def fallback_consolidate(candidates: list[OutlineEntry], notes: list[MemoryNote] | None = None) -> OutlinePlan:
    del notes
    outline: list[OutlineEntry] = []
    for item in candidates:
        title = item.title.strip()
        lower = title.lower()
        skip = item.role_guess == "front_matter" or any(hint in lower for hint in _SKIP_TITLE_HINTS)
        level = _ROLE_LEVELS.get(item.role_guess, 2)
        outline.append(
            OutlineEntry(
                title=title,
                level=level,
                page=item.page,
                include=not skip,
                skip_reason="skip list" if skip else None,
                role_guess=item.role_guess,
            )
        )
    return OutlinePlan(
        document_kind="mixed",
        heading_scheme="# document title; ## section; ### subsection / box",
        outline=outline,
    )


def _format_notes(memory: ExtractorMemory) -> str:
    pinned = [note for note in memory.notes if note.pin]
    rest = [note for note in memory.notes if not note.pin]
    chosen: list[MemoryNote] = []
    used = 0
    for note in pinned + list(reversed(rest)):
        block = f"p{note.page}: {note.text}"
        if chosen and used + len(block) > NOTES_CHAR_CAP:
            continue
        chosen.append(note)
        used += len(block) + 1
        if used >= NOTES_CHAR_CAP:
            break
    pinned_set = {id(note) for note in pinned}
    ordered = [note for note in chosen if id(note) in pinned_set] + [
        note for note in reversed(chosen) if id(note) not in pinned_set
    ]
    if not ordered:
        return "  (none)"
    return "\n".join(f"  p{note.page}: {note.text}" for note in ordered)


def _format_outline(entries: list[OutlineEntry]) -> str:
    if not entries:
        return "  (empty)"
    lines: list[str] = []
    for entry in entries:
        flag = "KEEP" if entry.include else "SKIP"
        hashes = "#" * min(6, max(1, int(entry.level or 2))) if entry.level else "?"
        lines.append(f"  p{entry.page} {hashes} {entry.title} [{flag}]")
    return "\n".join(lines)


def _memory_block(memory: ExtractorMemory, *, skeleton: list[OutlineEntry] | None = None) -> str:
    entries = skeleton if skeleton is not None else memory.outline
    scheme = memory.heading_scheme or "(undecided)"
    kind = memory.document_kind or "(unknown)"
    return (
        "SHARED MEMORY (outline + comments — not past prose):\n"
        f"- document_kind: {kind}\n"
        f"- heading_scheme: {scheme}\n"
        f"- outline:\n{_format_outline(entries)}\n"
        f"- notes:\n{_format_notes(memory)}\n"
        "Follow heading_scheme. On write, hashes must match KEEP outline rows. "
        "Notes from earlier pages apply to this page."
    )


def _llm(use_case: str, timeout: float | None = 180) -> ChatOpenAI:
    from ecgpipeline.llm_settings import chat_openai

    return chat_openai(use_case, timeout=timeout)


def _response_usage(response: Any) -> tuple[int, int, float | None]:
    try:
        usage = usage_from_response(response)
        return int(usage["prompt"]), int(usage["completion"]), usage["cost"]
    except Exception:
        return 0, 0, None


def _state_block(state: ExtractorState) -> str:
    skip = "ON" if state.skip_until_new_section else "OFF"
    reason = state.skip_reason or "(none)"
    headings = " > ".join(state.heading_stack) if state.heading_stack else "(none)"
    return (
        "RUNNING STATE (how earlier pages affect this page — not past prose):\n"
        f"- skip_until_new_section: {skip}\n"
        f"- skip_reason: {reason}\n"
        f"- heading_stack: {headings}\n"
        "If skip is ON, this page is still inside that skipped chapter unless a NEW "
        "non-skip heading starts here. Then skip lines before that heading, transcribe "
        "from it, and set skip_until_new_section false. If skip stays ON, return an empty body."
    )


def _parse_structured(payload: Any, model_cls: type) -> tuple[Any, Any]:
    raw_msg: Any = None
    parsed: Any = payload
    if isinstance(payload, dict):
        parsed = payload.get("parsed")
        raw_msg = payload.get("raw")
    if not isinstance(parsed, model_cls):
        parsed = model_cls.model_validate(parsed)
    return parsed, raw_msg


def llm_transform_page(
    *,
    page_number: int,
    raw: str,
    instructions: str,
    state: ExtractorState,
    memory: ExtractorMemory | None = None,
    llm: ChatOpenAI | None = None,
) -> tuple[PageTransform, int, int, float | None]:
    model = llm or _llm("source_extraction")
    structured = model.with_structured_output(PageTransform, include_raw=True)
    mem = memory or ExtractorMemory()
    prompt = (
        f"{instructions}\n\n"
        f"{_state_block(state)}\n\n"
        f"{_memory_block(mem)}\n\n"
        f"raw_source.docx page {page_number} (copy wording; do not paraphrase):\n\n{raw}\n"
    )
    payload = structured.invoke(
        [
            SystemMessage(
                content=(
                    "You transcribe one raw_source.docx page into markdown for source.docx. "
                    "Never paraphrase. Use the skeleton hash levels. Return structured fields only."
                )
            ),
            HumanMessage(content=prompt),
        ]
    )
    parsed, raw_msg = _parse_structured(payload, PageTransform)
    prompt_tokens, completion_tokens, usd = _response_usage(raw_msg if raw_msg is not None else payload)
    return parsed, prompt_tokens, completion_tokens, usd


def llm_plan_page(
    *,
    page_number: int,
    raw: str,
    instructions: str,
    state: ExtractorState,
    memory: ExtractorMemory | None = None,
    llm: ChatOpenAI | None = None,
) -> tuple[PlanPageResult, int, int, float | None]:
    model = llm or _llm("source_toc")
    structured = model.with_structured_output(PlanPageResult, include_raw=True)
    mem = memory or ExtractorMemory()
    prompt = (
        f"{instructions}\n\n"
        f"{_state_block(state)}\n\n"
        f"{_memory_block(mem)}\n\n"
        f"Scan raw_source.docx page {page_number} for headings only. Do not transcribe body:\n\n{raw}\n"
    )
    payload = structured.invoke(
        [
            SystemMessage(
                content=(
                    "You scan one page for headings and notes. Do not copy body prose. "
                    "Do not assign # hash levels. Return structured fields only."
                )
            ),
            HumanMessage(content=prompt),
        ]
    )
    parsed, raw_msg = _parse_structured(payload, PlanPageResult)
    prompt_tokens, completion_tokens, usd = _response_usage(raw_msg if raw_msg is not None else payload)
    return parsed, prompt_tokens, completion_tokens, usd


def llm_consolidate_outline(
    *,
    candidates: list[OutlineEntry],
    notes: list[MemoryNote],
    instructions: str,
    llm: ChatOpenAI | None = None,
) -> tuple[OutlinePlan, int, int, float | None]:
    if not candidates:
        return fallback_consolidate(candidates, notes), 0, 0, None
    model = llm or _llm("source_toc")
    structured = model.with_structured_output(OutlinePlan, include_raw=True)
    listed = "\n".join(
        f"p{item.page} role={item.role_guess}: {item.title}" for item in candidates
    )
    note_lines = "\n".join(f"p{note.page}: {note.text}" for note in notes) or "(none)"
    prompt = (
        f"{instructions}\n\n"
        "Assign hash levels and include/skip for the WHOLE document from these heading candidates. "
        "Infer document_kind (paper, book, guideline, mixed) and a one-line heading_scheme. "
        "Keep useful medical sections. Skip authors, TOC, acknowledgements, keywords, disclaimers. "
        "Same-kind headings share a level. Numbered 1 / 1.1 / 1.1.1 become ## / ### / #### unless a title is #.\n\n"
        f"CANDIDATES:\n{listed}\n\nNOTES:\n{note_lines}\n"
    )
    payload = structured.invoke(
        [
            SystemMessage(
                content=(
                    "You freeze a table of contents for a literature extractor. "
                    "Return structured fields only. Every candidate must appear in outline."
                )
            ),
            HumanMessage(content=prompt),
        ]
    )
    try:
        parsed, raw_msg = _parse_structured(payload, OutlinePlan)
    except Exception:
        return fallback_consolidate(candidates, notes), 0, 0, None
    if not parsed.outline:
        parsed = fallback_consolidate(candidates, notes)
    prompt_tokens, completion_tokens, usd = _response_usage(raw_msg if raw_msg is not None else payload)
    return parsed, prompt_tokens, completion_tokens, usd


def _prepare_run(version_dir: Path, use_case: str) -> tuple[Path, Path, Path, str, int]:
    raw_path = resolve_raw_source_path(version_dir)
    if not raw_path.is_file() or not raw_source_has_text(raw_path):
        raise FileNotFoundError(
            "raw_source.docx is missing or empty. Generate or add it in Raw Source before starting extraction."
        )
    from ecgpipeline.llm_settings import connection_for

    model = connection_for(use_case).model or "unknown"
    pages = raw_source_page_count(raw_path)
    cost_path = Path(version_dir) / "extraction" / "cost.jsonl"
    return raw_path, Path(version_dir) / "source.docx", cost_path, model, pages


def _charge(
    *,
    cost_path: Path,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    phase: str,
    usd: float | None,
    usd_total: float,
    emit: ProgressFn,
) -> float:
    if not prompt_tokens and not completion_tokens and usd is None:
        return usd_total
    cost_row = append_cost(
        cost_path,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        phase=phase,
        usd=usd,
    )
    if usd is not None:
        usd_total = round(usd_total + float(usd), 8)
        cost_row["usd_cumulative"] = usd_total
    emit({"type": "cost", **cost_row})
    return usd_total


def _finish_build(
    *,
    version_dir: Path,
    pages: int,
    cost_path: Path,
    prompt_tokens: int,
    completion_tokens: int,
    emit: ProgressFn,
) -> dict[str, Any]:
    if not (version_dir / "interface.py").is_file():
        write_interface_py(version_dir, version_dir.parent.parent.name.replace("_", " "))
    emit({"type": "progress", "phase": "split", "pages_done": pages, "pages_total": pages})
    build = build_version(version_dir)
    series = load_cost_series(cost_path)
    summary = cost_summary(series)
    cost_row = series[-1] if series else {
        "usd": None,
        "usd_cumulative": None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "phase": "extract",
    }
    emit({"type": "cost", **cost_row})
    emit(
        {
            "type": "complete",
            "version": build.version,
            "n_documents": build.n_documents,
            "output_dir": str(build.output_dir),
        }
    )
    return {
        "version": build.version,
        "n_documents": build.n_documents,
        "cost": summary,
    }


def run_table_of_contents(
    *,
    package_dir: Any,
    version_dir: Any,
    instructions: str | None = None,
    on_event: ProgressFn | None = None,
    cancelled: CancelledFn | None = None,
    plan_page: PlanTransformer | None = None,
    consolidate: ConsolidateFn | None = None,
) -> dict[str, Any]:
    raw_path, docx_path, cost_path, model, pages = _prepare_run(version_dir, "source_toc")
    reset_cost_log(cost_path, keep_toc=False)
    contract = (
        instructions
        if instructions is not None
        else load_extraction_prompt(package_dir, version_dir.name, "plan")
    )
    memory = ExtractorMemory()
    state = ExtractorState()
    candidates: list[OutlineEntry] = []
    prompt_tokens = 0
    completion_tokens = 0
    usd_total = 0.0

    def emit(event: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(event)

    def stop() -> None:
        if cancelled and cancelled():
            raise ExtractionAborted()

    emit({"type": "progress", "phase": "plan", "pages_done": 0, "pages_total": pages})
    save_memory(version_dir, memory)

    for page_number in range(1, pages + 1):
        stop()
        raw = read_raw_source_pages(raw_path, page_number, page_number)
        if plan_page is not None:
            result = plan_page(
                page_number=page_number,
                raw=raw,
                instructions=contract,
                state=state,
                memory=memory,
            )
        else:
            result, p_tokens, c_tokens, usd = llm_plan_page(
                page_number=page_number,
                raw=raw,
                instructions=contract,
                state=state,
                memory=memory,
            )
            prompt_tokens += p_tokens
            completion_tokens += c_tokens
            usd_total = _charge(
                cost_path=cost_path,
                model=model,
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                phase=f"plan-page-{page_number}",
                usd=usd,
                usd_total=usd_total,
                emit=emit,
            )
        state = apply_page_state(state, result)
        for item in result.candidates:
            title = (item.title or "").strip()
            if not title:
                continue
            candidates.append(
                OutlineEntry(
                    title=title,
                    page=page_number,
                    role_guess=item.role_guess or "section",
                    include=True,
                    level=0,
                )
            )
        append_notes(memory, page_number, result.notes, pin=result.pin_notes)
        memory.outline = list(candidates)
        save_memory(version_dir, memory)
        emit({"type": "progress", "phase": "plan", "pages_done": page_number, "pages_total": pages})

    stop()
    if consolidate is not None:
        plan = consolidate(candidates=candidates, notes=memory.notes, instructions=contract)
        p_tokens = c_tokens = 0
    else:
        plan, p_tokens, c_tokens, usd = llm_consolidate_outline(
            candidates=candidates,
            notes=memory.notes,
            instructions=contract,
        )
        prompt_tokens += p_tokens
        completion_tokens += c_tokens
        usd_total = _charge(
            cost_path=cost_path,
            model=model,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            phase="outline",
            usd=usd,
            usd_total=usd_total,
            emit=emit,
        )
    memory.document_kind = plan.document_kind
    memory.heading_scheme = plan.heading_scheme
    memory.outline = plan.outline
    memory.last_written_page = 0
    memory.skip_until_new_section = False
    memory.skip_reason = None
    memory.heading_stack = []
    save_memory(version_dir, memory)
    write_docx(docx_path, "\n".join(skeleton_lines(pages, plan.outline)))
    return _finish_build(
        version_dir=version_dir,
        pages=pages,
        cost_path=cost_path,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        emit=emit,
    )


def run_extraction(
    *,
    package_dir: Any,
    version_dir: Any,
    instructions: str | None = None,
    on_event: ProgressFn | None = None,
    cancelled: CancelledFn | None = None,
    transform_page: PageTransformer | None = None,
) -> dict[str, Any]:
    raw_path, docx_path, cost_path, model, pages = _prepare_run(version_dir, "source_extraction")
    skeleton = extraction_outline(version_dir)
    if not skeleton:
        raise SkeletonRequired(
            "source.docx has no section headings. Click Table of Contents first, "
            "or add # / ## headings by hand in Generated Documents."
        )
    contract = (
        instructions
        if instructions is not None
        else load_extraction_prompt(package_dir, version_dir.name, "transcribe")
    )
    memory = load_memory(version_dir)
    if not source_heading_entries(version_dir):
        memory.last_written_page = 0
        memory.skip_until_new_section = False
        memory.skip_reason = None
        memory.heading_stack = []
    memory.outline = skeleton
    save_memory(version_dir, memory)
    remainder = split_source_pages(paragraphs(docx_path))
    outline_pages = split_source_pages(skeleton_lines(pages, skeleton))
    for page in range(int(memory.last_written_page or 0) + 1, pages + 1):
        if page in outline_pages:
            remainder[page] = outline_pages[page]
    written: dict[int, list[str]] = {}
    start_page = 1
    if 0 < int(memory.last_written_page or 0) < pages:
        start_page = int(memory.last_written_page) + 1
        for page in range(1, start_page):
            if page in remainder:
                written[page] = remainder[page]
    if start_page == 1:
        reset_cost_log(cost_path, keep_toc=True)
    state = ExtractorState(
        skip_until_new_section=memory.skip_until_new_section,
        skip_reason=memory.skip_reason,
        heading_stack=list(memory.heading_stack),
    )
    prompt_tokens = 0
    completion_tokens = 0
    usd_total = 0.0

    def emit(event: dict[str, Any]) -> None:
        stop()
        if on_event is not None:
            on_event(event)

    def stop() -> None:
        if cancelled and cancelled():
            raise ExtractionAborted()

    def flush() -> None:
        write_docx(docx_path, "\n".join(compose_source_pages(pages, written, remainder)))

    try:
        emit({"type": "progress", "phase": "write", "pages_done": start_page - 1, "pages_total": pages})
        for page_number in range(start_page, pages + 1):
            stop()
            raw = read_raw_source_pages(raw_path, page_number, page_number)
            emit({"type": "progress", "phase": "write", "pages_done": page_number, "pages_total": pages})
            if transform_page is not None:
                result = transform_page(
                    page_number=page_number,
                    raw=raw,
                    instructions=contract,
                    state=state,
                    memory=memory,
                )
            else:
                result, p_tokens, c_tokens, usd = llm_transform_page(
                    page_number=page_number,
                    raw=raw,
                    instructions=contract,
                    state=state,
                    memory=memory,
                )
                prompt_tokens += p_tokens
                completion_tokens += c_tokens
                usd_total = _charge(
                    cost_path=cost_path,
                    model=model,
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    phase=f"page-{page_number}",
                    usd=usd,
                    usd_total=usd_total,
                    emit=emit,
                )
            state = apply_page_state(state, result)
            append_notes(memory, page_number, result.notes, pin=result.pin_notes)
            written[page_number] = page_lines(page_number, result)
            memory.last_written_page = page_number
            memory.skip_until_new_section = state.skip_until_new_section
            memory.skip_reason = state.skip_reason
            memory.heading_stack = list(state.heading_stack)
            save_memory(version_dir, memory)
            flush()
            emit({"type": "progress", "phase": "write", "pages_done": page_number, "pages_total": pages})
        stop()
    except ExtractionAborted:
        flush()
        raise

    normalized = normalize_citations("\n".join(compose_source_pages(pages, written, remainder)))
    write_docx(docx_path, normalized)
    memory.last_written_page = pages
    save_memory(version_dir, memory)
    marker_count = sum(1 for line in paragraphs(docx_path) if line.startswith("===== PAGE "))
    if marker_count != pages:
        emit(
            {
                "type": "warning",
                "message": f"Page markers {marker_count} != PDF pages {pages}",
            }
        )
    return _finish_build(
        version_dir=version_dir,
        pages=pages,
        cost_path=cost_path,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        emit=emit,
    )


class AgentFileUpdate(BaseModel):
    path: str
    content: str = ""
    delete: bool = False


class AgentEditResult(BaseModel):
    updates: list[AgentFileUpdate] = Field(default_factory=list)


def _pack_agent_files(files: dict[str, str]) -> str:
    parts: list[str] = []
    for path in sorted(files):
        parts.append(f"===== FILE {path} =====\n{files[path]}")
    return "\n\n".join(parts)


def _is_allowed_agent_rel(path: str) -> bool:
    rel = Path(path.replace("\\", "/"))
    if not path or rel.is_absolute() or ".." in rel.parts:
        return False
    return rel.suffix.lower() in {".md", ".txt"}


def skill_rel(name: str) -> str:
    token = (name or "").replace("\\", "/").strip().lstrip("/")
    token = Path(token).name
    if not token:
        return ""
    if Path(token).suffix.lower() not in {".md", ".txt"}:
        token = f"{token}.md"
    return f"skills/{token}"


def apply_agent_updates(
    allowed: dict[str, str],
    proposed: list[AgentFileUpdate],
) -> tuple[dict[str, str], list[str]]:
    updates: dict[str, str] = {}
    deleted: set[str] = set()
    for item in proposed:
        path = (item.path or "").replace("\\", "/").strip().lstrip("/")
        if not _is_allowed_agent_rel(path):
            continue
        if item.delete:
            deleted.add(path)
            updates.pop(path, None)
            continue
        if path not in allowed and not (
            path.startswith("skills/") or path.startswith("prompts/") or path.lower() == "readme.md"
        ):
            continue
        deleted.discard(path)
        updates[path] = item.content if item.content is not None else ""
    return updates, sorted(deleted)


def edit_agent_files(
    files: dict[str, str],
    user_message: str,
    *,
    selected_path: str | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Return ({path: full contents}, paths to delete) after tool calls."""
    if not files:
        return {}, []
    working = dict(files)
    deleted: set[str] = set()
    original = dict(files)

    def _write(path: str, content: str) -> str:
        if not _is_allowed_agent_rel(path):
            return f"Rejected path {path}"
        working[path] = content if content is not None else ""
        deleted.discard(path)
        return f"Wrote {path}"

    def _delete(path: str) -> str:
        if not _is_allowed_agent_rel(path):
            return f"Rejected path {path}"
        working.pop(path, None)
        deleted.add(path)
        return f"Deleted {path}"

    @tool
    def write_skill(name: str, content: str) -> str:
        """Create or overwrite a skill file under skills/. Pass the skill name, e.g. skip or tables.md."""
        path = skill_rel(name)
        if not path:
            return "Skill name is empty"
        return _write(path, content)

    @tool
    def delete_skill(name: str) -> str:
        """Delete a skill file under skills/. Pass the skill name, e.g. skip or skip.md."""
        path = skill_rel(name)
        if not path:
            return "Skill name is empty"
        if path not in original and path not in working:
            return f"No skill named {path}"
        return _delete(path)

    @tool
    def write_file(path: str, content: str) -> str:
        """Create or overwrite any agents/ file. Path is relative, e.g. prompts/transcribe.md."""
        rel = (path or "").replace("\\", "/").strip().lstrip("/")
        return _write(rel, content)

    @tool
    def delete_file(path: str) -> str:
        """Delete any agents/ file. Path is relative, e.g. skills/skip.md."""
        rel = (path or "").replace("\\", "/").strip().lstrip("/")
        if rel not in original and rel not in working:
            return f"No file named {rel}"
        return _delete(rel)

    allowed = set(files)
    selected = selected_path if selected_path in allowed else next(iter(sorted(allowed)))
    llm = _llm("source_prompt_edit", timeout=None)
    agent = create_agent(
        llm,
        [write_skill, delete_skill, write_file, delete_file],
        system_prompt=SystemMessage(content=CHAT_SYSTEM),
    )
    agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        f"The user currently has {selected} open, but you may add, edit, or delete any file.\n\n"
                        f"Agent files:\n\n{_pack_agent_files(original)}\n\n"
                        f"Requested change:\n{user_message}\n"
                    )
                )
            ]
        }
    )
    updates = {
        path: text
        for path, text in working.items()
        if original.get(path) != text
    }
    deletions = sorted(path for path in deleted if path in original)
    return updates, deletions


def edit_prompt(current_prompt: str, user_message: str) -> str:
    """Single-file fallback used by tests; prefer edit_agent_files."""
    updates, _deletions = edit_agent_files({"prompt.md": current_prompt}, user_message, selected_path="prompt.md")
    return updates.get("prompt.md", current_prompt)
