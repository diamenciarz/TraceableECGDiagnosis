"""Scan literature packages for JSONL files.

Layout:

    <DOCUMENTS_ROOT>/<file_name>/generated_documents/<version>/book_documents.jsonl

``latest_version`` on a catalog file is the **operator-selected** edition
(Source Selection), falling back to the highest ``Vn`` on disk. Older and
newer stored editions remain openable via ``list_versions`` / ``get_sections``.
Graph citations stamp the version used: ``<file_name>/<version>/<section_index>``.

A forked run classifies each file against the parent ``source_catalog.json``
as ``new``, ``updated``, or ``existing``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from langchain_core.documents import Document

from graph_building.paths import (
    BOOK_DOCUMENTS_FILENAME,
    DOCUMENTS_ROOT,
    default_documents_root,
)
from graph_building.source_selection import (
    SelectionError,
    SourceSelection,
    allowed_indices,
    current_selection,
)
from literature.packages import (
    load_builder_enabled_sources,
    load_preferred_versions,
    pick_preferred_version,
)

_VERSION_RE = re.compile(r"^V(\d+)(?:_(.*))?$", re.IGNORECASE)


@dataclass(frozen=True)
class CorpusFile:
    name: str
    latest_version: str
    versions: tuple[str, ...]
    jsonl_path: Path

    @property
    def virtual_path(self) -> str:
        return f"data/{self.name}"

    def jsonl_for_version(self, version: str) -> Path:
        return self.jsonl_path.parent.parent / version / BOOK_DOCUMENTS_FILENAME


@dataclass
class SourceCatalog:
    documents_root: Path
    files: list[CorpusFile] = field(default_factory=list)

    def by_name(self, name: str) -> CorpusFile | None:
        key = name.strip().removeprefix("data/").strip("/")
        for item in self.files:
            if item.name == key:
                return item
        return None

    def to_json(self) -> dict[str, Any]:
        return {
            "documents_root": str(self.documents_root),
            "files": [
                {
                    "name": item.name,
                    "virtual_path": item.virtual_path,
                    "latest_version": item.latest_version,
                    "versions": list(item.versions),
                    "jsonl_path": str(item.jsonl_path),
                }
                for item in self.files
            ],
        }


def _version_key(name: str) -> tuple[int, str]:
    match = _VERSION_RE.match(name)
    if not match:
        return (10**9, name)
    return int(match.group(1)), match.group(2) or ""


def snapshot_builder_selection(documents_root: Path | None = None) -> list[dict[str, Any]]:
    """Enabled sources and versions from UI prefs, each with every section index listed.

    No cut is given here, so the explicit list of every index is written: the hash of
    the selection still covers exactly what the run may read.
    """
    root = Path(documents_root) if documents_root is not None else default_documents_root()
    catalog = scan_corpus(root, apply_run_filter=False)
    enabled = load_builder_enabled_sources()
    rows: list[dict[str, Any]] = []
    for item in catalog.files:
        if enabled is not None and item.name not in enabled:
            continue
        if not item.latest_version:
            continue
        rows.append(with_every_section({"name": item.name, "version": item.latest_version}, root))
    return rows


def package_section_indices(jsonl_path: Path) -> set[int]:
    """Every section index in one package version, read without any run filter."""
    from literature.sections import SCANNED_SECTIONS_FILENAME

    found: set[int] = set()
    for item in (Path(jsonl_path), Path(jsonl_path).with_name(SCANNED_SECTIONS_FILENAME)):
        if not item.is_file():
            continue
        with item.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    found.add(int((json.loads(line).get("metadata") or {}).get("index", 0)))
    return found


def check_selection_indices(selection: SourceSelection, documents_root: Path) -> None:
    """Every listed index must exist in its package. Unknown ones raise SelectionError."""
    for row in selection.rows:
        jsonl = Path(documents_root) / row.name / "generated_documents" / row.version / BOOK_DOCUMENTS_FILENAME
        where = f"{selection.path}: {row.name}/{row.version}"
        if not jsonl.is_file():
            raise SelectionError(f"{where}: has no book_documents.jsonl")
        unknown = [index for index in row.sections if index not in package_section_indices(jsonl)]
        if unknown:
            raise SelectionError(f"{where}.sections: unknown indices {unknown}")


def with_every_section(row: dict[str, Any], documents_root: Path) -> dict[str, Any]:
    """Copy of a selection row that lists every section index of its package version."""
    jsonl = Path(documents_root) / row["name"] / "generated_documents" / row["version"] / BOOK_DOCUMENTS_FILENAME
    return {**row, "sections": sorted(package_section_indices(jsonl))}


def scan_corpus(
    documents_root: Path | None = None,
    *,
    apply_run_filter: bool = True,
) -> SourceCatalog:
    root = Path(documents_root) if documents_root is not None else default_documents_root()
    catalog = SourceCatalog(documents_root=root)
    if not root.exists():
        return catalog

    preferred = load_preferred_versions()
    selection = current_selection() if apply_run_filter else None
    enabled = selection.names if selection is not None else None
    if selection is not None:
        preferred = {
            **preferred,
            **{name: max(selection.versions_of(name), key=_version_key) for name in selection.names},
        }
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        if enabled is not None and child.name not in enabled:
            continue
        generated = child / "generated_documents"
        if not generated.is_dir():
            continue
        versions: list[str] = []
        for version_dir in generated.iterdir():
            if not version_dir.is_dir():
                continue
            if not (version_dir / BOOK_DOCUMENTS_FILENAME).is_file():
                continue
            if not _VERSION_RE.match(version_dir.name):
                continue
            if selection is not None and version_dir.name not in selection.versions_of(child.name):
                continue
            versions.append(version_dir.name)
        if not versions:
            continue
        versions.sort(key=_version_key)
        latest = pick_preferred_version(child.name, versions, preferred)
        catalog.files.append(
            CorpusFile(
                name=child.name,
                latest_version=latest,
                versions=tuple(versions),
                jsonl_path=generated / latest / BOOK_DOCUMENTS_FILENAME,
            )
        )
    return catalog


def _append_jsonl_sections(
    documents: list[Document],
    jsonl_path: Path,
    *,
    file_name: str,
    version: str,
) -> None:
    if not jsonl_path.is_file():
        return
    allowed = allowed_indices(file_name, version)
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            metadata = dict(record.get("metadata") or {})
            if allowed is not None and int(metadata.get("index", 0)) not in allowed:
                continue
            metadata["file_name"] = file_name
            metadata["version"] = version
            metadata["virtual_path"] = f"data/{file_name}"
            metadata["source_id"] = f"{file_name}/{version}/{int(metadata.get('index', 0))}"
            documents.append(
                Document(page_content=str(record.get("page_content", "")), metadata=metadata)
            )


def load_jsonl_sections(
    jsonl_path: Path,
    *,
    file_name: str,
    version: str,
) -> list[Document]:
    documents: list[Document] = []
    _append_jsonl_sections(documents, jsonl_path, file_name=file_name, version=version)
    if jsonl_path.name == str(BOOK_DOCUMENTS_FILENAME):
        from literature.sections import SCANNED_SECTIONS_FILENAME

        _append_jsonl_sections(
            documents,
            jsonl_path.with_name(SCANNED_SECTIONS_FILENAME),
            file_name=file_name,
            version=version,
        )
    if documents:
        from literature.sections import attach_document_metadata, package_dir_from_version

        attach_document_metadata(
            documents,
            package_dir=package_dir_from_version(jsonl_path.parent),
            file_name=file_name,
            extractor_version=version,
            version_dir=jsonl_path.parent,
        )
    return documents


def content_word_count(text: str) -> int:
    """Whitespace-separated tokens of section body text. Empty body is 0."""
    body = str(text or "")
    if not body.strip():
        return 0
    return len(body.split())


def edition_word_stats(documents: Iterable[Document]) -> tuple[int, int]:
    """Return (content_sections, words) for these section bodies."""
    content = 0
    words = 0
    for document in documents:
        count = content_word_count(getattr(document, "page_content", "") or "")
        words += count
        if count:
            content += 1
    return content, words


def compact_corpus_summary(
    catalog: SourceCatalog | None = None,
    documents: list[Document] | None = None,
    file_status: dict[str, Any] | None = None,
) -> str:
    """One line per file: current (selected) version, section count, and words. No titles."""
    cat = catalog if catalog is not None else scan_corpus()
    docs = documents if documents is not None else load_latest_sections(cat)
    counts: dict[str, int] = {}
    content_counts: dict[str, int] = {}
    word_counts: dict[str, int] = {}
    for document in docs:
        name = str(document.metadata.get("file_name") or "")
        counts[name] = counts.get(name, 0) + 1
        count = content_word_count(document.page_content or "")
        word_counts[name] = word_counts.get(name, 0) + count
        if count:
            content_counts[name] = content_counts.get(name, 0) + 1
    lines: list[str] = []
    for item in cat.files:
        status = ((file_status or {}).get(item.name) or {}).get("status")
        extra = f" status={status}" if status else ""
        n = counts.get(item.name, 0)
        c = content_counts.get(item.name, 0)
        words = word_counts.get(item.name, 0)
        lines.append(
            f"- {item.name} current={item.latest_version} sections={n} "
            f"with_content={c} words={words}{extra}"
        )
    return "\n".join(lines) if lines else "No literature files."


def load_latest_sections(catalog: SourceCatalog | None = None) -> list[Document]:
    cat = catalog if catalog is not None else scan_corpus()
    documents: list[Document] = []
    for item in cat.files:
        documents.extend(
            load_jsonl_sections(item.jsonl_path, file_name=item.name, version=item.latest_version)
        )
    return documents


def load_section_by_source_id(
    source_id: str,
    catalog: SourceCatalog | None = None,
) -> Document | None:
    from graph_building.sources import parse_source_id

    parsed = parse_source_id(source_id)
    if parsed is None:
        return None
    file_name, version, section_index = parsed
    cat = catalog if catalog is not None else scan_corpus()
    item = cat.by_name(file_name)
    if item is None:
        jsonl = cat.documents_root / file_name / "generated_documents" / version / BOOK_DOCUMENTS_FILENAME
    else:
        jsonl = item.jsonl_for_version(version)
    for document in load_jsonl_sections(jsonl, file_name=file_name, version=version):
        if int(document.metadata.get("index", -1)) == section_index:
            return document
    return None


def load_parent_catalog(parent_run_path: Path) -> dict[str, Any] | None:
    from graph_building.paths import SOURCE_CATALOG_FILENAME

    path = Path(parent_run_path) / SOURCE_CATALOG_FILENAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def classify_file_status(
    catalog: SourceCatalog,
    parent_catalog: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Mark each corpus file as new, updated, or existing relative to a parent run."""
    parent_versions: dict[str, str] = {}
    if parent_catalog:
        for row in parent_catalog.get("files") or []:
            name = str(row.get("name") or "")
            if name:
                parent_versions[name] = str(row.get("latest_version") or "")

    statuses: dict[str, dict[str, Any]] = {}
    for item in catalog.files:
        parent_version = parent_versions.get(item.name)
        if parent_version is None:
            status = "new"
        elif parent_version != item.latest_version:
            status = "updated"
        else:
            status = "existing"
        statuses[item.name] = {
            "status": status,
            "latest_version": item.latest_version,
            "parent_version": parent_version,
            "available_versions": list(item.versions),
            "virtual_path": item.virtual_path,
        }
    return statuses


def extract_file_names(file_status: dict[str, dict[str, Any]] | None) -> set[str] | None:
    """File names the agent should treat as work to extract. None = all (from scratch)."""
    if not file_status:
        return None
    names = {
        name
        for name, info in file_status.items()
        if info.get("status") in {"new", "updated"}
    }
    return names


def format_section_header(document: Document) -> str:
    """Header the builder sees for one section, including year and document type."""
    meta = document.metadata
    year = meta.get("year")
    document_type = meta.get("document_type")
    source_version = meta.get("source_version")
    start = meta.get("page_start")
    if start is None:
        start = meta.get("start_page")
    end = meta.get("page_end")
    if start is None and end is None:
        pages = "null"
    elif end is None or end == start:
        pages = str(start)
    else:
        pages = f"{start}-{end}"
    kinds = meta.get("span_kinds")
    if isinstance(kinds, (list, tuple)) and kinds:
        spans = ", ".join(str(kind) for kind in kinds)
    else:
        spans = "none"
    heading = str(meta.get("heading_path") or "")
    return "\n".join(
        [
            f"{meta.get('virtual_path', '')}  source={meta.get('source_id', '')}",
            f"Title: {meta.get('title', '')} | section_index: {meta.get('index', '')}",
            (
                f"Year: {'null' if year is None else year}"
                f" | document_type: {document_type or 'null'}"
                f" | source_version: {source_version or 'null'}"
            ),
            f"Pages: {pages} | spans: {spans}"
            + (f" | table_number: {meta['table_number']}" if meta.get("table_number") else "")
            + (f" | figure_number: {meta['figure_number']}" if meta.get("figure_number") else ""),
            f"Heading: {heading}",
        ]
    )
