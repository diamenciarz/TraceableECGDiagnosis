"""Scan literature packages for book_documents.jsonl files."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ecgpipeline.paths import LITERATURE_ROOT
from literature.packages import load_preferred_versions, pick_preferred_version
from symptom_detection.paths import BOOK_DOCUMENTS_FILENAME

_VERSION_RE = re.compile(r"^V(\d+)(?:_(.*))?$", re.IGNORECASE)
_SOURCE_SPLIT = 2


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


def parse_source_id(source_id: str) -> tuple[str, str, int] | None:
    text = str(source_id).strip()
    if not text or text == "-1":
        return None
    parts = text.rsplit("/", _SOURCE_SPLIT)
    if len(parts) != 3:
        return None
    file_name, version, index_text = parts
    if not file_name or not _VERSION_RE.match(version):
        return None
    try:
        return file_name, version, int(index_text)
    except ValueError:
        return None


def scan_corpus(documents_root: Path | None = None) -> list[CorpusFile]:
    root = Path(documents_root) if documents_root is not None else LITERATURE_ROOT
    files: list[CorpusFile] = []
    if not root.exists():
        return files
    preferred = load_preferred_versions()
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        generated = child / "generated_documents"
        if not generated.is_dir():
            continue
        versions: list[str] = []
        for version_dir in generated.iterdir():
            if version_dir.is_dir() and (version_dir / BOOK_DOCUMENTS_FILENAME).is_file():
                if _VERSION_RE.match(version_dir.name):
                    versions.append(version_dir.name)
        if not versions:
            continue
        versions.sort(
            key=lambda name: (
                int(_VERSION_RE.match(name).group(1)),  # type: ignore[union-attr]
                _VERSION_RE.match(name).group(2) or "",  # type: ignore[union-attr]
            )
        )
        latest = pick_preferred_version(child.name, versions, preferred)
        files.append(
            CorpusFile(
                name=child.name,
                latest_version=latest,
                versions=tuple(versions),
                jsonl_path=generated / latest / BOOK_DOCUMENTS_FILENAME,
            )
        )
    return files


def load_jsonl(jsonl_path: Path, file_name: str, version: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not jsonl_path.is_file():
        return rows
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            metadata = dict(record.get("metadata") or {})
            metadata["file_name"] = file_name
            metadata["version"] = version
            metadata["virtual_path"] = f"data/{file_name}"
            metadata["source_id"] = f"{file_name}/{version}/{int(metadata.get('index', 0))}"
            rows.append({"metadata": metadata, "page_content": str(record.get("page_content", ""))})
    return rows


def load_record(documents_root: Path, source_id: str) -> dict[str, Any] | None:
    parsed = parse_source_id(source_id)
    if parsed is None:
        return None
    file_name, version, section_index = parsed
    jsonl = documents_root / file_name / "generated_documents" / version / BOOK_DOCUMENTS_FILENAME
    for record in load_jsonl(jsonl, file_name, version):
        if int(record["metadata"].get("index", -1)) == section_index:
            return record
    return None
