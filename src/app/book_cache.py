"""Disk cache for Source Viewer reference indexes and version diffs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from symptom_detection.paths import BACKEND_ROOT

BOOK_VIEWER_CACHE_DIR = BACKEND_ROOT / "data" / "generated" / "book_viewer_cache"
REFERENCES_CACHE_DIR = BOOK_VIEWER_CACHE_DIR / "references"
DOCUMENT_DIFF_CACHE_DIR = BOOK_VIEWER_CACHE_DIR / "document_diff"
CACHE_NAME = "book_viewer"
CACHE_INPUTS = frozenset({"literature"})


def safe_cache_component(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(value))
    return cleaned.strip("._") or "unknown"


def references_cache_path(file_name: str, version: str) -> Path:
    return REFERENCES_CACHE_DIR / safe_cache_component(file_name) / f"{safe_cache_component(version)}.json"


def document_diff_cache_path(file_name: str, left_version: str, right_version: str) -> Path:
    pair = f"{safe_cache_component(left_version)}__{safe_cache_component(right_version)}.json"
    return DOCUMENT_DIFF_CACHE_DIR / safe_cache_component(file_name) / pair


def read_json_cache(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def write_json_cache(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        return


def source_mtime(path: Path) -> float:
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return 0.0
