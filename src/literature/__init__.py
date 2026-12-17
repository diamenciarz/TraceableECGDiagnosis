from __future__ import annotations

from typing import Any

from literature.packages import discover_packages

__all__ = [
    "build_all_documents",
    "build_version",
    "discover_packages",
    "ingest_scanned_pages",
    "load_sections",
    "load_source_metadata",
]


def __getattr__(name: str) -> Any:
    if name in {"build_all_documents", "build_version"}:
        from literature.pipeline import build_all_documents, build_version

        return build_all_documents if name == "build_all_documents" else build_version
    if name == "load_source_metadata":
        from literature.source_metadata import load_source_metadata

        return load_source_metadata
    if name == "load_sections":
        from literature.sections import load_sections

        return load_sections
    if name == "ingest_scanned_pages":
        from literature.scanned import ingest_scanned_pages

        return ingest_scanned_pages
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
