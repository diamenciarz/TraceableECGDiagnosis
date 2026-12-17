"""Bibliographic metadata for one literature package.

One ``source.json`` sits in ``data/literature/<package>/``. Section records do
not copy these fields; the section loader joins them when the builder reads.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jsonschema

SOURCE_METADATA_FILENAME = "source.json"

DOCUMENT_TYPES = (
    "guideline",
    "consensus_statement",
    "scientific_statement",
    "textbook",
    "review",
    "other",
)

_STRING_OR_NULL = {"anyOf": [{"type": "null"}, {"type": "string", "minLength": 1}]}

SOURCE_METADATA_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "source_id",
        "version",
        "title",
        "authors",
        "year",
        "edition",
        "document_type",
        "publisher",
    ],
    "properties": {
        "source_id": {"type": "string", "minLength": 1},
        "version": _STRING_OR_NULL,
        "title": _STRING_OR_NULL,
        "authors": {
            "anyOf": [
                {"type": "null"},
                {"type": "array", "items": {"type": "string", "minLength": 1}},
            ]
        },
        "year": {"type": ["integer", "null"]},
        "edition": _STRING_OR_NULL,
        "document_type": {
            "anyOf": [
                {"type": "null"},
                {"type": "string", "enum": list(DOCUMENT_TYPES)},
            ]
        },
        "publisher": _STRING_OR_NULL,
    },
}


class SourceMetadataError(ValueError):
    """``source.json`` is missing a required shape or fails the schema."""


@dataclass(frozen=True)
class SourceMetadata:
    source_id: str
    version: str | None
    title: str | None
    authors: tuple[str, ...] | None
    year: int | None
    edition: str | None
    document_type: str | None
    publisher: str | None
    path: Path | None = None

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("path", None)
        if self.authors is None:
            payload["authors"] = None
        else:
            payload["authors"] = list(self.authors)
        return payload


def metadata_path(package_dir: Path) -> Path:
    return Path(package_dir) / SOURCE_METADATA_FILENAME


def validate_source_metadata(payload: Any, *, path: Path | None = None) -> SourceMetadata:
    """Validate ``payload`` and return it. Raises ``SourceMetadataError``."""
    where = f" ({path})" if path is not None else ""
    try:
        jsonschema.validate(payload, SOURCE_METADATA_SCHEMA)
    except jsonschema.ValidationError as exc:
        raise SourceMetadataError(f"Invalid source metadata{where}: {exc.message}") from exc
    if not isinstance(payload, dict):
        raise SourceMetadataError(f"Invalid source metadata{where}: expected an object")
    authors = payload.get("authors")
    return SourceMetadata(
        source_id=str(payload["source_id"]),
        version=payload.get("version"),
        title=payload.get("title"),
        authors=None if authors is None else tuple(authors),
        year=payload.get("year"),
        edition=payload.get("edition"),
        document_type=payload.get("document_type"),
        publisher=payload.get("publisher"),
        path=path,
    )


def load_source_metadata(package_dir: Path) -> SourceMetadata | None:
    """Load ``source.json``. Missing file returns None; a broken file raises."""
    path = metadata_path(package_dir)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SourceMetadataError(f"Could not read {path}") from exc
    return validate_source_metadata(payload, path=path)
