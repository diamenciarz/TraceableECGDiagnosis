"""Stable document identities for case reads and mapping artifacts.

Duplicate display names must not collapse to one document. The id is internal.
The display name stays on the record.
"""

from __future__ import annotations

import hashlib
from typing import Any

from ecgpipeline.canonical_json import canonical_json


def document_text(item: dict[str, Any]) -> str:
    for key in ("text", "body", "content"):
        value = item.get(key)
        if value is not None:
            return str(value)
    return ""


def stable_document_id(item: dict[str, Any], ordinal: int) -> str:
    """Unique id. An explicit ``document_id`` wins; otherwise content plus ordinal."""
    explicit = str(item.get("document_id") or item.get("id") or "").strip()
    if explicit and not explicit.lower().startswith("doc-auto-"):
        return explicit
    payload = {
        "name": str(item.get("name") or ""),
        "link": str(item.get("link") or ""),
        "text": document_text(item),
        "ordinal": int(ordinal),
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:20]
    return f"doc-{digest}"


def assign_document_ids(documents: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Copy documents, giving each a stable id. Later duplicates do not replace earlier ones."""
    out: list[dict[str, Any]] = []
    used: set[str] = set()
    for ordinal, item in enumerate(documents or []):
        if not isinstance(item, dict):
            continue
        row = dict(item)
        ident = stable_document_id(row, ordinal)
        if ident in used:
            ident = f"{ident}-{ordinal}"
        used.add(ident)
        row["document_id"] = ident
        row["text"] = document_text(row)
        out.append(row)
    return out
