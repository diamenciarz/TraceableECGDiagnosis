"""Normalize GraphBuilder `sources` to citation ids: file_name/version/section."""

from __future__ import annotations

import ast
import re
from typing import Any

from graph_building.paths import BUILTIN_SOURCE_ID

_VERSION_RE = re.compile(r"^V(\d+)(?:_(.*))?$", re.IGNORECASE)


def format_source_id(file_name: str, version: str, section_index: int) -> str:
    return f"{file_name}/{version}/{int(section_index)}"


def parse_source_id(source_id: str) -> tuple[str, str, int] | None:
    """Return (file_name, version, section_index) or None for builtin/invalid."""
    text = str(source_id).strip()
    if not text or text == BUILTIN_SOURCE_ID:
        return None
    parts = text.rsplit("/", 2)
    if len(parts) != 3:
        return None
    file_name, version, index_text = parts
    if not file_name or not _VERSION_RE.match(version):
        return None
    try:
        return file_name, version, int(index_text)
    except ValueError:
        return None


def section_identity(source_id: str) -> str:
    """Section id used for coverage matching.

    ``Book/v1/00`` and ``Book/V1/0`` are the same section. Anything that is
    not file/version/index is returned stripped, including ``-1`` and ``V1/4``.
    """
    text = str(source_id or "").strip()
    parsed = parse_source_id(text)
    if parsed is None:
        return text
    file_name, version, index = parsed
    return format_source_id(file_name, version.upper(), index)


def file_name_from_source(source_id: str) -> str:
    parsed = parse_source_id(str(source_id or ""))
    if parsed is None:
        return ""
    return str(parsed[0] or "")


def is_builtin_source(source_id: str) -> bool:
    return str(source_id).strip() == BUILTIN_SOURCE_ID


def coerce_sources(raw: Any) -> list[str]:
    """Coerce tool/LLM source payloads into citation id strings.

    Accepted:
    - ``-1`` / ``"-1"`` — builtin ECG feature nodes
    - ``"<file_name>/<version>/<section_index>"`` such as ``"Book/V1/12"``
    - a list of the above
    - GraphML ``repr()`` of a list
    """
    if raw is None:
        return []

    if isinstance(raw, bool):
        return [BUILTIN_SOURCE_ID] if not raw else []

    if isinstance(raw, int):
        if raw < 0:
            return [BUILTIN_SOURCE_ID]
        return [str(raw)]

    if isinstance(raw, float) and raw.is_integer():
        return coerce_sources(int(raw))

    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text == BUILTIN_SOURCE_ID:
            return [BUILTIN_SOURCE_ID]
        parsed = parse_source_id(text)
        if parsed is not None:
            return [format_source_id(*parsed)]
        if text.lstrip("-").isdigit():
            return coerce_sources(int(text))
        try:
            decoded = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            if (
                "," in text
                and not text.startswith("[")
                and not text.startswith("{")
                and not text.startswith("(")
            ):
                return [part.strip() for part in text.split(",") if part.strip()]
            return [text]
        if isinstance(decoded, (list, tuple, set, int)):
            return coerce_sources(decoded)
        return [text]

    if isinstance(raw, (list, tuple, set)):
        out: list[str] = []
        seen: set[str] = set()
        for item in raw:
            for source in coerce_sources(item):
                if source not in seen:
                    seen.add(source)
                    out.append(source)
        return out

    return [str(raw)]


def union_sources(*groups: Any) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for group in groups:
        for source in coerce_sources(group):
            if source not in seen:
                seen.add(source)
                ordered.append(source)
    return ordered
