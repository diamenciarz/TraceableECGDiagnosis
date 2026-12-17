"""Look up standard ECG statements from a package data file (V8).

The file path is set in the agent config. A missing or empty file is a
miss, not an error that stops the run. Aliases are returned with the
file's ``aliases_reviewed`` flag.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from langchain_core.tools import tool

from ecgpipeline.paths import REPO_ROOT
from reasoning.errors import tool_error
from reasoning.turn_loop import package_dir

_ALIASES_UNREVIEWED = "kb_node_aliases are unreviewed candidate mappings; do not treat them as confirmed."


def statements_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = config.get("standard_statements") if isinstance(config, Mapping) else None
    return dict(raw) if isinstance(raw, Mapping) else {}


def resolve_statements_path(
    config: Mapping[str, Any] | None,
    *,
    agent_name: str = "",
) -> Path | None:
    spec = statements_config(config)
    raw = str(spec.get("path") or "").strip()
    if not raw:
        return None
    path = Path(raw)
    if path.is_absolute():
        return path
    if agent_name:
        packaged = package_dir(agent_name) / raw
        if packaged.is_file() or not (REPO_ROOT / raw).is_file():
            return packaged
    return REPO_ROOT / raw


def load_statements_file(path: Path | None) -> dict[str, Any]:
    """Return the file payload, or an empty catalog when the file is missing or unreadable."""
    empty = {
        "schema_version": 1,
        "source": "",
        "license": "",
        "aliases_reviewed": False,
        "statements": [],
        "available": False,
    }
    if path is None:
        return dict(empty)
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError, TypeError):
        return dict(empty)
    if not isinstance(raw, dict):
        return dict(empty)
    rows = raw.get("statements")
    statements = [dict(item) for item in rows if isinstance(item, dict)] if isinstance(rows, list) else []
    return {
        "schema_version": raw.get("schema_version") or 1,
        "source": str(raw.get("source") or ""),
        "license": str(raw.get("license") or ""),
        "aliases_reviewed": bool(raw.get("aliases_reviewed")),
        "note": str(raw.get("note") or ""),
        "statements": statements,
        "available": True,
    }


def _haystack(row: Mapping[str, Any]) -> str:
    parts = [
        str(row.get("statement_id") or ""),
        str(row.get("category") or ""),
        str(row.get("statement_text") or ""),
    ]
    aliases = row.get("kb_node_aliases")
    if isinstance(aliases, list):
        parts.extend(str(item) for item in aliases if str(item).strip())
    return " ".join(parts).lower()


def lookup_statements(catalog: Mapping[str, Any], query: str) -> list[dict[str, Any]]:
    needle = str(query or "").strip()
    rows = [dict(item) for item in (catalog.get("statements") or []) if isinstance(item, dict)]
    if not needle:
        return []
    lower = needle.lower()
    exact: list[dict[str, Any]] = []
    alias_hits: list[dict[str, Any]] = []
    text_hits: list[dict[str, Any]] = []
    for row in rows:
        statement_id = str(row.get("statement_id") or "").strip()
        aliases = [
            str(item).strip()
            for item in (row.get("kb_node_aliases") or [])
            if str(item).strip()
        ]
        if statement_id.lower() == lower:
            exact.append(row)
            continue
        if any(alias.lower() == lower for alias in aliases):
            alias_hits.append(row)
            continue
        if lower in _haystack(row):
            text_hits.append(row)
    return exact or alias_hits or text_hits


def format_lookup_result(catalog: Mapping[str, Any], query: str) -> dict[str, Any]:
    reviewed = bool(catalog.get("aliases_reviewed"))
    matches = []
    for row in lookup_statements(catalog, query):
        item = {
            "statement_id": str(row.get("statement_id") or ""),
            "category": str(row.get("category") or ""),
            "statement_text": str(row.get("statement_text") or ""),
            "source_citation": str(row.get("source_citation") or ""),
        }
        aliases = [
            str(alias).strip()
            for alias in (row.get("kb_node_aliases") or [])
            if str(alias).strip()
        ]
        if aliases:
            item["kb_node_aliases"] = aliases
            item["aliases_reviewed"] = reviewed
            if not reviewed:
                item["aliases_note"] = _ALIASES_UNREVIEWED
        matches.append(item)
    payload: dict[str, Any] = {
        "query": str(query or "").strip(),
        "available": bool(catalog.get("available")),
        "aliases_reviewed": reviewed,
        "matches": matches,
    }
    if catalog.get("source"):
        payload["source"] = catalog.get("source")
    if catalog.get("license"):
        payload["license"] = catalog.get("license")
    if not catalog.get("available"):
        payload["note"] = "No statement file is available; use the KB node name."
    elif not matches:
        payload["note"] = "No statement matched; use the KB node name."
    elif not reviewed:
        payload["aliases_note"] = _ALIASES_UNREVIEWED
    return payload


def make_standard_statement_tool(
    *,
    config: Mapping[str, Any] | None,
    agent_name: str = "",
) -> Any:
    path = resolve_statements_path(config, agent_name=agent_name)

    @tool("standard_statement")
    def standard_statement(query: str) -> str:
        """Look up a standard ECG statement by id, alias, or wording.

        Prefer the returned statement text only when it clearly describes the
        finding. Otherwise use the KB node name. Aliases are candidate
        mappings; the result says when they are unreviewed.

        Example: {"query": "X"}
        """
        needle = str(query or "").strip()
        if not needle:
            return tool_error("query", "a statement id, alias, or wording is required", "(a short query)")
        catalog = load_statements_file(path)
        return json.dumps(format_lookup_result(catalog, needle), ensure_ascii=False)

    return standard_statement


__all__ = [
    "format_lookup_result",
    "load_statements_file",
    "lookup_statements",
    "make_standard_statement_tool",
    "resolve_statements_path",
    "statements_config",
]
