"""Schema for typed node-history entries.

Low-level operations stay in ``events``. A typed entry lists the operation
ids it caused. The schema rejects agent and role fields: history does not
record who made a change.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import jsonschema

from kb.node_history import ACTOR_KEYS, ENTRY_TYPES
from literature.sections import SPAN_KINDS

# Same set as GraphBuilder.CANONICAL_RELATIONSHIPS. Duplicated so this module
# does not import the graph builder.
EDGE_RELATIONSHIPS = ("derived_from", "triggers", "results_in", "qualifies", "subtype_of")

_ENTRY_ID = {"type": "string", "pattern": "^h[1-9][0-9]*$"}
_OP_ID = {"type": "string", "pattern": "^e[1-9][0-9]*$"}
_TEXT = {"type": "string", "minLength": 1}

_SPAN_KIND = {
    "type": "string",
    "enum": list(SPAN_KINDS),
}
_OFFSET = {"type": "integer", "minimum": 0}

_QUOTE = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "text",
        "source_id",
        "source_version",
        "section_id",
        "section",
        "start",
        "end",
        "span_kind",
    ],
    "properties": {
        "text": _TEXT,
        "source_id": _TEXT,
        "source_version": _TEXT,
        "section_id": _TEXT,
        "section": _TEXT,
        "start": _OFFSET,
        "end": _OFFSET,
        "span_kind": _SPAN_KIND,
        "page": {"type": "integer"},
        "table_number": {"type": "string"},
        "figure_number": {"type": "string"},
        "states_certainty": {"type": "boolean"},
        "stated_figures": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "value"],
                "properties": {"label": {"type": "string"}, "value": {"type": "string"}},
            },
        },
    },
}

_SOURCE_VERSION = {
    "type": "object",
    "additionalProperties": False,
    "required": ["source_id", "version"],
    "properties": {"source_id": _TEXT, "version": _TEXT},
}

_BUILDER_VERSION = {
    "type": "object",
    "additionalProperties": False,
    "required": ["commit", "dirty"],
    "properties": {
        "commit": {"type": ["string", "null"]},
        "dirty": {"type": ["boolean", "null"]},
    },
}

_EDGE = {
    "type": "object",
    "additionalProperties": False,
    "required": ["from", "to", "relationship"],
    "properties": {
        "from": _TEXT,
        "to": _TEXT,
        "relationship": {"type": "string", "enum": list(EDGE_RELATIONSHIPS)},
    },
}

_ONE_KEPT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["kind", "criterion", "quote_index"],
    "properties": {
        "kind": {"const": "one_kept"},
        "criterion": _TEXT,
        "quote_index": {"type": "integer", "minimum": 0},
    },
}

_KEPT_ITEM = {
    "type": "object",
    "additionalProperties": False,
    "required": ["criterion", "conditions", "quote_index"],
    "properties": {
        "criterion": _TEXT,
        "conditions": _TEXT,
        "quote_index": {"type": "integer", "minimum": 0},
    },
}

_SEVERAL_KEPT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["kind", "kept"],
    "properties": {
        "kind": {"const": "several_kept"},
        "kept": {"type": "array", "minItems": 2, "items": _KEPT_ITEM},
    },
}

_COMMON_PROPS: dict[str, Any] = {
    "entry_id": _ENTRY_ID,
    "at": _TEXT,
    "run_id": _TEXT,
    "builder_version": _BUILDER_VERSION,
    "source_versions": {"type": "array", "minItems": 1, "items": _SOURCE_VERSION},
    "operations": {"type": "array", "minItems": 1, "items": _OP_ID},
    "tool": _TEXT,
    "node": _TEXT,
}

_COMMON_REQUIRED = [
    "entry_id",
    "type",
    "at",
    "run_id",
    "builder_version",
    "source_versions",
    "operations",
    "tool",
    "node",
    "quotes",
]


def _quotes(minimum: int, maximum: int | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "array", "minItems": minimum, "items": _QUOTE}
    if maximum is not None:
        schema["maxItems"] = maximum
    return schema


def _branch(
    type_name: str,
    *,
    quote_min: int,
    quote_max: int | None = None,
    extra_required: list[str] | None = None,
    extra_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    properties = dict(_COMMON_PROPS)
    properties["type"] = {"const": type_name}
    properties["quotes"] = _quotes(quote_min, quote_max)
    properties.update(extra_props or {})
    return {
        "type": "object",
        "additionalProperties": False,
        "required": _COMMON_REQUIRED + list(extra_required or []),
        "properties": properties,
    }


_FIELD = {"type": "string", "enum": ["description", "formula", "text"]}

ENTRY_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "oneOf": [
        _branch(
            "source_conflict_resolved",
            quote_min=2,
            extra_required=["outcome", "reason"],
            extra_props={
                "outcome": {"oneOf": [_ONE_KEPT, _SEVERAL_KEPT]},
                "reason": _TEXT,
            },
        ),
        _branch("citation_added", quote_min=1),
        _branch(
            "criterion_refined",
            quote_min=1,
            extra_required=["field", "old", "new"],
            extra_props={"field": _FIELD, "old": _TEXT, "new": _TEXT},
        ),
        _branch(
            "split",
            quote_min=1,
            extra_required=["new_nodes"],
            extra_props={
                "new_nodes": {
                    "type": "array",
                    "minItems": 2,
                    "uniqueItems": True,
                    "items": _TEXT,
                }
            },
        ),
        _branch(
            "merged",
            quote_min=1,
            extra_required=["removed_nodes"],
            extra_props={
                "removed_nodes": {"type": "array", "minItems": 1, "uniqueItems": True, "items": _TEXT}
            },
        ),
        _branch(
            "edition_superseded",
            quote_min=2,
            quote_max=2,
            extra_required=["wording"],
            extra_props={"wording": {"type": "string", "enum": ["unchanged", "reworded"]}},
        ),
        _branch(
            "global_rule_applied",
            quote_min=1,
            extra_required=["rule_id", "field", "old", "new"],
            extra_props={"rule_id": _TEXT, "field": _FIELD, "old": _TEXT, "new": _TEXT},
        ),
        _branch(
            "edge_from_cross_reference",
            quote_min=2,
            quote_max=2,
            extra_required=["edge"],
            extra_props={"edge": _EDGE},
        ),
        _branch(
            "inference_reviewed",
            quote_min=0,
            extra_required=["review"],
            extra_props={
                "review": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["verdict", "reason", "worker_id"],
                    "properties": {
                        "verdict": _TEXT,
                        "reason": _TEXT,
                        "worker_id": _TEXT,
                    },
                }
            },
        ),
    ],
}


class HistorySchemaError(ValueError):
    """A typed history entry does not match the schema."""


def _actor_keys(value: Any, found: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ACTOR_KEYS:
                found.add(str(key))
            _actor_keys(item, found)
    elif isinstance(value, list):
        for item in value:
            _actor_keys(item, found)


def _bad_index(value: Any) -> bool:
    return isinstance(value, bool) or not isinstance(value, int) or value < 0


def _check_entry(entry: dict[str, Any]) -> None:
    quotes = entry.get("quotes")
    if not isinstance(quotes, list):
        return
    versions = {
        (row.get("source_id"), row.get("version"))
        for row in entry.get("source_versions") or []
        if isinstance(row, dict)
    }
    for quote in quotes:
        if not isinstance(quote, dict):
            continue
        pair = (quote.get("source_id"), quote.get("source_version"))
        if pair not in versions:
            raise HistorySchemaError(
                "source_versions must include every quote's source_id and source_version"
            )
        start = quote.get("start")
        end = quote.get("end")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or end <= start
        ):
            raise HistorySchemaError(
                "quote end is exclusive and must be greater than start"
            )
    kind = entry.get("type")
    if kind == "source_conflict_resolved":
        outcome = entry.get("outcome")
        if not isinstance(outcome, dict):
            return
        if outcome.get("kind") == "one_kept":
            index = outcome.get("quote_index")
            if _bad_index(index) or index >= len(quotes):
                raise HistorySchemaError("quote_index is outside quotes")
        elif outcome.get("kind") == "several_kept":
            seen: set[int] = set()
            criteria: list[str] = []
            conditions: list[str] = []
            for item in outcome.get("kept") or []:
                if not isinstance(item, dict):
                    raise HistorySchemaError("kept items must be objects")
                index = item.get("quote_index")
                if _bad_index(index) or index >= len(quotes) or index in seen:
                    raise HistorySchemaError(
                        "kept quote_index values must be distinct and inside quotes"
                    )
                seen.add(index)
                criteria.append(str(item.get("criterion") or "").strip())
                conditions.append(str(item.get("conditions") or "").strip())
            if len(set(criteria)) != 1:
                raise HistorySchemaError(
                    "several_kept requires one shared formula. "
                    "Split different formulas into separate rules."
                )
            if len(conditions) != len(set(conditions)):
                raise HistorySchemaError(
                    "several_kept requires different conditions for the same formula."
                )
    elif kind == "edition_superseded" and len(quotes) == 2:
        old = quotes[0].get("text") if isinstance(quotes[0], dict) else None
        new = quotes[1].get("text") if isinstance(quotes[1], dict) else None
        wording = entry.get("wording")
        if wording == "unchanged" and old != new:
            raise HistorySchemaError("unchanged edition requires the same quote text")
        if wording == "reworded" and old == new:
            raise HistorySchemaError("reworded edition requires a different quote text")
    elif kind in {"criterion_refined", "global_rule_applied"}:
        if entry.get("old") == entry.get("new"):
            raise HistorySchemaError("old and new must differ")
    elif kind == "split":
        nodes = [str(item) for item in entry.get("new_nodes") or []]
        if str(entry.get("node") or "") in nodes or len(set(nodes)) != len(nodes):
            raise HistorySchemaError(
                "new_nodes must be unique and must not include the original node"
            )
    elif kind == "merged":
        removed = [str(item) for item in entry.get("removed_nodes") or []]
        if str(entry.get("node") or "") in removed:
            raise HistorySchemaError("removed_nodes must not include the surviving node")
    elif kind == "edge_from_cross_reference":
        edge = entry.get("edge")
        if isinstance(edge, dict) and str(edge.get("from") or "") != str(entry.get("node") or ""):
            raise HistorySchemaError("edge.from must match node")


def _type_names() -> list[str]:
    return [str(branch["properties"]["type"]["const"]) for branch in ENTRY_SCHEMA["oneOf"]]


def _keys(instance: Any, schema: dict[str, Any]) -> str:
    allowed = set((schema.get("properties") or {}).keys())
    extra = sorted(str(key) for key in instance if key not in allowed) if isinstance(instance, dict) else []
    return ", ".join(extra)


def _why(error: jsonschema.ValidationError) -> str:
    """The failing keyword in words. Never the instance: it may hold quote text."""
    keyword = str(error.validator)
    schema = error.schema if isinstance(error.schema, dict) else {}
    if keyword == "additionalProperties":
        return f"unexpected key(s): {_keys(error.instance, schema)}"
    if keyword == "required":
        missing = [key for key in (error.validator_value or []) if key not in (error.instance or {})]
        return f"missing required key: {', '.join(str(key) for key in missing)}"
    if keyword == "enum":
        return "must be one of: " + ", ".join(str(item) for item in error.validator_value)
    if keyword == "const":
        return f"must be {error.validator_value}"
    if keyword == "type":
        wanted = error.validator_value
        wanted = " or ".join(wanted) if isinstance(wanted, list) else str(wanted)
        return f"must be {wanted}, got {type(error.instance).__name__}"
    if keyword in {"minItems", "minLength", "minimum"}:
        return f"needs at least {error.validator_value}"
    return f"fails {keyword}"


def _schema_message(entry: dict[str, Any]) -> str | None:
    """``<path>: <why>`` for the first failure, or None when the entry matches."""
    names = _type_names()
    kind = entry.get("type")
    branch = next(
        (item for item in ENTRY_SCHEMA["oneOf"] if item["properties"]["type"]["const"] == kind),
        None,
    )
    if branch is None:
        return f"type: {kind} is not one of {', '.join(names)}"
    errors = sorted(
        jsonschema.Draft202012Validator(branch).iter_errors(entry),
        key=lambda item: len(item.absolute_path),
    )
    if not errors:
        return None
    error = errors[0]
    path = "/".join(str(part) for part in error.absolute_path)
    return f"{path}: {_why(error)}" if path else _why(error)


def validate_entry(entry: Any) -> dict[str, Any]:
    """Validate one typed entry. Return it when it matches."""
    if not isinstance(entry, dict):
        raise HistorySchemaError("history entry must be an object")
    found: set[str] = set()
    _actor_keys(entry, found)
    if found:
        names = ", ".join(sorted(found))
        raise HistorySchemaError(f"history entry must not record {names}")
    message = _schema_message(entry)
    if message is not None:
        raise HistorySchemaError(message)
    _check_entry(entry)
    return entry


def preview_entry(body: dict[str, Any]) -> dict[str, Any]:
    """Validate an entry body before the graph changes.

    Fills stable-shaped placeholders for the id, clock, run, and git fields
    that ``record_entry`` writes. Does not mutate ``body``.
    """
    entry = {
        key: value
        for key, value in body.items()
        if key not in {"entry_id", "at", "run_id", "builder_version", "operations"}
    }
    entry["entry_id"] = "h1"
    entry["at"] = "2000-01-01T00:00:00+00:00"
    entry["run_id"] = "preview"
    entry["builder_version"] = {"commit": None, "dirty": None}
    entry["operations"] = ["e1"]
    return validate_entry(entry)


def source_versions_for(quotes: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Distinct literature source id and version pairs, quote order preserved."""
    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, str]] = []
    for quote in quotes:
        source_id = str(quote.get("source_id") or "").strip()
        version = str(quote.get("source_version") or "").strip()
        if not source_id or not version:
            continue
        key = (source_id, version)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"source_id": source_id, "version": version})
    return rows


def provenance_deltas(
    entry: dict[str, Any],
    *,
    credit_sources: Collection[str] | None = None,
) -> list[tuple[str, str, str]]:
    """``(source_id, version, counter)`` once per literature source on this entry.

    ``provenance.json`` is keyed by source id, so two versions of one source
    must not double-count one change. The version kept is the last one listed,
    which is the version a quote moved to. An unchanged edition move
    increments nothing. A cross-reference edge has no counter.
    ``nodes_created`` is not incremented here.

    ``conflicts_resolved`` is counted only for ``credit_sources``, the literature
    sources being integrated. When that list is omitted or empty, a conflict
    increments nothing here. An empty list means every quoted section was
    already cited; the history log counts that resolution on the run manifest.
    The entry itself still lists every source.
    """
    kind = str(entry.get("type") or "")
    counter = ""
    if kind == "source_conflict_resolved":
        counter = "conflicts_resolved"
    elif kind == "citation_added":
        counter = "nodes_recited"
    elif kind == "merged":
        counter = "nodes_merged"
    elif kind in {"criterion_refined", "split", "global_rule_applied"}:
        counter = "nodes_content_changed"
    elif kind == "edition_superseded" and entry.get("wording") == "reworded":
        counter = "nodes_content_changed"
    if not counter:
        return []
    rows: list[tuple[str, str, str]] = []
    index_by_source: dict[str, int] = {}
    for item in entry.get("source_versions") or []:
        if not isinstance(item, dict):
            continue
        source_id = str(item.get("source_id") or "").strip()
        version = str(item.get("version") or "").strip()
        if not source_id or not version:
            continue
        if source_id in index_by_source:
            rows[index_by_source[source_id]] = (source_id, version, counter)
            continue
        index_by_source[source_id] = len(rows)
        rows.append((source_id, version, counter))
    if counter == "conflicts_resolved":
        allowed = {str(item).strip() for item in (credit_sources or []) if str(item).strip()}
        rows = [row for row in rows if row[0] in allowed]
    return rows
