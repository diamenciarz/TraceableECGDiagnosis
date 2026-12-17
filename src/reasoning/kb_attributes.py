"""Generic KB-node attribute access for reasoning V8.

Field names live in the agent config. Code does not hard-code a seriousness
list or guess from a node id. A missing field is omitted, not invented.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

import networkx as nx
from langchain_core.tools import tool

from reasoning.errors import tool_error
from reasoning.seed import load_graph_from_case

_SKIP_KEYS = frozenset(
    {
        "id",
        "feature_script",
        "ecg_feature",
    }
)


def kb_display_enabled(config: Mapping[str, Any] | None) -> bool:
    return isinstance(config, Mapping) and isinstance(config.get("kb_attributes"), Mapping)


def kb_attribute_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = config.get("kb_attributes") if isinstance(config, Mapping) else None
    return dict(raw) if isinstance(raw, Mapping) else {}


def _field_names(config: Mapping[str, Any] | None, key: str) -> list[str]:
    raw = kb_attribute_config(config).get(key)
    if not isinstance(raw, list):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def seriousness_field_names(config: Mapping[str, Any] | None) -> list[str]:
    return _field_names(config, "seriousness_fields")


def category_field_names(config: Mapping[str, Any] | None) -> list[str]:
    return _field_names(config, "category_fields")


def _jsonish(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [_jsonish(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonish(item) for key, item in value.items()}
    return str(value)


def _quotes_of(attrs: Mapping[str, Any]) -> list[Any]:
    raw = attrs.get("quotes")
    if raw in (None, "", [], {}):
        raw = attrs.get("quote")
    if raw in (None, "", [], {}):
        return []
    try:
        from kb.quote_spans import coerce_stored_quotes

        parsed = coerce_stored_quotes(raw)
        if parsed:
            return [_jsonish(item) for item in parsed]
    except Exception:
        pass
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("[") or text.startswith("{"):
            try:
                loaded = json.loads(text.replace("'", '"'))
                return [_jsonish(loaded)] if not isinstance(loaded, list) else [_jsonish(item) for item in loaded]
            except json.JSONDecodeError:
                return [text]
        return [text]
    if isinstance(raw, list):
        return [_jsonish(item) for item in raw]
    return [_jsonish(raw)]


def node_attrs(graph: nx.DiGraph | None, node_id: str) -> dict[str, Any] | None:
    ident = str(node_id or "").strip()
    if not ident or graph is None or ident not in graph:
        return None
    raw = graph.nodes[ident]
    return dict(raw) if isinstance(raw, Mapping) else {}


def configured_field(attrs: Mapping[str, Any] | None, names: list[str]) -> tuple[str, Any] | None:
    payload = attrs if isinstance(attrs, Mapping) else {}
    for name in names:
        if name not in payload:
            continue
        value = payload.get(name)
        if value in (None, "", [], {}):
            continue
        return name, value
    return None


def seriousness_mark(attrs: Mapping[str, Any] | None, config: Mapping[str, Any] | None) -> bool:
    """True only when a configured seriousness field is present and truthy."""
    found = configured_field(attrs, seriousness_field_names(config))
    if found is None:
        return False
    return bool(found[1])


def category_of(attrs: Mapping[str, Any] | None, config: Mapping[str, Any] | None) -> str:
    found = configured_field(attrs, category_field_names(config))
    if found is None:
        return ""
    return str(found[1]).strip()


def node_attribute_payload(
    graph: nx.DiGraph | None,
    node_id: str,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Everything the node stores that the agent can use to judge it.

    Configured seriousness and category field names are listed even when
    absent, so a future KB can fill them without a code change. Other
    missing fields are omitted.
    """
    attrs = node_attrs(graph, node_id)
    if attrs is None:
        return None
    ident = str(node_id).strip()
    payload: dict[str, Any] = {"id": ident}
    node_type = str(attrs.get("type") or "").strip()
    if node_type:
        payload["type"] = node_type
    for key in ("Name", "name", "label"):
        text = str(attrs.get(key) or "").strip()
        if text:
            payload[key] = text
            break
    description = str(attrs.get("description") or "").strip()
    if description:
        payload["description"] = description
    text = str(attrs.get("text") or "").strip()
    if text and text != description:
        payload["text"] = text
    elif text and not description:
        payload["description"] = text
    quotes = _quotes_of(attrs)
    if quotes:
        payload["quotes"] = quotes
    for key in ("sources", "effect", "condition", "targets", "qualifiers"):
        value = attrs.get(key)
        if value in (None, "", [], {}):
            continue
        payload[key] = _jsonish(value)
    present_named: dict[str, Any] = {}
    missing_named: list[str] = []
    for name in seriousness_field_names(config) + category_field_names(config):
        if name in attrs and attrs.get(name) not in (None, "", [], {}):
            present_named[name] = _jsonish(attrs.get(name))
        elif name not in present_named and name not in missing_named:
            missing_named.append(name)
    if present_named:
        payload["named_fields"] = present_named
    if missing_named:
        payload["named_fields_absent"] = missing_named
    extras: dict[str, Any] = {}
    known = set(payload) | set(_SKIP_KEYS) | {
        "Name",
        "name",
        "label",
        "description",
        "text",
        "quotes",
        "quote",
        "sources",
        "type",
    }
    for key, value in sorted(attrs.items(), key=lambda item: str(item[0])):
        if key in known or value in (None, "", [], {}):
            continue
        if isinstance(value, (str, int, float, bool, list, dict)):
            extras[str(key)] = _jsonish(value)
    if extras:
        payload["attrs"] = extras
    return payload


def make_kb_attributes_tool(
    *,
    graph: nx.DiGraph | None,
    config: Mapping[str, Any] | None,
    case: Mapping[str, Any] | None = None,
) -> Any:
    holder = {"graph": graph}

    def _graph() -> nx.DiGraph | None:
        current = holder.get("graph")
        if current is not None:
            return current
        loaded, _err = load_graph_from_case(case)
        if loaded is not None:
            holder["graph"] = loaded
        return loaded

    @tool("kb_attributes")
    def kb_attributes(node: str) -> str:
        """Stored attributes of one KB node: description, quotes, and any named fields.

        Field names come from this package's config. A field the node does not
        carry is listed as absent. Nothing is guessed from the node id.

        Example: {"node": "X"}
        """
        ident = str(node or "").strip()
        if not ident:
            return tool_error("node", "a node id is required", "(a KB node id)")
        resolved = _graph()
        if resolved is None:
            return tool_error("node", "the case graph is not available", ident)
        if ident not in resolved:
            return tool_error("node", f"{ident} is not a graph node", sorted(resolved.nodes())[:12] or ["(none)"])
        payload = node_attribute_payload(resolved, ident, config) or {"id": ident}
        return json.dumps(payload, ensure_ascii=False)

    return kb_attributes


__all__ = [
    "category_field_names",
    "category_of",
    "configured_field",
    "kb_attribute_config",
    "kb_display_enabled",
    "make_kb_attributes_tool",
    "node_attribute_payload",
    "node_attrs",
    "seriousness_field_names",
    "seriousness_mark",
]
