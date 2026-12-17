"""Shared strict-schema tool contracts (kernel, ADR-0001 layer 0).

``ToolContract.apply`` wraps each tool so unknown arguments become the same
``Error: …`` string the builder returns today, and applies strict JSON schemas.
Builder-specific tables stay in ``graph_building`` and are passed in as ``spec``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_SKIP_PARAM_NAMES = frozenset({"args", "kwargs"})
_ARGUMENT_TYPE_MARKERS = (
    "unexpected keyword argument",
    "required positional argument",
    "missing a required argument",
    "missing 1 required",
    "missing 2 required",
    "got an unexpected keyword",
    "too many positional arguments",
)


@dataclass(frozen=True, slots=True)
class ToolOverride:
    """Per-tool schema/description override. Omit a field to keep the bound tool's value."""

    schema: Mapping[str, Any] | None = None
    description: str | None = None
    deferred_extras: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ToolContractSpec:
    """Per-agent contract: which tools have table entries, and any overrides.

    Tools in the list passed to ``ToolContract.apply`` are always wrapped, even
    when they have no entry here. Entries supply schema, description, and
    deferred extras (arguments that another wrapper already handles).
    """

    tools: Mapping[str, ToolOverride] = field(default_factory=dict)


class ToolContract:
    """Apply the unknown-argument / strict-schema contract to a tool list."""

    @staticmethod
    def apply(tools: Sequence[Any], spec: ToolContractSpec) -> list[Any]:
        """Wrap each tool and apply strict schemas. Mutates ``tools`` in place."""
        items = list(tools)
        owners = _argument_owners(spec)
        for item in items:
            _apply_one(item, spec, owners)
        return items


def tool_json_schema(tool: Any) -> dict[str, Any]:
    """Model-facing parameters schema for one LangChain tool."""
    schema = getattr(tool, "args_schema", None)
    if isinstance(schema, dict):
        return schema
    if schema is not None and hasattr(schema, "model_json_schema"):
        return schema.model_json_schema()
    from langchain_core.utils.function_calling import convert_to_openai_tool

    converted = convert_to_openai_tool(tool)
    return converted.get("function", {}).get("parameters") or {}


def schema_argument_names(schema: dict[str, Any] | None) -> list[str]:
    """Declared argument names from a JSON-schema dict."""
    if not isinstance(schema, dict):
        return []
    properties = schema.get("properties") or {}
    return [name for name in properties if name not in _SKIP_PARAM_NAMES]


def unknown_argument_error(
    tool_name: str,
    extras: list[str],
    accepted: list[str],
    *,
    owners: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """Tool-result error for extra or wrong arguments. Never raise."""
    extra_txt = ", ".join(repr(name) for name in extras) if extras else "unknown"
    accepted_txt = ", ".join(accepted) if accepted else "none"
    owner_map = owners or {}
    hints: list[str] = []
    seen: set[str] = set()
    for extra in extras:
        others = [name for name in owner_map.get(extra, []) if name != tool_name]
        if not others:
            continue
        key = extra + ":" + ",".join(others)
        if key in seen:
            continue
        seen.add(key)
        if len(others) == 1:
            hints.append(f"{extra} belongs to {others[0]}")
        else:
            hints.append(f"{extra} belongs to {', '.join(others)}")
    message = f"Error: unexpected argument(s) {extra_txt}. Accepted: {accepted_txt}."
    if hints:
        message += " " + "; ".join(hints) + "."
    return message


def _is_argument_type_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _ARGUMENT_TYPE_MARKERS) or (
        "missing" in text and "argument" in text
    )


def _argument_owners(spec: ToolContractSpec) -> dict[str, list[str]]:
    owners: dict[str, list[str]] = {}
    for name, override in spec.tools.items():
        schema = override.schema if override.schema is not None else None
        if not isinstance(schema, dict):
            continue
        for argument in schema_argument_names(schema):
            owners.setdefault(argument, []).append(name)
    return owners


def _apply_one(
    tool: Any,
    spec: ToolContractSpec,
    owners: Mapping[str, Sequence[str]],
) -> None:
    name = str(getattr(tool, "name", "") or "")
    override = spec.tools.get(name)
    if override is not None:
        if override.description is not None:
            tool.description = override.description
        if override.schema is not None:
            tool.args_schema = override.schema
    else:
        current = tool_json_schema(tool)
        if current:
            tool.args_schema = _strict_schema(current)
    _reject_unknown_arguments(tool, override, owners)


def _strict_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Copy ``schema`` and set ``additionalProperties: false`` on object nodes."""
    import copy

    out = copy.deepcopy(dict(schema))
    _make_objects_strict(out)
    return out


def _make_objects_strict(node: Any) -> None:
    if not isinstance(node, dict):
        return
    types = node.get("type")
    type_list = types if isinstance(types, list) else [types] if types else []
    is_object = "object" in type_list or (
        not type_list and ("properties" in node or "additionalProperties" in node)
    )
    if is_object and "additionalProperties" not in node:
        node["additionalProperties"] = False
    props = node.get("properties")
    if isinstance(props, dict):
        for child in props.values():
            _make_objects_strict(child)
    items = node.get("items")
    if isinstance(items, dict):
        _make_objects_strict(items)
    additional = node.get("additionalProperties")
    if isinstance(additional, dict):
        _make_objects_strict(additional)
    for key in ("anyOf", "oneOf", "allOf"):
        alts = node.get(key)
        if isinstance(alts, list):
            for alt in alts:
                _make_objects_strict(alt)
    defs = node.get("$defs") or node.get("definitions")
    if isinstance(defs, dict):
        for child in defs.values():
            _make_objects_strict(child)


def _reject_unknown_arguments(
    tool: Any,
    override: ToolOverride | None,
    owners: Mapping[str, Sequence[str]],
) -> None:
    """Return extra kwargs as a tool error instead of raising TypeError.

    The ``except TypeError`` is the same conversion the builder wrapper used:
    argument-shape TypeErrors become ``Error:`` strings; any other TypeError
    is re-raised.
    """
    if getattr(tool, "_unknown_args_wrapped", False):
        return
    func = getattr(tool, "func", None)
    if func is None:
        return
    name = str(getattr(tool, "name", "") or "")
    accepted = schema_argument_names(tool_json_schema(tool))
    accepted_set = set(accepted)
    deferred = override.deferred_extras if override is not None else frozenset()

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        extras = [key for key in kwargs if key not in accepted_set]
        refused = [key for key in extras if key not in deferred]
        if refused:
            return unknown_argument_error(name, refused, accepted, owners=owners)
        try:
            return func(*args, **kwargs)
        except TypeError as exc:
            if not _is_argument_type_error(exc):
                raise
            if extras:
                return unknown_argument_error(name, extras, accepted, owners=owners)
            accepted_txt = ", ".join(accepted) if accepted else "none"
            return f"Error: {exc}. Accepted: {accepted_txt}."

    tool.func = wrapped
    setattr(tool, "_unknown_args_wrapped", True)
