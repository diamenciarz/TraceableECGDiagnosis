"""Patient-node datatypes and GraphML ``allowed_values``.

Writable sets are selected by the builder agent version (or its config).
Every reader treats ``enum`` like the old string constants; only V7 writes it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

ALLOWED_VALUES_ATTR = "allowed_values"
READABLE_PATIENT_DATATYPES = ("bool", "number", "string", "enum")
PATIENT_DATATYPES_V5 = ("bool", "number", "string")
PATIENT_DATATYPES_V7 = ("bool", "number", "enum")

_WRITE_DATATYPES = {
    "V7": PATIENT_DATATYPES_V7,
    "V8": PATIENT_DATATYPES_V7,
}


def _stored_patient_kind(datatype: Any) -> str:
    """Classify a stored GraphML datatype without importing the rules engine."""
    if isinstance(datatype, type):
        name = datatype.__name__
        if name in {"int", "float"}:
            return "number"
        if name == "bool":
            return "bool"
        if name == "str":
            return "string"
        return name.lower()
    kind = str(datatype or "string").strip().lower()
    if kind in {"float", "int"}:
        return "number"
    return kind or "string"


def patient_datatypes_for(agent_version: str | None) -> tuple[str, ...]:
    """Writable Patient datatypes for this builder version. Default is V5/V6."""
    key = str(agent_version or "").strip().upper()
    return _WRITE_DATATYPES.get(key, PATIENT_DATATYPES_V5)


def patient_datatypes_from_config(
    config: Mapping[str, Any] | None,
    agent_version: str | None = None,
) -> tuple[str, ...]:
    """Prefer ``config['patient_datatypes']``, else the agent version's set."""
    version = agent_version
    raw: Any = None
    if config:
        raw = config.get("patient_datatypes")
        if not version:
            version = config.get("agent_name")
    if isinstance(raw, (list, tuple)) and raw:
        return tuple(str(item).strip().lower() for item in raw if str(item).strip())
    return patient_datatypes_for(version)


def patient_datatypes_phrase(datatypes: Sequence[str]) -> str:
    items = [str(item) for item in datatypes]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} or {items[1]}"
    return ", ".join(items[:-1]) + f", or {items[-1]}"


def encode_allowed_values(values: Sequence[str]) -> str:
    """GraphML string for ``allowed_values``: a JSON array such as ``["M","F"]``."""
    return json.dumps([str(item) for item in values], ensure_ascii=False, separators=(",", ":"))


def decode_allowed_values(raw: Any) -> list[str] | None:
    """Read ``allowed_values`` from a GraphML string or an already-parsed list."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return [str(item) for item in raw]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"allowed_values is not a JSON array: {raw!r}") from exc
        if not isinstance(parsed, list):
            raise ValueError(f"allowed_values is not a JSON array: {raw!r}")
        return [str(item) for item in parsed]
    raise ValueError(
        f"allowed_values must be a JSON array string, got {type(raw).__name__}"
    )


def parse_allowed_values_input(raw: Any) -> tuple[list[str] | None, str | None]:
    """Normalize a tool argument to distinct stripped strings, or an error."""
    if raw is None:
        return None, None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None, "must be a non-empty list of distinct short strings"
        raw = parsed
    if not isinstance(raw, (list, tuple)):
        return None, "must be a non-empty list of distinct short strings"
    values: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, (dict, list, tuple)):
            return None, "must be a non-empty list of distinct short strings"
        text = str(item).strip()
        if not text:
            return None, "must be a non-empty list of distinct short strings"
        if text in seen:
            return None, "must be a non-empty list of distinct short strings"
        seen.add(text)
        values.append(text)
    if not values:
        return None, "must be a non-empty list of distinct short strings"
    return values, None


def allowed_values_error(
    datatype: str,
    raw_allowed: Any,
    *,
    required: bool,
    field: str = "allowed_values",
) -> tuple[list[str] | None, str | None]:
    """Validate ``allowed_values`` for a Patient datatype.

    Enum requires a non-empty list of distinct short strings. Other datatypes
    reject the field when it is present.
    """
    kind = str(datatype or "").strip().lower()
    values, parse_error = parse_allowed_values_input(raw_allowed)
    provided = values is not None or parse_error is not None
    if kind == "enum":
        if parse_error:
            return None, f"{field} {parse_error}"
        if values is None:
            if required:
                return None, f"{field} must be a non-empty list of distinct short strings"
            return None, None
        return values, None
    if provided:
        return None, f"{field} is only valid when datatype is enum"
    return None, None


def restore_patient_node_attrs(
    data: dict[str, Any],
    *,
    supported: Sequence[str] | None = None,
) -> None:
    """Decode ``allowed_values`` and refuse an unsupported Patient datatype.

    Readers pass ``supported=READABLE_PATIENT_DATATYPES`` (the default) so enum
    loads on every version. A code path without enum support passes a set that
    omits ``enum`` and fails loudly instead of treating the node as a string.
    """
    if str(data.get("type") or "") != "Patient":
        return
    kind = _stored_patient_kind(data.get("datatype"))
    readable = tuple(supported) if supported is not None else READABLE_PATIENT_DATATYPES
    if kind not in readable:
        raise ValueError(
            f"Patient datatype {kind!r} is not supported by this reader "
            f"(supported: {readable})"
        )
    if kind == "enum":
        values = decode_allowed_values(data.get(ALLOWED_VALUES_ATTR))
        if not values:
            raise ValueError(
                f"enum Patient node is missing {ALLOWED_VALUES_ATTR}"
            )
        data[ALLOWED_VALUES_ATTR] = values
    elif ALLOWED_VALUES_ATTR in data:
        data.pop(ALLOWED_VALUES_ATTR, None)


def restore_graph_patient_attrs(
    graph: Any,
    *,
    supported: Sequence[str] | None = None,
) -> Any:
    """Apply ``restore_patient_node_attrs`` to every Patient node on ``graph``."""
    for _name, data in graph.nodes(data=True):
        restore_patient_node_attrs(data, supported=supported)
    return graph
