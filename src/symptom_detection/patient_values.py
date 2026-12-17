"""Cast recording subject fields onto Patient node datatypes."""

from __future__ import annotations

import logging
from typing import Any

from kb.patient_datatypes import (
    READABLE_PATIENT_DATATYPES,
    decode_allowed_values,
    encode_allowed_values,
)

UNAVAILABLE = object()
logger = logging.getLogger(__name__)


def normalize_patient_datatype(datatype: Any) -> str:
    """Return bool | number | string | enum. Unknown kinds fail loudly.

    GraphML may restore ``\"bool\"`` as the ``bool`` type. ``enum`` is readable
    on every version; a code path that omits it from its supported set must
    call ``restore_patient_node_attrs`` with that set rather than mapping
    ``enum`` to ``string``.
    """
    if isinstance(datatype, type):
        name = datatype.__name__
        if name in {"int", "float"}:
            return "number"
        if name == "bool":
            return "bool"
        if name == "str":
            return "string"
        raise ValueError(f"Unsupported Patient datatype {datatype!r}.")
    kind = str(datatype or "string").strip().lower()
    if kind in {"float", "int"}:
        return "number"
    if kind in READABLE_PATIENT_DATATYPES:
        return kind
    raise ValueError(f"Unsupported Patient datatype {datatype!r}.")


def coerce_patient_value(
    raw: Any,
    datatype: Any,
    *,
    allowed_values: Any = None,
    node_id: str | None = None,
) -> Any:
    """Cast ``raw`` toward ``bool`` / ``number`` / ``string`` / ``enum``.

    Enum keeps a value only on an exact or case-insensitive match to
    ``allowed_values``, stored in the list's own spelling. Anything else is
    ``UNAVAILABLE`` and logged with node id, raw value, and allowed list.
    Bool/number behaviour is unchanged. ``string`` still strips whitespace.
    """
    if raw is None:
        return UNAVAILABLE
    kind = normalize_patient_datatype(datatype)
    if kind == "bool":
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw in (0, 1):
            return bool(raw)
        text = str(raw).strip().lower()
        if text in {"true", "yes", "y", "1"}:
            return True
        if text in {"false", "no", "n", "0"}:
            return False
        return UNAVAILABLE
    if kind == "number":
        if isinstance(raw, bool):
            return UNAVAILABLE
        if isinstance(raw, (int, float)):
            return raw
        text = str(raw).strip().replace(",", "")
        if not text:
            return UNAVAILABLE
        try:
            if "." in text or "e" in text.lower():
                return float(text)
            return int(text)
        except ValueError:
            return UNAVAILABLE
    if kind == "enum":
        return _coerce_enum(raw, allowed_values, node_id)
    text = str(raw).strip()
    return text if text else UNAVAILABLE


def _coerce_enum(raw: Any, allowed_values: Any, node_id: str | None) -> Any:
    text = str(raw).strip()
    if not text:
        return UNAVAILABLE
    try:
        allowed = decode_allowed_values(allowed_values) or []
    except ValueError:
        allowed = []
    for item in allowed:
        if item == text:
            return item
    lowered = text.lower()
    for item in allowed:
        if str(item).lower() == lowered:
            return item
    logger.info(
        "Patient enum node %s: raw value %r is not in allowed values %s",
        node_id or "<unknown>",
        raw,
        encode_allowed_values(allowed) if allowed else "[]",
    )
    return UNAVAILABLE


def lookup_subject(subject: dict[str, Any] | None, key: str) -> Any:
    """Scalar patient value. Document lists and other non-scalars are ignored.

    Callers pass fields parsed from ``context.txt``. ``documents`` is not a
    patient value even if a label object is passed by mistake.
    """
    if not subject or not key:
        return None
    if str(key).strip().lower() == "documents":
        return None

    def _scalar(value: Any) -> Any:
        if isinstance(value, (dict, list, tuple)):
            return None
        return value

    if key in subject:
        return _scalar(subject[key])
    needle = str(key).lower()
    for name, value in subject.items():
        if str(name).lower() == "documents":
            continue
        if str(name).lower() == needle:
            return _scalar(value)
    return None
