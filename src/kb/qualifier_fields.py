"""Structured Qualifier fields: targets, effect, condition, and inferred activation."""

from __future__ import annotations

import ast
import json
from typing import Any

EFFECT_KINDS = (
    "adjust_input",
    "override_result",
    "enable_dx",
    "disable_dx",
    "interpret",
)
CONDITION_TYPES = ("boolean", "text")
QUALIFIER_ACTIVATIONS = ("always", "triggered")
STORED_ACTIVATIONS = ("always", "triggered", "text")
QUALIFIER_TRIGGER_TYPES = {"ECG", "Patient", "Rule", "Diagnosis", "Qualifier"}
BOOLEAN_TRIGGER_TYPES = {"ECG", "Patient", "Rule", "Diagnosis"}
ALLOWED_EFFECT_KINDS = ", ".join(EFFECT_KINDS)
ALLOWED_EFFECT_OBJECT = "{kind, how} with kind " + ALLOWED_EFFECT_KINDS
ALLOWED_CONDITION = "boolean (trigger: node ids) or text (text: prose)"
ALLOWED_TRIGGER_SOURCES = (
    "ECG, Patient, Rule, Diagnosis, or a Qualifier with a text condition"
)
MERGE_BOOLEAN_PARENT = (
    "a text-condition Qualifier, Rule, ECG, Patient, or Diagnosis"
)


def field_error(field: str, why: str, allowed: str) -> str:
    reason = str(why or "").strip().rstrip(".")
    values = str(allowed or "").strip().rstrip(".")
    return f"Error: {field}: {reason}. Allowed: {values}."


def coerce_mapping(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except (TypeError, ValueError, SyntaxError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict):
                return dict(parsed)
    return None


def coerce_id_list(raw: Any) -> list[str] | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except (TypeError, ValueError, SyntaxError, json.JSONDecodeError):
                continue
            return coerce_id_list(parsed)
        return [text]
    if isinstance(raw, (list, tuple, set)):
        out: list[str] = []
        seen: set[str] = set()
        for item in raw:
            name = str(item or "").strip()
            if not name or name in seen:
                continue
            seen.add(name)
            out.append(name)
        return out
    name = str(raw or "").strip()
    return [name] if name else None


def parse_effect(raw: Any, *, field: str = "effect") -> tuple[dict[str, str] | None, str | None]:
    if raw is None or raw == "":
        return None, None
    data = coerce_mapping(raw)
    if data is None:
        return None, field_error(field, "must be an object {kind, how}", ALLOWED_EFFECT_OBJECT)
    kind = str(data.get("kind") or "").strip()
    how = str(data.get("how") or "").strip()
    if not kind:
        return None, field_error(f"{field}.kind", "is missing", ALLOWED_EFFECT_KINDS)
    if kind not in EFFECT_KINDS:
        return None, field_error(f"{field}.kind", f"{kind!r} is invalid", ALLOWED_EFFECT_KINDS)
    if not how:
        return None, field_error(f"{field}.how", "is missing", "one prose line")
    return {"kind": kind, "how": how}, None


def parse_condition(
    raw: Any,
    *,
    field: str = "condition",
) -> tuple[dict[str, Any] | None, str | None]:
    if raw is None or raw == "":
        return None, None
    data = coerce_mapping(raw)
    if data is None:
        return None, field_error(
            field,
            "must be an object {type, trigger} or {type, text}",
            ALLOWED_CONDITION,
        )
    kind = str(data.get("type") or "").strip()
    if not kind:
        return None, field_error(f"{field}.type", "is missing", ALLOWED_CONDITION)
    if kind not in CONDITION_TYPES:
        return None, field_error(f"{field}.type", f"{kind!r} is invalid", ALLOWED_CONDITION)
    if kind == "boolean":
        trigger = coerce_id_list(data.get("trigger"))
        if trigger is None:
            trigger = []
        return {"type": "boolean", "trigger": trigger}, None
    text = str(data.get("text") or "").strip()
    if not text:
        return None, field_error(f"{field}.text", "is missing", "prose condition")
    return {"type": "text", "text": text}, None


def parse_targets(raw: Any, *, field: str = "targets") -> tuple[list[str] | None, str | None]:
    if raw is None or raw == "":
        return None, None
    names = coerce_id_list(raw)
    if names is None:
        return None, field_error(
            field,
            "must be a list of node ids",
            "ECG, Rule, or Diagnosis ids",
        )
    return names, None


def infer_activation(condition: dict[str, Any] | None) -> str:
    if condition and condition.get("type") == "boolean":
        return "triggered"
    return "text"


def restore_qualifier_attrs(data: dict[str, Any]) -> None:
    if str(data.get("type") or "") != "Qualifier":
        return
    effect = coerce_mapping(data.get("effect"))
    if effect:
        parsed, _err = parse_effect(effect)
        data["effect"] = parsed or effect
    else:
        data.pop("effect", None)
    condition = coerce_mapping(data.get("condition"))
    if condition:
        parsed, _err = parse_condition(condition)
        data["condition"] = parsed or condition
    else:
        data.pop("condition", None)
    targets = coerce_id_list(data.get("targets"))
    if targets:
        data["targets"] = targets
    else:
        data.pop("targets", None)


def qualifies_targets(graph: Any, name: str) -> list[str]:
    if not graph.has_node(name):
        return []
    found: list[str] = []
    for succ in graph.successors(name):
        edge = graph.get_edge_data(name, succ) or {}
        if str(edge.get("relationship") or "") == "qualifies":
            found.append(str(succ))
    return found


def trigger_sources(graph: Any, name: str) -> list[str]:
    if not graph.has_node(name):
        return []
    found: list[str] = []
    for pred in graph.predecessors(name):
        edge = graph.get_edge_data(pred, name) or {}
        if str(edge.get("relationship") or "") == "triggers":
            found.append(str(pred))
    return found


def resolved_condition(graph: Any, name: str, data: dict[str, Any] | None = None) -> dict[str, Any] | None:
    payload = data if data is not None else (graph.nodes[name] if graph.has_node(name) else {})
    parsed, _err = parse_condition(payload.get("condition"))
    if parsed is not None:
        if parsed.get("type") == "boolean" and not parsed.get("trigger"):
            parsed = {**parsed, "trigger": trigger_sources(graph, name)}
        return parsed
    activation = str(payload.get("activation") or "").strip().lower()
    if activation == "triggered":
        return {"type": "boolean", "trigger": trigger_sources(graph, name)}
    if activation in {"always", "text"}:
        return {"type": "text", "text": str(payload.get("text") or "")}
    return None


def is_boolean_condition(graph: Any, name: str, data: dict[str, Any] | None = None) -> bool:
    condition = resolved_condition(graph, name, data)
    return bool(condition and condition.get("type") == "boolean")


def is_text_condition(graph: Any, name: str, data: dict[str, Any] | None = None) -> bool:
    condition = resolved_condition(graph, name, data)
    return bool(condition and condition.get("type") == "text")


def is_legacy_always(data: dict[str, Any] | None) -> bool:
    return str((data or {}).get("activation") or "").strip().lower() == "always"


def qualifier_needs_judgement(graph: Any, name: str, data: dict[str, Any] | None = None) -> bool:
    payload = data if data is not None else (graph.nodes[name] if graph.has_node(name) else {})
    return is_text_condition(graph, name, payload) and not is_legacy_always(payload)


def qualifier_needs_trigger(graph: Any, name: str, data: dict[str, Any] | None = None) -> bool:
    payload = data if data is not None else (graph.nodes[name] if graph.has_node(name) else {})
    if str(payload.get("activation") or "").strip().lower() == "triggered":
        return True
    return is_boolean_condition(graph, name, payload)


def has_effect(data: dict[str, Any] | None) -> bool:
    parsed, _err = parse_effect((data or {}).get("effect"))
    return parsed is not None


def trigger_source_reason(
    graph: Any,
    src: str,
    *,
    field: str = "condition.trigger",
) -> str | None:
    if not graph.has_node(src):
        return field_error(field, f"no node {src!r}", ALLOWED_TRIGGER_SOURCES)
    src_type = str(graph.nodes[src].get("type") or "")
    if src_type in BOOLEAN_TRIGGER_TYPES:
        return None
    if src_type == "Qualifier":
        if is_text_condition(graph, src):
            return None
        return field_error(
            field,
            f"Qualifier {src!r} is a boolean condition; merge the two Qualifiers",
            MERGE_BOOLEAN_PARENT,
        )
    return field_error(
        field,
        f"{src_type or 'node'} {src!r} cannot trigger a Qualifier",
        ALLOWED_TRIGGER_SOURCES,
    )


def qualifier_trigger_reason(
    graph: Any,
    src: str,
    dst: str,
    *,
    dst_data: dict[str, Any] | None = None,
    field: str = "condition.trigger",
) -> str | None:
    payload = dst_data
    if payload is None and graph.has_node(dst):
        payload = graph.nodes[dst]
    if payload is not None and str(payload.get("type") or "") not in {"", "Qualifier"}:
        return None
    if payload is not None and not qualifier_needs_trigger(graph, dst, payload):
        activation = str(payload.get("activation") or "")
        return field_error(
            field,
            f"Qualifier {dst!r} has activation {activation!r}; only a boolean condition receives triggers edges",
            "boolean",
        )
    return trigger_source_reason(graph, src, field=field)


def hydrate_qualifier(graph: Any, name: str) -> None:
    if not graph.has_node(name):
        return
    data = graph.nodes[name]
    if str(data.get("type") or "") != "Qualifier":
        return
    restore_qualifier_attrs(data)
    hosts = qualifies_targets(graph, name)
    stored_targets, _err = parse_targets(data.get("targets"))
    if stored_targets is None:
        stored_targets = []
    merged = list(dict.fromkeys([*stored_targets, *hosts]))
    if merged:
        data["targets"] = merged
    condition = resolved_condition(graph, name, data)
    if condition is not None:
        data["condition"] = condition
        if "activation" not in data or str(data.get("activation") or "") not in STORED_ACTIVATIONS:
            data["activation"] = infer_activation(condition)
