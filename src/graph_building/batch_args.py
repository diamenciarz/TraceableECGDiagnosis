"""Turn one object or a list of objects into a batch, and format the reply."""

from __future__ import annotations

from typing import Any


def failed_message(message: str) -> bool:
    text = str(message or "")
    return text.startswith("Error") or text.startswith("ArithmeticError")


def _plain_item(item: Any) -> dict[str, Any] | None:
    if isinstance(item, dict):
        return item
    dump = getattr(item, "model_dump", None)
    if callable(dump):
        dumped = dump(by_alias=True)
        if isinstance(dumped, dict):
            return dumped
    return None


def coerce_item_list(value: Any, *, empty_error: str) -> list[dict[str, Any]] | str:
    """Accept one object or a list of objects. Any other shape is an error."""
    plain = _plain_item(value)
    if plain is not None:
        return [plain]
    if isinstance(value, list):
        if not value:
            return empty_error
        rows: list[dict[str, Any]] = []
        for item in value:
            row = _plain_item(item)
            if row is None:
                return "Error: each item must be an object."
            rows.append(row)
        return rows
    return "Error: pass a list of objects, or one object."


def coerce_name_list(value: Any) -> list[str] | str:
    """Accept one node name or a list of names."""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return "Error: pass at least one node name."
        return [text]
    if isinstance(value, list):
        if not value:
            return "Error: pass at least one node name."
        names: list[str] = []
        for item in value:
            text = str(item or "").strip()
            if not text:
                return "Error: each node name must be non-empty."
            names.append(text)
        return names
    return "Error: pass a list of node names, or one name."


def item_label(item: dict[str, Any], *keys: str) -> str:
    for key in keys:
        text = str(item.get(key) or "").strip()
        if text:
            return text
    return "?"


def payload_node_id(item: dict[str, Any]) -> str:
    """Agent-facing node id on a write payload."""
    return str(item.get("node_id") or "").strip()


def payload_new_node_id(item: dict[str, Any]) -> str:
    return str(item.get("new_node_id") or "").strip()


def format_batch(rows: list[tuple[bool, str]], *, verb: str) -> str:
    ok = sum(1 for success, _text in rows if success)
    failed = len(rows) - ok
    lines = [f"{ok} {verb}, {failed} failed."]
    lines.extend(text for _success, text in rows)
    return "\n".join(lines)


def ok_line(name: str) -> tuple[bool, str]:
    return True, f"OK {name}"


def err_line(name: str, message: str) -> tuple[bool, str]:
    text = str(message or "").strip()
    for prefix in ("ArithmeticError:", "Error:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    return False, f"Error {name}: {text}"
