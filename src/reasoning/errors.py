"""Recoverable tool errors for the reasoning agent (design §2.6)."""

from __future__ import annotations

import re
from typing import Any, Iterable

EMPTY_CANDIDATES_ERROR = "EmptyCandidates: no candidates on the case"


class CaseUnusable(Exception):
    """The case cannot drive workers; the lead must stop rather than retry."""

    def __init__(self, message: str) -> None:
        self.message = str(message or "").strip()
        super().__init__(self.message)


def tool_error(field: str, why: str, allowed: str | Iterable[Any]) -> str:
    """``Error: <field>: <why>. Allowed: <valid values>.`` — never raise on bad input."""
    if isinstance(allowed, str):
        shown = allowed.strip() or "(none)"
    else:
        items = [str(item).strip() for item in allowed if str(item).strip()]
        shown = ", ".join(items) if items else "(none)"
    return f"Error: {field}: {why}. Allowed: {shown}."


_ALLOWED_TAIL = re.compile(r"\. Allowed: .*$", re.DOTALL)


def error_without_allowed_dump(error: str, how_to_list: str) -> str:
    """Keep ``Error: <field>: <why>`` (it names the failing ref), drop the ``Allowed:`` list.

    The full list repeats on every failing call (about 90 refs in case B). The
    replacement says where to list the allowed values on demand.
    """
    text = str(error or "").strip()
    head = _ALLOWED_TAIL.sub("", text)
    if head == text:
        return text
    return f"{head}. To list the allowed values: {how_to_list}."
