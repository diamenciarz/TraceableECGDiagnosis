"""Parse one get_sections selector. Exactly one shape is accepted."""

from __future__ import annotations

import ast
from typing import Any

SELECTOR_ERROR = (
    "Error: sections must be one of: 2, [2, 4, 6], (2, 19), True. "
    "(2, 19) includes both ends."
)

SectionSelector = int | list[int] | tuple[int, int] | bool


def parse_section_selector(raw: Any) -> SectionSelector | str:
    """Return an index, a list of indexes, an inclusive pair, or True.

    A string is parsed with ``ast.literal_eval``. An int, list, tuple, or bool
    that the tool runtime already parsed is the same single shape. Anything
    else is an error string and matches no sections.
    """
    value = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return SELECTOR_ERROR
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError, MemoryError, TypeError):
            return SELECTOR_ERROR
    if value is True:
        return True
    if isinstance(value, bool):
        return SELECTOR_ERROR
    if isinstance(value, int):
        return value
    if isinstance(value, tuple):
        if len(value) != 2 or any(isinstance(item, bool) or not isinstance(item, int) for item in value):
            return SELECTOR_ERROR
        start, end = value
        if start > end:
            return SELECTOR_ERROR
        return (start, end)
    if isinstance(value, list):
        if not value or any(isinstance(item, bool) or not isinstance(item, int) for item in value):
            return SELECTOR_ERROR
        return list(value)
    return SELECTOR_ERROR
