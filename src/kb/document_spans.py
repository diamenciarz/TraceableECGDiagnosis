"""Whitespace-normalized quote search in document text.

``app.patient_quote_spans.find_span`` maps a quote onto clipped assignment
context. Mapping workers search the full document with the same matcher.
"""

from __future__ import annotations

import re

_WS = re.compile(r"\s+")


def normalize_ws(text: str) -> str:
    return _WS.sub(" ", str(text).replace("\r\n", "\n").replace("\r", "\n")).strip()


def normalize_ws_map(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Like ``normalize_ws``, with each normalized character mapped to raw offsets."""
    raw = str(text).replace("\r\n", "\n").replace("\r", "\n")
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    index = 0
    length = len(raw)
    while index < length:
        match = _WS.match(raw, index)
        if match:
            start = index
            index = match.end()
            if chars and chars[-1] != " ":
                chars.append(" ")
                spans.append((start, index))
            continue
        start = index
        index += 1
        chars.append(raw[start])
        spans.append((start, index))
    while chars and chars[0] == " ":
        chars.pop(0)
        spans.pop(0)
    while chars and chars[-1] == " ":
        chars.pop()
        spans.pop()
    return "".join(chars), spans


def find_normalized_span(quote: str, text: str) -> tuple[int, int] | None:
    """Return raw ``(start, end)`` offsets of ``quote`` in ``text``, or ``None``."""
    needle = normalize_ws(quote)
    if not needle:
        return None
    haystack, mapping = normalize_ws_map(text)
    at = haystack.find(needle)
    if at < 0:
        return None
    raw_start = mapping[at][0]
    raw_end = mapping[at + len(needle) - 1][1]
    if raw_start >= raw_end:
        return None
    return raw_start, raw_end
