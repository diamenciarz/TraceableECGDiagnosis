"""Page a single document for ``read_document(doc, page)``."""

from __future__ import annotations


def page_count(text: str, page_chars: int) -> int:
    width = _page_chars(page_chars)
    length = len(text)
    if length <= 0:
        return 1
    return (length + width - 1) // width


def page_slice(text: str, page: int, page_chars: int) -> str | None:
    """Return the 1-based page body, or ``None`` when ``page`` is out of range."""
    width = _page_chars(page_chars)
    total = page_count(text, width)
    if page < 1 or page > total:
        return None
    start = (page - 1) * width
    return text[start : start + width]


def _page_chars(page_chars: int) -> int:
    width = int(page_chars)
    if width < 1:
        raise ValueError("page_chars must be >= 1")
    return width
