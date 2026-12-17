"""Read JSONL files with tolerant line-by-line parsing."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def jsonl_dicts_from_lines(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Parse JSONL text lines into dict rows; skip blank and broken lines."""
    rows: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def read_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into dict rows.

    Missing or unreadable files yield an empty list. Blank lines and lines that
    are not valid JSON objects are skipped.
    """
    target = Path(path)
    if not target.is_file():
        return []
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return []
    return jsonl_dicts_from_lines(text.splitlines())
