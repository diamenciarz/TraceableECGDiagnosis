"""The run's frozen input: which editions and which sections the builder may read.

``source_selection.json`` rows are ``{"name", "version", "sections", "note"}``.
``sections`` is required for every row: a non-empty list of distinct integers, each
the index of a section in that package's ``book_documents.jsonl``. A selection
without an allow-list is an error, never "all": a builder run is told exactly what it
may read, and ``selection_hash`` puts that into the identity of the KB it builds.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from ecgpipeline.atomic_io import replace_text
from ecgpipeline.canonical_json import canonical_json

SOURCE_SELECTION_ENV = "GRAPH_SOURCE_SELECTION"


class SelectionError(ValueError):
    """The source selection is missing, unreadable, or has no valid allow-list."""


@dataclass(frozen=True)
class SelectionRow:
    name: str
    version: str
    sections: tuple[int, ...]
    note: str = ""


@dataclass(frozen=True)
class SourceSelection:
    rows: tuple[SelectionRow, ...]
    path: str = ""

    @property
    def names(self) -> set[str]:
        return {row.name for row in self.rows}

    def versions_of(self, name: str) -> list[str]:
        return [row.version for row in self.rows if row.name == name]

    def row(self, name: str, version: str) -> SelectionRow | None:
        for item in self.rows:
            if item.name == name and item.version == version:
                return item
        return None

    def allowed(self, name: str, version: str) -> frozenset[int]:
        """Allowed section indices for one file/version. Empty when it has no row."""
        item = self.row(name, version)
        return frozenset(item.sections) if item is not None else frozenset()

    def note_for(self, name: str, version: str) -> str:
        item = self.row(name, version)
        return item.note if item is not None else ""

    def section_ids(self) -> list[str]:
        return [
            f"{row.name}/{row.version}/{index}"
            for row in sorted(self.rows, key=lambda r: (r.name, r.version))
            for index in sorted(row.sections)
        ]


def _fail(path: Path | str, field: str, why: str) -> SelectionError:
    return SelectionError(f"{path}: {field}: {why}")


def parse_selection(raw: Any, path: Path | str = "") -> SourceSelection:
    files = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(files, list) or not files:
        raise _fail(path, "files", "must be a non-empty list of rows")
    rows: list[SelectionRow] = []
    seen: set[tuple[str, str]] = set()
    for position, item in enumerate(files):
        where = f"files[{position}]"
        if not isinstance(item, dict):
            raise _fail(path, where, "must be an object")
        name = str(item.get("name") or "").strip()
        version = str(item.get("version") or "").strip()
        if not name or not version:
            raise _fail(path, where, "needs name and version")
        if (name, version) in seen:
            raise _fail(path, where, f"{name}/{version} appears twice")
        seen.add((name, version))
        sections = item.get("sections")
        field = f"{where}.sections ({name}/{version})"
        if not isinstance(sections, list) or not sections:
            raise _fail(path, field, "is required: a non-empty list of section indices")
        indices: list[int] = []
        for value in sections:
            if isinstance(value, bool) or not isinstance(value, int):
                raise _fail(path, field, f"{value!r} is not an integer")
            if value < 0:
                raise _fail(path, field, f"{value} is negative")
            indices.append(value)
        if len(set(indices)) != len(indices):
            dupes = sorted({v for v in indices if indices.count(v) > 1})
            raise _fail(path, field, f"has duplicate indices {dupes}")
        rows.append(
            SelectionRow(name, version, tuple(sorted(indices)), str(item.get("note") or "").strip())
        )
    return SourceSelection(tuple(rows), str(path))


def load_source_selection(path: Path | str) -> SourceSelection:
    """Read and check one ``source_selection.json``. Every problem raises SelectionError."""
    target = Path(path)
    if not target.is_file():
        raise _fail(target, "file", "does not exist")
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _fail(target, "file", f"is not readable JSON ({exc})") from exc
    return parse_selection(raw, target)


def selection_hash(selection: SourceSelection) -> str:
    """SHA-256 of the normalised selection. Order of rows, indices and keys does not matter."""
    rows = [
        {"name": row.name, "version": row.version, "sections": sorted(row.sections), "note": row.note}
        for row in sorted(selection.rows, key=lambda r: (r.name, r.version))
    ]
    return hashlib.sha256(canonical_json({"files": rows}).encode("utf-8")).hexdigest()


def write_source_selection_file(path: Path, files: Iterable[Mapping[str, Any]]) -> SourceSelection:
    """Check and write a selection. A row without ``sections`` is refused."""
    payload = {"files": [dict(row) for row in files]}
    selection = parse_selection(payload, path)
    rows = []
    for row in selection.rows:
        out: dict[str, Any] = {"name": row.name, "version": row.version, "sections": list(row.sections)}
        if row.note:
            out["note"] = row.note
        rows.append(out)
    replace_text(Path(path), json.dumps({"files": rows}, indent=2) + "\n")
    return selection


_CACHE: dict[str, tuple[tuple[int, int], SourceSelection]] = {}


def current_selection() -> SourceSelection | None:
    """The builder run's selection (from the env var), or None outside a builder run."""
    raw = os.environ.get(SOURCE_SELECTION_ENV, "").strip()
    if not raw:
        return None
    path = Path(raw)
    try:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        stamp = (0, 0)
    cached = _CACHE.get(raw)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    selection = load_source_selection(path)
    _CACHE[raw] = (stamp, selection)
    return selection


def allowed_indices(file_name: str, version: str) -> frozenset[int] | None:
    """Allowed indices for a loader, or None when this process is not a builder run."""
    selection = current_selection()
    if selection is None:
        return None
    return selection.allowed(file_name, version)


def operator_note(file_name: str, version: str) -> str:
    name, edition = str(file_name or "").strip(), str(version or "").strip()
    selection = current_selection()
    if selection is None or not name or not edition:
        return ""
    return selection.note_for(name, edition)


def check_fork_selection(child: SourceSelection, parent_run: Path, parent_ledger: Mapping[str, Any]) -> None:
    """A fork's allow-list must contain its parent's, and cover every id in the parent ledger."""
    from graph_building.paths import SOURCE_SELECTION_FILENAME

    parent = load_source_selection(Path(parent_run) / SOURCE_SELECTION_FILENAME)
    offending: set[str] = set()
    for row in parent.rows:
        missing = set(row.sections) - child.allowed(row.name, row.version)
        offending.update(f"{row.name}/{row.version}/{index}" for index in missing)
    allowed_ids = set(child.section_ids())
    sections = parent_ledger.get("sections") if isinstance(parent_ledger, Mapping) else None
    for section_id in (sections or {}):
        if str(section_id) not in allowed_ids:
            offending.add(str(section_id))
    if offending:
        shown = ", ".join(sorted(offending)[:50])
        raise SelectionError(
            f"fork allow-list does not contain the parent's: {len(offending)} ids outside it: {shown}"
        )
