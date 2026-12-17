"""Versioned dataset-label to KB-diagnosis maps. One file per KB build.

KB diagnosis ids are chosen by each graph-building run, so a map is only valid
for the ``kb_hash`` it names. A KB with no map is refused by the scorer, never
scored against another KB's map. Rules for building a map are in
``data/label_maps/README.md``.

Lookup is an exact match on ``(dataset, group, label)``. There is no case
folding, substring or fuzzy matching.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from ecgpipeline.portable_paths import full_digest

SCHEMA_VERSION = 1
EXACT = "exact"
BROADER = "broader"
RELATIONS = (EXACT, BROADER)
UNAVAILABLE_NO_MAP = "unavailable: no label map for this KB"
UNAVAILABLE_WRONG_GRAPH = "unavailable: label map is not for this graph (graph_sha256 differs)"
UNAVAILABLE_CHANGED = "unavailable: label map changed since setup"
UNAVAILABLE_NODES = "unavailable: label map names KB nodes that are missing or whose description changed"
_FIXED_UNAVAILABLE = (UNAVAILABLE_NO_MAP, UNAVAILABLE_WRONG_GRAPH, UNAVAILABLE_CHANGED)


def is_unavailable_reason(reason: object) -> bool:
    """True for every status that means the map is refused (the node status carries the node ids)."""
    text = str(reason or "")
    return text in _FIXED_UNAVAILABLE or text.startswith(UNAVAILABLE_NODES)


def description_sha256(description: object) -> str:
    """sha256 of a KB node's description, utf-8, exactly as read from the graph (no normalisation).

    A node without a ``description`` attribute hashes the empty string.
    """
    text = "" if description is None else str(description)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
# Datasets whose labels are scored through a map. Other ground truth (a user's
# own case) names KB diagnoses directly.
MAPPED_DATASETS = ("ludb", "ptb_xl", "staff_iii")
LABEL_MAP_DIR = Path(__file__).resolve().parents[2] / "data" / "label_maps"


class LabelMapError(ValueError):
    """A map file is malformed, or its digest does not match its content."""


@dataclass(frozen=True)
class MapEntry:
    dataset: str
    group: str
    label: str
    diagnosis: str
    relation: str
    description_sha256: str


@dataclass(frozen=True)
class LabelMap:
    kb_hash: str
    graph_sha256: str
    digest: str
    entries: tuple[MapEntry, ...]

    def lookup(self, dataset: str, group: str, label: str) -> tuple[MapEntry, ...]:
        """Every entry for exactly this dataset label, in file order."""
        return tuple(
            entry
            for entry in self.entries
            if entry.dataset == dataset and entry.group == group and entry.label == label
        )


def map_digest(payload: Mapping[str, Any]) -> str:
    """Digest of everything a score depends on: schema, KB, its graph and the entries."""
    return full_digest({
        "schema_version": payload.get("schema_version"),
        "kb_hash": payload.get("kb_hash"),
        "graph_sha256": payload.get("graph_sha256"),
        "entries": payload.get("entries"),
        "reviewed_without_match": payload.get("reviewed_without_match"),
    })


def _entry(row: Any, where: str) -> MapEntry:
    if not isinstance(row, Mapping):
        raise LabelMapError(f"{where}: entry is not an object")
    values = {}
    for key in ("dataset", "group", "label", "diagnosis", "relation", "description_sha256"):
        value = row.get(key)
        if not isinstance(value, str) or not value.strip():
            raise LabelMapError(f"{where}: '{key}' is missing")
        values[key] = value
    source = row.get("source")
    if not isinstance(source, Mapping) or not str(source.get("file") or "").strip():
        raise LabelMapError(f"{where}: 'source.file' is missing")
    if values["relation"] not in RELATIONS:
        raise LabelMapError(f"{where}: relation must be one of {RELATIONS}")
    return MapEntry(**values)


def parse_label_map(payload: Mapping[str, Any]) -> LabelMap:
    """Validate one map file's content. Raises ``LabelMapError``."""
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise LabelMapError(f"schema_version must be {SCHEMA_VERSION}")
    kb_hash = str(payload.get("kb_hash") or "").strip()
    if not kb_hash:
        raise LabelMapError("kb_hash is missing")
    graph_sha256 = str(payload.get("graph_sha256") or "").strip()
    if not graph_sha256:
        raise LabelMapError("graph_sha256 is missing")
    stored = str(payload.get("digest") or "")
    if stored != map_digest(payload):
        raise LabelMapError("digest does not match the map content")
    rows = payload.get("entries")
    if not isinstance(rows, list) or not rows:
        raise LabelMapError("entries must be a non-empty list")
    entries = tuple(_entry(row, f"entries[{index}]") for index, row in enumerate(rows))
    seen: set[tuple[str, str, str, str]] = set()
    hashes: dict[str, str] = {}
    for entry in entries:
        if hashes.setdefault(entry.diagnosis, entry.description_sha256) != entry.description_sha256:
            raise LabelMapError(f"description_sha256 differs between entries of node {entry.diagnosis}")
        key = (entry.dataset, entry.group, entry.label, entry.diagnosis)
        if key in seen:
            raise LabelMapError(f"duplicate entry {key}")
        seen.add(key)
    return LabelMap(kb_hash=kb_hash, graph_sha256=graph_sha256, digest=stored, entries=entries)


def load_label_map(kb_hash: str, root: Path | None = None) -> LabelMap | None:
    """The map written for exactly this ``kb_hash``, or None when there is none.

    A file that is present but invalid raises ``LabelMapError``: a broken map is
    not the same as a missing one.
    """
    wanted = str(kb_hash or "").strip()
    if not wanted:
        return None
    folder = Path(root) if root is not None else LABEL_MAP_DIR
    if not folder.is_dir():
        return None
    for path in sorted(folder.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise LabelMapError(f"{path.name}: {exc}") from exc
        if isinstance(payload, Mapping) and str(payload.get("kb_hash") or "") == wanted:
            try:
                return parse_label_map(payload)
            except LabelMapError as exc:
                raise LabelMapError(f"{path.name}: {exc}") from exc
    return None


def label_map_digest_for(kb_hash: str, root: Path | None = None) -> str:
    """Digest of the map written for ``kb_hash``; "" when the KB has none."""
    found = load_label_map(kb_hash, root)
    return found.digest if found is not None else ""


def stamp(path: Path) -> str:
    """Write the content digest into a map file. Returns the digest."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["digest"] = map_digest(payload)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    parse_label_map(payload)
    return str(payload["digest"])


def counts(label_map: LabelMap) -> dict[str, dict[str, int]]:
    """Entry counts per dataset and relation."""
    out: dict[str, dict[str, int]] = {}
    for entry in label_map.entries:
        row = out.setdefault(entry.dataset, {EXACT: 0, BROADER: 0})
        row[entry.relation] += 1
    return out


def main(argv: Iterable[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2 or args[0] != "stamp":
        print("usage: python -m evaluation.label_map stamp <map.json>", file=sys.stderr)
        return 2
    print(stamp(Path(args[1])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
