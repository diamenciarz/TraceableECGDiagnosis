"""Saved diagnosis-matcher decisions for one ordered pair of knowledge bases.

The file is replaced whenever the matcher runs again. Side A and side B are
not interchangeable: swapping the paths is a different pair. The disk key is
the pair of ``kb_hash`` values; ``kb_id`` is stored for display only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from symptom_detection.cache_input_versions import kb_id
from ecgpipeline.content_hash import cache_key_hash
from ecgpipeline.paths import GENERATED_ROOT
from ecgpipeline.content_hash import key_disk_path
from ecgpipeline.atomic_io import cache_write, read_bytes_locked, read_text_locked, write_text_atomic

CACHE_DIR = GENERATED_ROOT / "diagnosis_match_cache"
SCHEMA_VERSION = 1
CACHE_NAME = "diagnosis_match"
CACHE_INPUTS = frozenset({"kb_hash"})


def normalize_graph_path(path: str) -> str:
    text = str(path or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _hashes_for_pair(path_a: str, path_b: str) -> tuple[str, str]:
    from app.cache_resolve import kb_hash_for

    return kb_hash_for(normalize_graph_path(path_a)), kb_hash_for(normalize_graph_path(path_b))


def disk_path(path_a: str, path_b: str) -> Path:
    """Content-hash filename of the ordered kb_hash pair."""
    left, right = _hashes_for_pair(path_a, path_b)
    digest = cache_key_hash({"kb_hash_a": left, "kb_hash_b": right})
    return key_disk_path(CACHE_DIR, digest, ".json")


def load_match_cache(path_a: str, path_b: str) -> dict[str, Any] | None:
    path = disk_path(path_a, path_b)
    if not path.is_file():
        return None
    try:
        payload = json.loads(read_text_locked(path))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        return None
    pairs = payload.get("pairs")
    if not isinstance(pairs, list):
        return None
    return {
        "pairs": [item for item in pairs if isinstance(item, dict)],
        "unmatched_a": _id_list(payload.get("unmatched_a")),
        "unmatched_b": _id_list(payload.get("unmatched_b")),
    }


def save_match_cache(path_a: str, path_b: str, decisions: dict[str, Any]) -> dict[str, Any]:
    from symptom_detection.cache_input_versions import write_if_current

    left, right = _hashes_for_pair(path_a, path_b)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "path_a": normalize_graph_path(path_a),
        "path_b": normalize_graph_path(path_b),
        "kb_id_a": kb_id(path_a),
        "kb_id_b": kb_id(path_b),
        "kb_hash_a": left,
        "kb_hash_b": right,
        "pairs": [item for item in (decisions.get("pairs") or []) if isinstance(item, dict)],
        "unmatched_a": _id_list(decisions.get("unmatched_a")),
        "unmatched_b": _id_list(decisions.get("unmatched_b")),
        "legacy": False,
    }

    def _write() -> dict[str, Any]:
        path = disk_path(path_a, path_b)
        path.parent.mkdir(parents=True, exist_ok=True)
        cache_write("diagnosis_match_cache", lambda: write_text_atomic(path, json.dumps(payload, indent=2)))
        return payload

    written = write_if_current(CACHE_INPUTS, _write, kb_hash=left)
    return payload if written is None else written


def clear_for_kb(graph_path: str = "", kb_hash: str = "", *, dry_run: bool = False) -> int:
    """Drop matcher files whose pair includes this KB hash."""
    from app.cache_resolve import kb_hash_for

    ident = str(kb_hash or "").strip() or kb_hash_for(graph_path)
    folder_name = kb_id(graph_path) if graph_path else ident
    if not ident or not CACHE_DIR.is_dir():
        return 0
    removed = 0
    for path in CACHE_DIR.glob("*.json"):
        try:
            payload = json.loads(read_text_locked(path))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            payload = None
        matches = False
        if isinstance(payload, dict):
            hashes = {str(payload.get("kb_hash_a") or ""), str(payload.get("kb_hash_b") or "")}
            ids = {str(payload.get("kb_id_a") or ""), str(payload.get("kb_id_b") or "")}
            if ident in hashes:
                matches = True
            elif not any(hashes) and folder_name in ids:
                matches = True
        if not matches:
            continue
        removed += 1
        if not dry_run:
            try:
                path.unlink()
            except OSError:
                continue
    return removed


def _id_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    found: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text and text not in found:
            found.append(text)
    return found
