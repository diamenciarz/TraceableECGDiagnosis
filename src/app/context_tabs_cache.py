"""Per-patient disk cache for background context tabs (STA-198 / WK5)."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Mapping

from symptom_detection.cache_input_versions import kb_id
from symptom_detection.rule_cache import safe_component
from ecgpipeline.atomic_io import replace_file, write_text_atomic
from ecgpipeline.canonical_json import canonical_json
from ecgpipeline.paths import GENERATED_ROOT

CACHE_DIR = GENERATED_ROOT / "context_tabs_cache"
SCHEMA_VERSION = 2
STATUS_OK = "ok"
PATIENT_KIND = "patient_context"
SIGNAL_KIND = "signal_context"
CACHE_NAME = "context_tabs"
# Field → invalidation event. Scope fields are not hashed; they are declared.
_FIELD_EVENTS = {
    "records_hash": "signal_context",
    "mapped_context_hash": "signal_context",
    "kb_hash": "kb_hash",
    "signal_content": "signal_content",
}
_SCOPE_EVENTS = ("patient_id", "signal_id")


def _derived_cache_inputs() -> frozenset[str]:
    from app.cache_keys import CONTEXT_TABS_INPUT_FIELDS

    events = {
        _FIELD_EVENTS[field]
        for field in CONTEXT_TABS_INPUT_FIELDS
        if field in _FIELD_EVENTS
    }
    events.update(_SCOPE_EVENTS)
    return frozenset(events)


CACHE_INPUTS = _derived_cache_inputs()

_LOCK = threading.Lock()
_MEM: dict[str, dict[str, Any]] = {}
_LOADED: set[str] = set()


def cache_root(root: Path | None = None) -> Path:
    return Path(root) if root is not None else CACHE_DIR


def _schema1_backup(path: Path, index: int) -> Path:
    suffix = ".schema1" if index == 0 else f".schema1.{index}"
    return path.with_name(path.name + suffix)


def _move_schema1_aside(path: Path) -> Path:
    """Move a live schema-1 file to the first free ``<id>.json.schema1[.<n>]``.

    The name is claimed with an exclusive create, the placeholder is closed,
    then ``replace_file`` overwrites that placeholder. A failed replace removes
    the placeholder.
    """
    index = 0
    while True:
        target = _schema1_backup(path, index)
        try:
            with open(target, "x"):
                pass
        except FileExistsError:
            index += 1
            continue
        try:
            replace_file(path, target)
            return target
        except Exception:
            try:
                target.unlink()
            except OSError:
                pass
            raise


def graph_version_token(
    *,
    graph_path: str = "",
    graph_root: Path | None = None,
    graph: Any = None,
) -> str:
    """KB content hash for this graph. Display ``kb_id`` is not part of the key."""
    relative = str(graph_path or "").strip()
    if relative:
        try:
            from app.cache_resolve import kb_hash_for

            hashed = kb_hash_for(relative, graph_root)
            if hashed:
                return hashed
        except Exception:
            pass
    if graph is not None:
        try:
            nodes = sorted(str(name) for name in graph.nodes())
        except Exception:
            nodes = []
        blob = ",".join(nodes).encode("utf-8")
        return "kb1:" + hashlib.sha256(blob).hexdigest()[:16]
    return kb_id(relative) or "unknown"


def _disk_path(patient_id: str, root: Path | None = None) -> Path:
    return cache_root(root) / f"{safe_component(patient_id)}.json"


def _blank_store() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "entries": {}}


def _load_disk(patient_id: str, root: Path | None = None) -> dict[str, Any]:
    path = _disk_path(patient_id, root)
    if not path.is_file():
        return _blank_store()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return _blank_store()
    if not isinstance(payload, dict):
        return _blank_store()
    if payload.get("schema_version") == 1:
        _move_schema1_aside(path)
        return _blank_store()
    if payload.get("schema_version") != SCHEMA_VERSION:
        return _blank_store()
    entries = payload.get("entries")
    if not isinstance(entries, dict):
        return _blank_store()
    return {"schema_version": SCHEMA_VERSION, "entries": dict(entries)}


def _mem_key(patient_id: str, root: Path | None = None) -> str:
    return f"{cache_root(root).resolve()}::{patient_id}"


def load_into_memory(patient_id: str, root: Path | None = None) -> dict[str, Any]:
    """Load this patient's cache from disk into memory on first use."""
    ident = str(patient_id or "").strip()
    key = _mem_key(ident, root)
    with _LOCK:
        if key not in _LOADED:
            _MEM[key] = _load_disk(ident, root)
            _LOADED.add(key)
        return dict(_MEM.get(key) or _blank_store())


def _finished_tabs(row: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """Hit when the run marked ``status=ok``, or a legacy entry that already has tabs.

    A legacy empty list (the old swallowed-failure poison) is a miss so it rebuilds.
    """
    tabs = row.get("tabs")
    if not isinstance(tabs, list):
        return None
    finished = str(row.get("status") or "") == STATUS_OK
    if not finished and not tabs:
        return None
    return [dict(item) for item in tabs if isinstance(item, dict)]


def lookup_tabs(patient_id: str, cache_key: str, root: Path | None = None) -> list[dict[str, Any]] | None:
    ident = str(patient_id or "").strip()
    token = str(cache_key or "").strip()
    if not ident or not token:
        return None
    store = load_into_memory(ident, root)
    entries = store.get("entries") if isinstance(store.get("entries"), dict) else {}
    row = entries.get(token)
    if not isinstance(row, dict):
        return None
    return _finished_tabs(row)


def store_tabs(
    patient_id: str,
    inputs: Mapping[str, Any],
    kind: str,
    tabs: list[Mapping[str, Any]],
    root: Path | None = None,
    signal_id: str = "",
    graph_path: str = "",
) -> None:
    """Store ``tabs`` under the key of ``inputs``. The stored block is that dict."""
    from symptom_detection.cache_input_versions import write_if_current
    from app.cache_keys import context_tabs_key, require_complete_inputs

    ident = str(patient_id or "").strip()
    if not ident or not isinstance(inputs, Mapping):
        return
    built = require_complete_inputs(CACHE_NAME, inputs)
    token = context_tabs_key(built)
    if not token:
        return
    recording = str(signal_id or "").strip()
    graph = str(graph_path or "").strip()
    hashed = str(built.get("kb_hash") or "")
    body = {
        "kind": str(kind or ""),
        "status": STATUS_OK,
        "tabs": [dict(item) for item in tabs if isinstance(item, Mapping)],
        "kb_id": kb_id(graph) if graph else "",
        "kb_hash": hashed,
        "graph_path": graph,
        "inputs": dict(built),
        "legacy": False,
    }
    if recording:
        body["signal_id"] = recording

    def _write() -> None:
        with _LOCK:
            key = _mem_key(ident, root)
            store = _MEM.get(key)
            if store is None or key not in _LOADED:
                store = _load_disk(ident, root)
                _MEM[key] = store
                _LOADED.add(key)
            entries = store.setdefault("entries", {})
            if not isinstance(entries, dict):
                entries = {}
                store["entries"] = entries
            entries[token] = body
            path = _disk_path(ident, root)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_text_atomic(path, canonical_json(store))

    write_if_current(CACHE_INPUTS, _write, kb_hash=hashed)


def delete_signal_kind_tabs(patient_id: str, signal_id: str, root: Path | None = None) -> int:
    """Drop signal-context tab entries for this patient and recording.

    Patient-context tabs stay. Entries written before ``signal_id`` was stored
    are dropped only when they have no signal id, so a later save cannot reuse
    an unscoped leftover for this recording.
    """
    ident = str(patient_id or "").strip()
    recording = str(signal_id or "").strip()
    if not ident or not recording:
        return 0
    with _LOCK:
        key = _mem_key(ident, root)
        store = _MEM.get(key)
        if store is None or key not in _LOADED:
            store = _load_disk(ident, root)
            _MEM[key] = store
            _LOADED.add(key)
        entries = store.get("entries")
        if not isinstance(entries, dict):
            return 0
        remove: list[str] = []
        for token, row in entries.items():
            if not isinstance(row, dict) or str(row.get("kind") or "") != SIGNAL_KIND:
                continue
            stored = str(row.get("signal_id") or "").strip()
            if stored == recording or not stored:
                remove.append(token)
        for token in remove:
            entries.pop(token, None)
        if remove:
            path = _disk_path(ident, root)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_text_atomic(path, canonical_json(store))
        return len(remove)


def clear_for_signal_context(patient_id: str, signal_id: str) -> int:
    return delete_signal_kind_tabs(patient_id, signal_id)


def clear_for_kb(graph_path: str = "", kb_hash: str = "", *, dry_run: bool = False) -> int:
    """Drop context-tab entries whose stored kb_hash matches."""
    from app.cache_resolve import kb_hash_for

    ident = str(kb_hash or "").strip() or kb_hash_for(graph_path)
    folder_name = kb_id(graph_path) if graph_path else ident
    if not ident and not folder_name:
        return 0
    root = cache_root()
    if not root.is_dir():
        return 0
    removed = 0
    for path in root.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            continue
        drop: list[str] = []
        for token, row in entries.items():
            if not isinstance(row, dict):
                continue
            stored = str(row.get("kb_hash") or "")
            attributed = str(row.get("kb_id") or "")
            if stored:
                if stored != ident:
                    continue
            elif attributed != folder_name and attributed != ident:
                continue
            drop.append(token)
        if not drop:
            continue
        removed += len(drop)
        if dry_run:
            continue
        for token in drop:
            entries.pop(token, None)
        if entries:
            write_text_atomic(path, canonical_json(payload))
        else:
            try:
                path.unlink()
            except OSError:
                pass
    if not dry_run:
        clear_memory()
    return removed


def clear_memory() -> None:
    with _LOCK:
        _MEM.clear()
        _LOADED.clear()


__all__ = [
    "CACHE_DIR",
    "CACHE_INPUTS",
    "CACHE_NAME",
    "PATIENT_KIND",
    "SCHEMA_VERSION",
    "SIGNAL_KIND",
    "STATUS_OK",
    "clear_for_kb",
    "clear_for_signal_context",
    "clear_memory",
    "delete_signal_kind_tabs",
    "graph_version_token",
    "_move_schema1_aside",
    "load_into_memory",
    "lookup_tabs",
    "store_tabs",
]
