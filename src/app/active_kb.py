"""Single owner of the active knowledge base.

Every other screen reads this path (and its ``kb_id``) from ``/api/active-kb``.
Publish as Active only stores which KB is active. That is switching: it never
deletes a cache and never calls ``invalidate_kb``. Results stay under their
KB id, and in-progress runs keep going.

``invalidate_kb`` is called when a knowledge base is deleted, and when an
existing saved KB file is overwritten in place with the same id (new content).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from fastapi import HTTPException, status

from symptom_detection.cache_input_versions import kb_id
from app.graph_service import find_listed_graph, list_graphs, remove_listed_graph, validate_graph_path
from ecgpipeline.atomic_io import replace_text
from ecgpipeline.file_queue import file_access
from symptom_detection.paths import BACKEND_ROOT

ActiveKbSource = Literal["stored", "fallback"]

SETTINGS_PATH = BACKEND_ROOT / "data" / "generated" / "active_kb.json"


def _read_settings(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return raw


def _write_settings(path: Path, payload: dict[str, Any]) -> None:
    with file_access(path):
        replace_text(path, json.dumps(payload, indent=2) + "\n")


def load_stored_active_kb(path: Path | None = None) -> str | None:
    stored = (_read_settings(path or SETTINGS_PATH).get("path") or "").strip()
    return stored or None


def _newest_listed_graph(relative_paths: list[str], graph_root: Path) -> str | None:
    if not relative_paths:
        return None
    best_path: str | None = None
    best_mtime = float("-inf")
    for relative in relative_paths:
        try:
            resolved = validate_graph_path(relative, graph_root)
        except HTTPException:
            continue
        mtime = float(resolved.stat().st_mtime)
        if mtime > best_mtime:
            best_mtime = mtime
            best_path = relative
    return best_path or relative_paths[-1]


def _payload(path: str, source: ActiveKbSource) -> dict[str, str]:
    return {"path": path, "source": source, "kb_id": kb_id(path)}


def resolve_active_kb(graph_root: Path, settings_path: Path | None = None) -> dict[str, str]:
    target = settings_path or SETTINGS_PATH
    stored = load_stored_active_kb(target)
    if stored:
        try:
            validate_graph_path(stored, graph_root)
        except HTTPException:
            pass
        else:
            return _payload(stored, "stored")

    fallback = _newest_listed_graph(list_graphs(graph_root), graph_root)
    if fallback:
        return _payload(fallback, "fallback")
    return _payload("", "fallback")


def active_kb_info(graph_root: Path | None = None) -> dict[str, str]:
    """Resolve the app's active KB at an HTTP/CLI boundary. Evaluation code must not call this."""
    from app.cache_resolve import kb_hash_for
    from app.config import settings

    root = graph_root if graph_root is not None else settings.graph_root_resolved
    resolved = resolve_active_kb(root)
    path = str(resolved.get("path") or "")
    return {"kb": path, "kb_hash": kb_hash_for(path, root) if path else ""}


def save_active_kb(relative_path: str, graph_root: Path, settings_path: Path | None = None) -> dict[str, str]:
    cleaned = (relative_path or "").strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid path",
        )
    validate_graph_path(cleaned, graph_root)
    target = settings_path or SETTINGS_PATH
    ident = kb_id(cleaned)
    _write_settings(target, {"path": cleaned, "kb_id": ident})
    return _payload(cleaned, "stored")


ACTIVE_KB_DELETE_DETAIL = "Publish another knowledge base first."


def delete_knowledge_base(
    relative_path: str,
    graph_root: Path,
    settings_path: Path | None = None,
) -> dict[str, Any]:
    """Refuse the active KB; otherwise stop its jobs, drop its caches, and unlist it."""
    cleaned = (relative_path or "").strip().replace("\\", "/")
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid path",
        )
    find_listed_graph(cleaned, graph_root)
    active = resolve_active_kb(graph_root, settings_path)
    if active["path"] == cleaned:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=ACTIVE_KB_DELETE_DETAIL,
        )
    from app.cache_inputs import knowledge_base_deleted
    from app.cache_resolve import kb_hash_for

    deleted = knowledge_base_deleted(kb_hash=kb_hash_for(cleaned), graph_path=cleaned)
    remove_listed_graph(cleaned, graph_root)
    return {"path": cleaned, "graphs": list_graphs(graph_root), "deleted": deleted}
