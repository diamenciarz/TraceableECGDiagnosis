"""Finish interrupted deletes when the process starts.

Markers and trash are cleared under the app lock. A lock timeout is logged
and the app still serves. Patient folders are removed only when the registry
file exists and does not list that patient. A missing registry is not an
empty one.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _roots() -> list[Path]:
    from ecgpipeline.paths import GENERATED_ROOT, UPLOADED_ROOT

    generated = Path(GENERATED_ROOT)
    return [generated / "reasoning_runs", generated / "case_sessions", Path(UPLOADED_ROOT)]


def _drop_unlisted_patients() -> None:
    from app.patients import _load, registry_path
    from app.tree_delete import retire_tree
    from ecgpipeline.paths import GENERATED_ROOT, UPLOADED_ROOT

    uploaded = Path(UPLOADED_ROOT)
    if not registry_path(uploaded).is_file():
        return
    known = {str(item.get("id") or "") for item in _load(uploaded).get("patients") or []}
    root = Path(GENERATED_ROOT) / "case_sessions"
    if not root.is_dir():
        return
    for child in list(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        marker = child / "patient_id.txt"
        if not marker.is_file():
            continue
        try:
            patient_id = marker.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not patient_id or patient_id in known:
            continue
        retire_tree(child, trash_root=root, background=True)


def _sweep_values_temp_files() -> None:
    """Remove ``patient_values-*.json.*.tmp`` leftovers. Runs inside the app-lock hold, so a
    temp file that is still being written is never swept."""
    from app.case_session_records import case_sessions_root
    from app.typed_values import is_values_tmp

    root = case_sessions_root()
    if not root.is_dir():
        return
    for folder in list(root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        for child in list(folder.iterdir()):
            if child.is_file() and is_values_tmp(child.name):
                try:
                    child.unlink(missing_ok=True)
                except OSError:
                    logger.warning("typed values temp file %s was left in place", child.name)


def sweep_on_startup() -> None:
    """Best-effort. A busy lock is logged and the process still serves."""
    from app.app_lock import background_app_lock
    from app.tree_delete import empty_trash, finish_markers

    roots = _roots()
    with background_app_lock() as held:
        if not held:
            logger.warning("startup sweep skipped; the app lock was busy")
            return
        for root in roots:
            finish_markers(root)
        _drop_unlisted_patients()
        _sweep_values_temp_files()
    for root in roots:
        empty_trash(root)
