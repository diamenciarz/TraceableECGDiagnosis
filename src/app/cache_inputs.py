"""Declared inputs for generated caches, and the owner of "signal context changed".

Each ``*_cache.py`` module under ``app`` (and ``symptom_detection.delineation_cache``, ``symptom_detection.rule_cache``) sets ``CACHE_NAME`` and ``CACHE_INPUTS``.
This registry is the one list. A cache that depended on signal context is deleted
here; a cache that did not is left on disk. There is no version tag.

Caches that declare ``kb_id`` read that id from ``cache_input_versions`` and
keep a separate directory (or hash) per knowledge base. Switching the active
KB does not call this module: those files stay. Deleting a KB does, through
``knowledge_base_deleted``.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from pathlib import Path
from typing import FrozenSet

from symptom_detection.cache_input_versions import KB_HASH, KB_ID, SIGNAL_CONTEXT

PATIENT_ID = "patient_id"
SIGNAL_ID = "signal_id"
SIGNAL_CONTENT = "signal_content"
DELINEATION_STRATEGY = "delineation_strategy"
REASONING_DOCUMENTS = "reasoning_documents"
VALUES_SNAPSHOT = "values_snapshot"
LITERATURE = "literature"


@dataclass(frozen=True)
class CacheDeclaration:
    name: str
    inputs: FrozenSet[str]
    clear: Callable[..., int] | None
    reason: str
    clear_kb: Callable[..., int] | None = None


def registered_caches() -> tuple[CacheDeclaration, ...]:
    from app import book_cache
    from app import context_tabs_cache
    from symptom_detection import delineation_cache
    from app import diagnosis_match_cache
    from app import patient_assignment_cache
    from app import reasoning_cache
    from symptom_detection import rule_cache

    return (
        CacheDeclaration(
            patient_assignment_cache.CACHE_NAME,
            frozenset(patient_assignment_cache.CACHE_INPUTS),
            patient_assignment_cache.clear_for_signal_context,
            "Patient-node values are extracted from signal context (and patient notes).",
            patient_assignment_cache.clear_for_kb,
        ),
        CacheDeclaration(
            rule_cache.CACHE_NAME,
            frozenset(rule_cache.CACHE_INPUTS),
            rule_cache.clear_for_signal_context,
            "Rule snapshots use the Patient-node values from assignment.",
            rule_cache.clear_for_kb,
        ),
        CacheDeclaration(
            reasoning_cache.CACHE_NAME,
            frozenset(reasoning_cache.CACHE_INPUTS),
            reasoning_cache.clear_for_signal_context,
            "Reasoning overlays, logs, and reports are derived from the case context.",
            reasoning_cache.clear_for_kb,
        ),
        CacheDeclaration(
            context_tabs_cache.CACHE_NAME,
            frozenset(context_tabs_cache.CACHE_INPUTS),
            context_tabs_cache.clear_for_signal_context,
            "Signal-context wiki tabs are hashed from mapped patient values.",
            context_tabs_cache.clear_for_kb,
        ),
        CacheDeclaration(
            delineation_cache.CACHE_NAME,
            frozenset(delineation_cache.CACHE_INPUTS),
            None,
            "Delineation is keyed by signal, strategy, and fiducial-order version.",
        ),
        CacheDeclaration(
            diagnosis_match_cache.CACHE_NAME,
            frozenset(diagnosis_match_cache.CACHE_INPUTS),
            None,
            "Compare-KB matcher decisions are keyed by the two knowledge-base paths.",
            diagnosis_match_cache.clear_for_kb,
        ),
        CacheDeclaration(
            book_cache.CACHE_NAME,
            frozenset(book_cache.CACHE_INPUTS),
            None,
            "Source Viewer indexes are keyed by literature file and edition.",
        ),
    )


def signal_context_changed(patient_id: str, signal_id: str) -> dict[str, int]:
    """Delete every cache that declares signal context, for this patient and signal.

    Does not start mapping or a paid reasoning run. Advances the context
    generation and stops in-progress reasoning runs and analysis jobs that
    depend on this case, so they cannot rewrite results. Delineation files
    already on disk stay.
    """
    ident = str(patient_id or "").strip()
    recording = str(signal_id or "").strip()
    deleted: dict[str, int] = {}
    if not ident or not recording:
        return deleted
    refuse_signal_runs(recording)
    from symptom_detection.cache_input_versions import invalidate_signal_context

    invalidate_signal_context(ident, recording)
    for cache in registered_caches():
        if SIGNAL_CONTEXT not in cache.inputs:
            continue
        if cache.clear is None:
            continue
        deleted[cache.name] = int(cache.clear(ident, recording) or 0)
    from app.case_session import notify_signal_context_changed

    notify_signal_context_changed(ident, recording)
    return deleted


def knowledge_base_deleted(
    kb_hash: str = "",
    graph_path: str = "",
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    """Stop jobs for this KB and delete every cache that declares ``kb_hash``.

    ``kb_hash`` is the content hash. ``graph_path`` is accepted for callers that
    still have a path; the hash is resolved from it. Dry-run returns the same
    per-store counts without deleting. Delineation and dataset files stay.
    """
    from app.cache_resolve import kb_hash_for
    from app.kb_identity import mark_kb_deleted

    ident = str(kb_hash or "").strip() or kb_hash_for(graph_path)
    path = str(graph_path or "").strip()
    deleted: dict[str, int] = {}
    if not ident and not path:
        return deleted
    from symptom_detection.cache_input_versions import invalidate_kb

    if dry_run:
        for cache in registered_caches():
            if KB_HASH not in cache.inputs and KB_ID not in cache.inputs:
                continue
            if cache.clear_kb is None:
                continue
            deleted[cache.name] = int(cache.clear_kb(path, kb_hash=ident, dry_run=True) or 0)
        deleted["reasoning_runs"] = int(_clear_reasoning_runs(ident, path, dry_run=True) or 0)
        return deleted

    # Run start and Continue take this same lock, including runs under a KB
    # that is not the active one. Hold it from the running check through the
    # hash mark and the cache clears, so a run cannot start in between.
    from app.app_lock import user_app_lock
    from app.tree_delete import RUN_BUSY_DETAIL, refuse_if_running

    with user_app_lock():
        targets = _reasoning_run_targets(ident, path)
        refuse_if_running(targets, busy_detail=RUN_BUSY_DETAIL)
        # One more look before any write. A run recorded during the first
        # check still refuses with the hash, the caches, and the folders unchanged.
        refuse_if_running(targets, busy_detail=RUN_BUSY_DETAIL)
        if path:
            invalidate_kb(path)
        mark_kb_deleted(ident)
        for cache in registered_caches():
            if KB_HASH not in cache.inputs and KB_ID not in cache.inputs:
                continue
            if cache.clear_kb is None:
                continue
            deleted[cache.name] = int(cache.clear_kb(path, kb_hash=ident) or 0)
        deleted["reasoning_runs"] = int(_clear_reasoning_runs(ident, path) or 0)
    return deleted


def refuse_signal_runs(signal_id: str) -> None:
    """Raise ``TreeBusy`` before a context edit when one of its runs is running."""
    from app.reasoning_cache import reasoning_run_dirs_for_signal
    from app.tree_delete import RUN_BUSY_DETAIL, refuse_if_running

    recording = str(signal_id or "").strip()
    if not recording:
        return
    refuse_if_running(reasoning_run_dirs_for_signal(recording), busy_detail=RUN_BUSY_DETAIL)


def _reasoning_run_targets(kb_hash: str, graph_path: str) -> list[Path]:
    from symptom_detection.cache_input_versions import kb_dir
    from reasoning.paths import REASONING_RUNS_ROOT
    from app.tree_delete import hidden_part

    roots: list[Path] = []
    if graph_path:
        folder = REASONING_RUNS_ROOT / kb_dir(graph_path)
        if folder.is_dir():
            roots.append(folder)
    if kb_hash:
        hashed = REASONING_RUNS_ROOT / "".join(
            ch if ch.isalnum() or ch in "-_" else "_" for ch in kb_hash
        )
        if hashed.is_dir() and hashed not in roots:
            roots.append(hashed)
    if REASONING_RUNS_ROOT.is_dir() and kb_hash:
        for child in REASONING_RUNS_ROOT.iterdir():
            if hidden_part(child):
                continue
            stamp = child / "kb_hash.txt"
            if stamp.is_file() and stamp.read_text(encoding="utf-8").strip() == kb_hash:
                roots.append(child)
    seen: set[Path] = set()
    targets: list[Path] = []
    for folder in roots:
        if folder in seen or not folder.is_dir() or hidden_part(folder):
            continue
        seen.add(folder)
        targets.append(folder)
    return targets


def _clear_reasoning_runs(kb_hash: str, graph_path: str, *, dry_run: bool = False) -> int:
    from reasoning.paths import REASONING_RUNS_ROOT
    from app.tree_delete import retire_trees

    targets = _reasoning_run_targets(kb_hash, graph_path)
    removed = sum(1 for folder in targets for item in folder.rglob("*") if item.is_file())
    if targets and not dry_run:
        retire_trees(targets, trash_root=REASONING_RUNS_ROOT, background=False)
    return removed


__all__ = [
    "CacheDeclaration",
    "DELINEATION_STRATEGY",
    "KB_HASH",
    "KB_ID",
    "LITERATURE",
    "PATIENT_ID",
    "REASONING_DOCUMENTS",
    "SIGNAL_CONTENT",
    "SIGNAL_CONTEXT",
    "SIGNAL_ID",
    "VALUES_SNAPSHOT",
    "knowledge_base_deleted",
    "refuse_signal_runs",
    "registered_caches",
    "signal_context_changed",
]

