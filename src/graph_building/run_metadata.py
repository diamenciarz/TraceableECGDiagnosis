"""Run manifest management: metadata files for every generated run."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import replace_text
from ecgpipeline.file_queue import file_access
from ecgpipeline.llm_cost import read_jsonl_dicts
from graph_building.continuation import load_progress
from graph_building.paths import (
    BUILDER_PID_FILENAME,
    RUN_DIR,
    RUN_MANIFEST_NAME,
    WORKERS_FILENAME,
)


MANIFEST_NAME = RUN_MANIFEST_NAME

_process_alive_check: Callable[[Path], bool] | None = None


def set_run_process_alive_check(check: Callable[[Path], bool] | None) -> None:
    """Register how to tell whether the builder process for a run is still alive."""
    global _process_alive_check
    _process_alive_check = check


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_manifest(
    run_path: Path,
    agent_name: str,
    model_info: dict[str, str],
    status: str,
    document_overview: list[dict[str, Any]] | None = None,
    final_graph_path: str | Path | None = None,
    checkpoint_history: list[dict[str, Any]] | None = None,
    audit_history: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
    error_info: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write (or update) the run manifest with current metadata."""
    run_path = Path(run_path)
    manifest_path = run_path / MANIFEST_NAME
    with file_access(manifest_path):
        return _write_manifest(
            run_path,
            manifest_path,
            agent_name=agent_name,
            model_info=model_info,
            status=status,
            document_overview=document_overview,
            final_graph_path=final_graph_path,
            checkpoint_history=checkpoint_history,
            audit_history=audit_history,
            metrics=metrics,
            error_info=error_info,
            extra=extra,
        )


def _write_manifest(
    run_path: Path,
    manifest_path: Path,
    *,
    agent_name: str,
    model_info: dict[str, str],
    status: str,
    document_overview: list[dict[str, Any]] | None,
    final_graph_path: str | Path | None,
    checkpoint_history: list[dict[str, Any]] | None,
    audit_history: list[dict[str, Any]] | None,
    metrics: dict[str, Any] | None,
    error_info: dict[str, Any] | None,
    extra: dict[str, Any] | None,
) -> Path:
    manifest: dict[str, Any]
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    else:
        manifest = {}

    manifest.update(
        {
            "agent_name": agent_name,
            "run_path": str(run_path),
            "model": model_info,
            "status": status,
            "updated_at": _now(),
        }
    )

    if "created_at" not in manifest:
        manifest["created_at"] = _now()

    if document_overview is not None:
        manifest["document_overview"] = document_overview

    if final_graph_path is not None:
        manifest["final_graph_path"] = str(final_graph_path)

    if checkpoint_history is not None:
        manifest["checkpoint_history"] = checkpoint_history

    if audit_history is not None:
        manifest["audit_history"] = audit_history

    if metrics is not None:
        manifest["metrics"] = metrics

    if error_info is not None:
        manifest["error"] = error_info

    if extra is not None:
        manifest["extra"] = {**(manifest.get("extra") or {}), **extra}

    replace_text(manifest_path, json.dumps(manifest, indent=2))
    return manifest_path


def list_runs() -> list[str]:
    """Return a list of run folder names, newest first."""
    if not RUN_DIR.exists():
        return []

    runs = [
        p.name
        for p in RUN_DIR.iterdir()
        if p.is_dir() and (p / MANIFEST_NAME).exists()
    ]
    runs.sort(reverse=True)
    return runs


def get_run_metadata(run_name: str) -> dict[str, Any]:
    """Load the manifest for a named run."""
    manifest_path = RUN_DIR / run_name / MANIFEST_NAME
    with file_access(manifest_path):
        if not manifest_path.exists():
            return {"error": f"Run '{run_name}' not found or has no manifest."}
        return json.loads(manifest_path.read_text(encoding="utf-8"))


def _load_manifest(run_path: Path) -> dict[str, Any]:
    """Load the manifest for timing fields.

    A missing or unreadable file is an empty object. This reader does not
    interpret ``conflicts_resolved_without_new_source``; ``load_manifest``
    is the reader that requires that field. A normal build calls
    ``start_manifest`` (which writes 0) before ``note_run_started``.
    """
    path = Path(run_path) / MANIFEST_NAME
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _save_manifest(run_path: Path, manifest: dict[str, Any]) -> None:
    replace_text(Path(run_path) / MANIFEST_NAME, json.dumps(manifest, indent=2) + "\n")


def _parse_iso(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _coerce_ended_at(ended_at: datetime | str | None) -> datetime:
    if ended_at is None:
        return _utc_now()
    if isinstance(ended_at, datetime):
        if ended_at.tzinfo is None:
            return ended_at.replace(tzinfo=timezone.utc)
        return ended_at
    parsed = _parse_iso(str(ended_at))
    return parsed if parsed is not None else _utc_now()


def _segment_seconds(started: str, ended_at: datetime) -> float:
    begin = _parse_iso(started)
    if begin is None:
        return 0.0
    end = _coerce_ended_at(ended_at)
    return max(0.0, (end - begin).total_seconds())


def _newest_iso(candidates: list[str]) -> str | None:
    best: datetime | None = None
    best_raw: str | None = None
    for raw in candidates:
        if not raw:
            continue
        parsed = _parse_iso(raw)
        if parsed is None:
            continue
        if best is None or parsed > best:
            best = parsed
            best_raw = raw
    return best_raw


def run_last_activity_at(run_path: Path) -> str:
    """Newest activity timestamp for a run, or manifest updated_at / now."""
    root = Path(run_path)
    stamps: list[str] = []
    progress = load_progress(root)
    at = progress.get("at")
    if isinstance(at, str) and at:
        stamps.append(at)
    from ecgpipeline.step_records import cost_rows, execution_rows, standalone_work_dir

    work = standalone_work_dir(root)
    for rows, key in (
        (execution_rows(work), "timestamp"),
        (read_jsonl_dicts(root / WORKERS_FILENAME), "at"),
        (cost_rows(work), "at"),
    ):
        for row in rows:
            value = row.get(key)
            if isinstance(value, str) and value:
                stamps.append(value)
    newest = _newest_iso(stamps)
    if newest:
        return newest
    manifest = _load_manifest(root)
    updated = manifest.get("updated_at")
    if isinstance(updated, str) and updated:
        return updated
    return _now()


def _pid_file_alive(run_path: Path) -> bool:
    path = Path(run_path) / BUILDER_PID_FILENAME
    if not path.is_file():
        return False
    try:
        raw = path.read_text(encoding="utf-8").strip()
        payload = json.loads(raw) if raw.startswith("{") else {"pid": int(raw)}
        pid = int(payload.get("pid"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _run_process_alive(run_path: Path, *, process_alive: Callable[[Path], bool] | None) -> bool:
    check = process_alive or _process_alive_check or _pid_file_alive
    return check(Path(run_path))


def note_run_started(run_path: Path) -> None:
    """Start a runtime segment. A second call while one is open does not reset it."""
    with file_access(Path(run_path) / MANIFEST_NAME):
        manifest = _load_manifest(run_path)
        if not manifest or manifest.get("segment_started_at"):
            return
        now = _now()
        manifest["segment_started_at"] = now
        manifest["updated_at"] = now
        _save_manifest(run_path, manifest)


def note_run_finished(run_path: Path, ended_at: datetime | str | None = None) -> None:
    """Add the open segment to elapsed_s and clear it. Safe to call twice."""
    end = _coerce_ended_at(ended_at)
    with file_access(Path(run_path) / MANIFEST_NAME):
        manifest = _load_manifest(run_path)
        if not manifest:
            return
        elapsed = float(manifest.get("elapsed_s") or 0)
        started = manifest.get("segment_started_at")
        if isinstance(started, str) and started:
            elapsed += _segment_seconds(started, end)
        manifest["elapsed_s"] = round(max(0.0, elapsed), 3)
        manifest["segment_started_at"] = None
        manifest["updated_at"] = _now()
        _save_manifest(run_path, manifest)


def run_runtime(
    run_path: Path,
    *,
    process_alive: Callable[[Path], bool] | None = None,
) -> dict[str, Any]:
    """Saved runtime plus the open segment, if the run process is still alive."""
    root = Path(run_path)
    manifest_path = root / MANIFEST_NAME
    with file_access(manifest_path):
        manifest = _load_manifest(root)
        started = manifest.get("segment_started_at")
        open_segment = isinstance(started, str) and bool(started)
        stale = open_segment and not _run_process_alive(root, process_alive=process_alive)
    if stale:
        note_run_finished(root, ended_at=run_last_activity_at(root))
        with file_access(manifest_path):
            manifest = _load_manifest(root)
    elapsed = float(manifest.get("elapsed_s") or 0)
    started = manifest.get("segment_started_at")
    running = isinstance(started, str) and bool(started)
    if running:
        elapsed += _segment_seconds(str(started), _utc_now())
    return {"elapsed_s": round(max(0.0, elapsed), 3), "running": running}


def update_manifest_field(run_name: str, **fields: Any) -> Path:
    """Partial update of a run manifest. Missing top-level keys are created."""
    run_path = RUN_DIR / run_name
    manifest_path = run_path / MANIFEST_NAME
    with file_access(manifest_path):
        if not manifest_path.exists():
            raise FileNotFoundError(f"No manifest for run '{run_name}'")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(fields)
        manifest["updated_at"] = _now()
        replace_text(manifest_path, json.dumps(manifest, indent=2))
    return manifest_path
