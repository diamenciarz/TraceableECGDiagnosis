"""Resume a builder run after an unclean exit without discarding a newer autosave."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import replace_text
from graph_building.continuation import load_continuation, write_continuation
from graph_building.control import clear_stop
from graph_building.paths import RUN_MANIFEST_NAME
from graph_building.run_state import labelled_manifests

LIVE_STATUSES = {"running", "stopping"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def disk_run_status(run_path: Path) -> str:
    continuation = load_continuation(run_path)
    if continuation and continuation.get("status"):
        return str(continuation["status"])
    manifest_path = Path(run_path) / RUN_MANIFEST_NAME
    if not manifest_path.is_file():
        return ""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if isinstance(manifest, dict) and manifest.get("status"):
        return str(manifest["status"])
    return ""


def last_checkpoint_dir(run_path: Path) -> Path | None:
    """Labelled checkpoints are manifests in state/, not copied folders."""
    return None


def restore_run_from_last_checkpoint(run_path: Path) -> str | None:
    """Live state/ already holds the newest complete manifest. Nothing to copy.

    Returns the newest labelled checkpoint name, if any, for the stop note.
    """
    continuation = load_continuation(Path(run_path)) or {}
    extra = continuation.get("extra") if isinstance(continuation.get("extra"), dict) else {}
    name = str((extra or {}).get("last_checkpoint") or "").strip()
    if name:
        return name
    labelled = labelled_manifests(Path(run_path))
    if labelled:
        return labelled[-1][1]
    return None


def _agent_name(run_path: Path) -> str:
    continuation = load_continuation(run_path) or {}
    name = str(continuation.get("agent_name") or "").strip()
    if name:
        return name
    manifest_path = Path(run_path) / RUN_MANIFEST_NAME
    if not manifest_path.is_file():
        return ""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if isinstance(manifest, dict):
        return str(manifest.get("agent_name") or "").strip()
    return ""


def _patch_manifest_stopped(run_path: Path) -> None:
    path = Path(run_path) / RUN_MANIFEST_NAME
    if not path.is_file():
        return
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(manifest, dict):
        return
    manifest["status"] = "stopped"
    manifest["updated_at"] = _now()
    replace_text(path, json.dumps(manifest, indent=2) + "\n")


def mark_run_stopped(run_path: Path, *, note: str, checkpoint_name: str | None) -> dict[str, Any]:
    extra: dict[str, Any] = {"abandon": "unclean_exit"}
    if checkpoint_name:
        extra["last_checkpoint"] = checkpoint_name
    from graph_building.run_metadata import note_run_finished, run_last_activity_at

    note_run_finished(run_path, ended_at=run_last_activity_at(run_path))
    payload = write_continuation(
        run_path,
        status="stopped",
        agent_name=_agent_name(run_path),
        note=note,
        extra=extra,
    )
    _patch_manifest_stopped(run_path)
    try:
        clear_stop(run_path)
    except OSError:
        pass
    return payload


def unclean_exit_run(run_path: Path) -> dict[str, Any]:
    """Fill gaps from the last checkpoint and mark the run stopped.

    Completed or already-stopped runs are left alone. A running or stopping run
    copies a checkpoint file only when the live file is missing or older.
    """
    root = Path(run_path)
    status = disk_run_status(root)
    if status in {"completed", "stopped"}:
        return {"status": status, "restored": None, "skipped": True}
    checkpoint_name = restore_run_from_last_checkpoint(root)
    if checkpoint_name:
        note = (
            f"Unclean exit. Newest complete state is already on disk. "
            f"Last labelled checkpoint: {checkpoint_name}."
        )
    else:
        note = "Unclean exit. Newest complete state is already on disk."
    mark_run_stopped(root, note=note, checkpoint_name=checkpoint_name)
    return {"status": "stopped", "restored": checkpoint_name, "skipped": False}
