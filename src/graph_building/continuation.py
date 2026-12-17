"""Snapshot a graph-builder run so any later agent can continue it.

The contract is a JSON file plus a fixed set of sibling artifacts. A different
agent version may resume as long as it can read GraphML, node_history, memory,
and tasks.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import replace_text
from ecgpipeline.file_queue import file_access
from ecgpipeline.paths import repo_relative
from ecgpipeline.step_records import STEPS_DIRNAME, WORK_DIRNAME
from graph_building.paths import (
    CONTINUATION_FILENAME,
    WORKERS_FILENAME,
    RUN_DIR,
    MESSAGES_FILENAME,
    PROGRESS_FILENAME,
    RUN_MANIFEST_NAME,
    SKILLS_DIR,
    SOURCE_CATALOG_FILENAME,
    OPERATOR_PROMPT_FILENAME,
    CONTEXT_OFFLOAD_FILENAME,
    CONTEXT_REQUESTS_FILENAME,
)
from graph_building.run_state import (
    STORES,
    RunState,
    RunStateError,
    copy_manifest_to_run,
    persist_run,
    state_dir,
)

SCHEMA_VERSION = 1

# Store files live in state/ (see STORES). These stay at the run root.
LOG_ARTIFACTS: dict[str, str] = {
    "progress": str(PROGRESS_FILENAME),
    "steps": f"{WORK_DIRNAME}/{STEPS_DIRNAME}",
    "workers": str(WORKERS_FILENAME),
    "source_catalog": str(SOURCE_CATALOG_FILENAME),
    "run_manifest": str(RUN_MANIFEST_NAME),
    "operator_prompt": str(OPERATOR_PROMPT_FILENAME),
    "context_offload": str(CONTEXT_OFFLOAD_FILENAME),
    "context_requests": str(CONTEXT_REQUESTS_FILENAME),
    "messages": str(MESSAGES_FILENAME),
    "ecg_features": "ecg_features",
}

# Continuation interface: every registered store plus the unversioned run-root files.
ARTIFACTS: dict[str, str] = {
    **{name: f"{spec.stem}{spec.ext}" for name, spec in STORES.items()},
    **LOG_ARTIFACTS,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_parent_run(fork_from: str, runs_dir: Path | None = None) -> Path:
    """Return the folder that holds Graph.graphml (a run or a checkpoint)."""
    raw = str(fork_from or "").strip().replace("\\", "/").rstrip("/")
    if raw.lower().endswith("/graph.graphml"):
        raw = raw[: -len("/Graph.graphml")]
    if not raw:
        raise ValueError(
            f"fork_from must be a run or checkpoint folder under {repo_relative(RUN_DIR)}/."
        )
    root = Path(runs_dir) if runs_dir is not None else RUN_DIR
    parent = Path(raw)
    if not parent.is_absolute():
        parent = root / raw
    try:
        parent.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise FileNotFoundError(f"Cannot fork {raw!r}: path escapes the runs directory.") from exc
    if not parent.is_dir():
        raise FileNotFoundError(f"Cannot fork {raw!r}: folder not found at {parent}.")
    has_state = state_dir(parent).is_dir() and any(state_dir(parent).glob("manifest.v*.json"))
    if not has_state:
        raise FileNotFoundError(
            f"Cannot fork {raw!r}: missing {state_dir(parent)} manifest. "
            "The parent must have a complete state/ manifest (run scripts/migrate_run_state.py)."
        )
    return parent


def continuation_path(run_path: Path) -> Path:
    return Path(run_path) / CONTINUATION_FILENAME


def load_progress(run_path: Path) -> dict[str, Any]:
    path = Path(run_path) / PROGRESS_FILENAME
    with file_access(path):
        if not path.is_file():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return payload if isinstance(payload, dict) else {}


def write_progress(run_path: Path, percent: float, note: str = "") -> dict[str, Any]:
    value = max(0.0, min(100.0, float(percent)))
    payload = {
        "percent": round(value, 2),
        "note": str(note or "").strip(),
        "at": _now(),
    }
    replace_text(Path(run_path) / PROGRESS_FILENAME, json.dumps(payload, indent=2) + "\n")
    try:
        from run_records.hooks import notify_progress

        notify_progress(Path(run_path), payload["percent"], payload["note"])
    except Exception:
        pass
    return payload


def _present_artifacts(run_path: Path) -> dict[str, str]:
    present: dict[str, str] = {}
    root = Path(run_path)
    if state_dir(root).is_dir() and any(state_dir(root).glob("manifest.v*.json")):
        for name, spec in STORES.items():
            present[name] = f"{spec.stem}{spec.ext}"
    for key, relative in LOG_ARTIFACTS.items():
        target = root / relative
        if target.exists():
            present[key] = relative
    return present


def write_continuation(
    run_path: Path,
    *,
    status: str,
    agent_name: str,
    note: str = "",
    resume_hint: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write continuation.json describing how to resume this run."""
    root = Path(run_path)
    dest = continuation_path(root)
    with file_access(root / PROGRESS_FILENAME, dest):
        return _write_continuation(
            root,
            dest,
            status=status,
            agent_name=agent_name,
            note=note,
            resume_hint=resume_hint,
            extra=extra,
        )


def _write_continuation(
    root: Path,
    dest: Path,
    *,
    status: str,
    agent_name: str,
    note: str,
    resume_hint: str,
    extra: dict[str, Any] | None,
) -> dict[str, Any]:
    progress = load_progress(root)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "agent_name": agent_name,
        "run_name": root.name,
        "updated_at": _now(),
        "artifacts": _present_artifacts(root),
        "last_progress": progress,
        "note": str(note or "").strip(),
        "resume_hint": str(resume_hint or "").strip()
        or (
            "Load Graph.graphml, memory.json, tasks.json, and "
            "node_history.json. Continue encoding remaining diagnosis trees."
        ),
    }
    if extra:
        payload["extra"] = extra
    replace_text(dest, json.dumps(payload, indent=2) + "\n")
    return payload


def load_continuation(run_path: Path) -> dict[str, Any] | None:
    path = continuation_path(run_path)
    with file_access(path):
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return payload if isinstance(payload, dict) else None


def apply_operator_prompt(run_path: Path, text: str | None) -> None:
    """Write this run's operator prompt. None keeps an inherited file; empty deletes it."""
    if text is None:
        return
    path = Path(run_path) / OPERATOR_PROMPT_FILENAME
    stripped = str(text).strip()
    with file_access(path):
        if not stripped:
            if path.is_file():
                path.unlink()
            return
        replace_text(path, stripped + "\n")


def copy_continuation_artifacts(
    parent: Path,
    dest: Path,
    *,
    skip: list[str] | tuple[str, ...] = (),
    status: str = "continuing",
) -> list[str]:
    """Copy the continuation interface into a new run directory.

    Forks pass skip=messages.json so the child starts a new conversation.
    Store files are copied as one state manifest, not as root filenames.
    """
    dest.mkdir(parents=True, exist_ok=True)
    skipped = {str(item).replace("\\", "/") for item in skip}
    copied: list[str] = []
    parent = Path(parent)
    dest = Path(dest)
    if state_dir(parent).is_dir() and any(state_dir(parent).glob("manifest.v*.json")):
        try:
            copy_manifest_to_run(parent, dest)
            copied.append(str(state_dir(dest).relative_to(dest)))
        except RunStateError:
            pass
    for relative in LOG_ARTIFACTS.values():
        source = parent / relative
        target = dest / relative
        if relative in skipped:
            if target.is_file():
                target.unlink()
            elif target.is_dir():
                shutil.rmtree(target)
            continue
        if not source.exists():
            continue
        if source.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        copied.append(relative)
    parent_continuation = load_continuation(parent)
    try:
        inherited_from = str(parent.resolve().relative_to(RUN_DIR.resolve())).replace("\\", "/")
    except ValueError:
        inherited_from = parent.name
    if parent_continuation is not None:
        inherited = dict(parent_continuation)
        inherited["inherited_from"] = inherited_from
        inherited["status"] = status
        inherited["updated_at"] = _now()
        replace_text(
            dest / CONTINUATION_FILENAME,
            json.dumps(inherited, indent=2) + "\n",
        )
        copied.append(str(CONTINUATION_FILENAME))
    return copied


def _write_missing(path: Path, text: str) -> None:
    with file_access(path):
        if path.exists():
            return
        replace_text(path, text)


def seed_run_workspace(
    run_path: Path,
    *,
    agent_name: str = "",
    kg_builder: Any = None,
) -> None:
    """Create missing run files so stats and resume can read the folder from t=0.

    Existing files stay. Continue-from copies parent artifacts first, then this
    fills gaps. An empty start gets a builtin-ECG Graph.graphml.
    """
    root = Path(run_path)
    root.mkdir(parents=True, exist_ok=True)
    (root / SKILLS_DIR).mkdir(parents=True, exist_ok=True)

    _write_missing(root / SOURCE_CATALOG_FILENAME, json.dumps({"documents_root": "", "files": []}, indent=2) + "\n")
    _write_missing(root / CONTEXT_OFFLOAD_FILENAME, "")
    _write_missing(root / CONTEXT_REQUESTS_FILENAME, "")
    state = RunState.for_run(root)
    builder = kg_builder
    if builder is None:
        from graph_building.GraphBuilder import GraphBuilder

        builder = GraphBuilder()
    state.attach_graph(builder)
    if not state.persister.list_manifest_paths():
        persist_run(root)
    if not (root / PROGRESS_FILENAME).is_file():
        write_progress(root, 0, "started")
    if load_continuation(root) is None:
        write_continuation(
            root,
            status="running",
            agent_name=agent_name,
            note="Run in progress.",
        )
