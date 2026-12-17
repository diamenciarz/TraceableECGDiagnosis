"""Read-only inspector API. Run files go through ``run_records.reader``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from run_records.names import MANIFEST_FILENAME
from run_records.reader import (
    DEFAULT_CALL_PAGE_SIZE,
    MANIFEST_RUN_KINDS,
    iter_run_dirs,
    manifest_kind,
    page_agent_calls,
    read_run,
    run_listing_dict,
    run_tree_dict,
)

# Top-level list rows for these sources are folders that contain a manifest.
_MANIFEST_SOURCES = frozenset({"build", "evaluation", "mapping", "mapping-lead", "case"})
_SKIP_DIR_NAMES = frozenset(
    {
        "work",
        "attempts",
        "by-digest",
        "state",
        "workers",
        "jobs",
        "children",
        "context",
        ".trash",
        ".deleting",
    }
)


def reasoning_runs_root() -> Path:
    from reasoning.paths import REASONING_RUNS_ROOT

    return Path(REASONING_RUNS_ROOT)


def build_runs_root() -> Path:
    from ecgpipeline.paths import RUNS_DIR

    return Path(RUNS_DIR)


def evaluation_runs_root() -> Path:
    from ecgpipeline.paths import GENERATED_ROOT

    return Path(GENERATED_ROOT) / "evaluation_setups"


def mapping_runs_root() -> Path:
    from mapping.paths import RUNS_DIR

    return Path(RUNS_DIR)


def mapping_lead_runs_root() -> Path:
    from mapping.paths import LEAD_RUNS_DIR

    return Path(LEAD_RUNS_DIR)


def case_runs_root() -> Path:
    from ecgpipeline.paths import GENERATED_ROOT

    return Path(GENERATED_ROOT) / "case_sessions"


# One table. ``run_id`` is ``<source>:<path relative to that source's root>``.
# Lambdas look the root functions up at call time so tests can replace them.
RUN_SOURCES: dict[str, Callable[[], Path]] = {
    "build": lambda: build_runs_root(),
    "reasoning": lambda: reasoning_runs_root(),
    "evaluation": lambda: evaluation_runs_root(),
    "mapping": lambda: mapping_runs_root(),
    "mapping-lead": lambda: mapping_lead_runs_root(),
    "case": lambda: case_runs_root(),
}


def _source_root(source: str) -> Path:
    resolver = RUN_SOURCES.get(source)
    if resolver is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="unknown run source")
    return Path(resolver()).resolve()


def _split_run_id(run_id: str) -> tuple[str, str]:
    raw = str(run_id or "").replace("\\", "/").strip().strip("/")
    if not raw or raw.startswith("/") or ".." in raw.split("/"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="invalid run id")
    if ":" not in raw:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="invalid run id")
    source, relative = raw.split(":", 1)
    relative = relative.strip().strip("/")
    if source not in RUN_SOURCES or not relative or ".." in relative.split("/"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="invalid run id")
    return source, relative


def _raw_relative(run_id: str) -> str:
    text = str(run_id or "")
    if ":" not in text:
        return ""
    return text.split(":", 1)[1]


def _precheck_run_relative(relative: str, root: Path) -> None:
    """Refuse UNC, drive, rooted, and trailing-dot text before join or resolve."""
    from app.folder_confine import refuse_unconfined
    from ecgpipeline.portable_paths import InvalidFolderPath, OutsideFolderPath

    try:
        refuse_unconfined(relative, [root], base=root, allow_exact_root=True)
    except (InvalidFolderPath, OutsideFolderPath) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="invalid run id") from exc


def resolve_run_dir(run_id: str) -> tuple[str, str, Path]:
    source, relative = _split_run_id(run_id)
    root = _source_root(source)
    _precheck_run_relative(_raw_relative(run_id), root)
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="invalid run id") from exc
    if not candidate.is_dir():
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="run not found")
    return source, relative, candidate


def _prefixed(source: str, folder: Path, root: Path) -> str:
    relative = folder.resolve().relative_to(root).as_posix()
    return f"{source}:{relative}"


def _iter_manifest_children(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    found: list[Path] = []
    try:
        children = sorted(root.iterdir(), key=lambda item: item.name)
    except OSError:
        return []
    for child in children:
        if child.is_dir() and (child / MANIFEST_FILENAME).is_file():
            found.append(child)
    return found


def _walk_manifests(root: Path, *, max_depth: int) -> list[Path]:
    if not root.is_dir() or max_depth < 1:
        return []
    found: list[Path] = []

    def walk(current: Path, depth: int) -> None:
        if (current / MANIFEST_FILENAME).is_file() and manifest_kind(current) in MANIFEST_RUN_KINDS:
            found.append(current)
            return
        if depth >= max_depth:
            return
        try:
            children = sorted(current.iterdir(), key=lambda item: item.name)
        except OSError:
            return
        for child in children:
            if not child.is_dir() or child.name in _SKIP_DIR_NAMES:
                continue
            walk(child, depth + 1)

    walk(root, 0)
    return found


def _iter_source_runs(source: str, root: Path) -> list[Path]:
    """Source-scoped listing. Never walks another source and then guesses."""
    if not root.is_dir():
        return []
    if source == "reasoning":
        # Marker / cost-only rows belong here. A manifest-kind folder does not.
        return [
            path
            for path in iter_run_dirs(root)
            if manifest_kind(path) not in MANIFEST_RUN_KINDS
        ]
    if source == "build":
        return [
            path
            for path in _iter_manifest_children(root)
            if manifest_kind(path) == "kb_build"
        ]
    if source == "evaluation":
        # Jobs only: evaluation_setups/runs/<job_id> with a manifest. Not attempts.
        return [
            path
            for path in _iter_manifest_children(root / "runs")
            if manifest_kind(path) == "evaluation_job"
        ]
    if source == "mapping":
        return [path for path in _walk_manifests(root, max_depth=3) if manifest_kind(path) == "mapping"]
    if source == "mapping-lead":
        return [
            path
            for path in _walk_manifests(root, max_depth=3)
            if manifest_kind(path) == "mapping_lead"
        ]
    if source == "case":
        return [
            path
            for path in _walk_manifests(root, max_depth=3)
            if manifest_kind(path) == "case_session"
        ]
    return []


def _selected_sources(source: str | None) -> list[str]:
    chosen = str(source or "").strip()
    if not chosen:
        return list(RUN_SOURCES)
    if chosen not in RUN_SOURCES:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="unknown run source")
    return [chosen]


def list_inspector_runs(source: str | None = None) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in _selected_sources(source):
        root = _source_root(name)
        for folder in _iter_source_runs(name, root):
            run = read_run(folder, include_calls=False)
            if name in _MANIFEST_SOURCES and manifest_kind(folder) not in MANIFEST_RUN_KINDS:
                continue
            if name == "reasoning" and manifest_kind(folder) in MANIFEST_RUN_KINDS:
                continue
            payload = run_listing_dict(run)
            payload["run_id"] = _prefixed(name, folder, root)
            payload["source"] = name
            _interrupt_closed_case(folder, payload)
            rows.append(payload)
    rows.sort(key=lambda item: str(item.get("run_id") or ""))
    return {"runs": rows}


def inspector_run_tree(run_id: str) -> dict[str, Any]:
    source, relative, folder = resolve_run_dir(run_id)
    run = read_run(folder, include_calls=False)
    payload = run_tree_dict(run)
    payload["run_id"] = f"{source}:{relative}"
    payload["source"] = source
    _interrupt_closed_case(folder, payload)
    return payload


def inspector_agent_calls(
    run_id: str,
    agent_id: str,
    offset: int = 0,
    limit: int = DEFAULT_CALL_PAGE_SIZE,
) -> dict[str, Any]:
    source, relative, folder = resolve_run_dir(run_id)
    run = read_run(folder, include_calls=True)
    page = page_agent_calls(run, agent_id, offset=offset, limit=limit)
    if not page["found"]:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="agent not found")
    page.pop("found", None)
    page["run_id"] = f"{source}:{relative}"
    return page


def _interrupt_closed_case(folder: Path, payload: dict[str, Any]) -> None:
    """A case session left ``running`` with no live session is interrupted.

    The kernel reader does not guess liveness. This is the app-layer check
    against ``CaseSession``'s in-memory table.
    """
    if str(payload.get("kind") or "") != "case_session" or str(payload.get("status") or "") != "running":
        return
    from app.case_session import _SESSIONS
    from ecgpipeline.store_writer import read_json

    manifest = read_json(folder / MANIFEST_FILENAME) or {}
    meta = manifest.get("metadata") if isinstance(manifest, dict) else {}
    session_id = str((meta or {}).get("session_id") or "")
    if session_id and session_id in _SESSIONS:
        return
    payload["status"] = "interrupted"
    for phase in payload.get("phases") or []:
        if isinstance(phase, dict) and phase.get("status") == "running":
            phase["status"] = "interrupted"


def _path_parts(path: str) -> tuple[str, list[str]] | None:
    """Split a path into a kind and parts. ``..`` is rejected. Drive letters are lowercased."""
    text = str(path or "").replace("\\", "/").strip()
    if not text or "\x00" in text:
        return None
    unc = text.startswith("//")
    pieces = text.split("/")
    if any(piece == ".." for piece in pieces):
        return None
    parts = [piece for piece in pieces if piece not in {"", "."}]
    if not parts:
        return None
    if unc:
        return "unc", [part.lower() for part in parts[:2]] + parts[2:]
    head = parts[0]
    if len(head) >= 2 and head[1] == ":":
        return "drive", [head[0].lower() + head[1:]] + parts[1:]
    return "posix", parts


def run_id_under_roots(path: str, roots: dict[str, str]) -> str | None:
    """Return ``source:relative`` for ``path`` under the longest matching root.

    Separators ``\\`` and ``/`` match. Drive letters compare case-insensitively.
    A path that leaves every root, or that contains ``..``, is ``None``.
    The relative part uses forward slashes.
    """
    parsed = _path_parts(path)
    if parsed is None:
        return None
    kind, parts = parsed
    best: tuple[int, str, str] | None = None
    for source, root in roots.items():
        root_parsed = _path_parts(root)
        if root_parsed is None or root_parsed[0] != kind:
            continue
        root_parts = root_parsed[1]
        if len(root_parts) > len(parts):
            continue
        if kind == "posix":
            if parts[: len(root_parts)] != root_parts:
                continue
        elif [item.lower() for item in parts[: len(root_parts)]] != [item.lower() for item in root_parts]:
            continue
        relative_parts = parts[len(root_parts) :]
        if not relative_parts:
            continue
        relative = "/".join(relative_parts)
        if best is None or len(root_parts) > best[0]:
            best = (len(root_parts), source, relative)
    if best is None:
        return None
    return f"{best[1]}:{best[2]}"


def run_id_for_path(path: Path | str) -> str | None:
    """Id of a run folder, or ``None`` when it is outside every source."""
    text = str(path or "")
    if not text or ".." in text.replace("\\", "/").split("/"):
        return None
    try:
        resolved = Path(text).resolve()
    except (OSError, ValueError):
        return None
    if not resolved.is_dir():
        return None
    roots = {name: str(resolver().resolve()) for name, resolver in RUN_SOURCES.items()}
    return run_id_under_roots(resolved.as_posix(), roots)
