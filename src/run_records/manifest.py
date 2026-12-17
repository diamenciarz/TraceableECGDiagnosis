"""``run_manifest.json`` for a KB build or an evaluation run.

Start, update, and finalize merge into the file. Keys this module does not
own are left in place. Evaluation-only values, including ``delineator``,
belong in ``metadata``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from ecgpipeline.atomic_io import replace_text
from run_records.gitinfo import git_snapshot, normalize_git
from run_records.hooks import notify_cost, notify_manifest, notify_status
from run_records.names import RECORDS_SCHEMA_VERSION, manifest_path
from run_records.redact import redact

_MISSING = object()

_EMPTY_TOKENS = {"prompt": 0, "completion": 0, "total": 0}

# Run-level total. Not a per-source provenance counter.
CONFLICTS_RESOLVED_WITHOUT_NEW_SOURCE = "conflicts_resolved_without_new_source"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _non_negative(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _conflict_total(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _require_conflict_total(manifest: Mapping[str, Any]) -> int:
    """Return the run total, or raise when an existing manifest lacks a valid one."""
    if CONFLICTS_RESOLVED_WITHOUT_NEW_SOURCE not in manifest:
        raise ValueError(
            f"run_manifest.json is missing {CONFLICTS_RESOLVED_WITHOUT_NEW_SOURCE}"
        )
    total = _conflict_total(manifest.get(CONFLICTS_RESOLVED_WITHOUT_NEW_SOURCE))
    if total is None:
        raise ValueError(
            f"{CONFLICTS_RESOLVED_WITHOUT_NEW_SOURCE} must be an integer >= 0"
        )
    return total


def _store_conflict_total(manifest: dict[str, Any], *, reset: bool) -> None:
    if reset:
        manifest[CONFLICTS_RESOLVED_WITHOUT_NEW_SOURCE] = 0
        return
    manifest[CONFLICTS_RESOLVED_WITHOUT_NEW_SOURCE] = _require_conflict_total(manifest)


def _read(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read {path.name}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return payload


def _read_lenient(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write(path: Path, manifest: dict[str, Any]) -> None:
    replace_text(path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def _tokens(value: Mapping[str, Any] | int | None) -> dict[str, int] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("tokens must be an int or a mapping")
    if isinstance(value, int):
        total = value
        return {"prompt": 0, "completion": 0, "total": total}
    if not isinstance(value, Mapping):
        raise TypeError("tokens must be an int or a mapping")
    prompt = int(value.get("prompt") or value.get("prompt_tokens") or 0)
    completion = int(value.get("completion") or value.get("completion_tokens") or 0)
    total = value.get("total")
    if total is None:
        total = prompt + completion
    return {"prompt": prompt, "completion": completion, "total": int(total)}


def _cost(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    return round(float(value), 8)


def _clean_sources(sources: Any) -> list[dict[str, str]] | None:
    if sources is None:
        return None
    rows: list[dict[str, str]] = []
    for item in sources:
        if isinstance(item, str):
            name = item.strip()
            if name:
                rows.append({"id": name, "version": ""})
            continue
        if not isinstance(item, dict):
            continue
        source_id = str(item.get("id") or item.get("source_id") or item.get("name") or "").strip()
        if not source_id:
            continue
        row = {"id": source_id, "version": str(item.get("version") or "").strip()}
        extractor_version = str(item.get("extractor_version") or "").strip()
        if extractor_version:
            row["extractor_version"] = extractor_version
        rows.append(row)
    return rows


def _clean_roles(roles: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if roles is None:
        return None
    cleaned: dict[str, Any] = {}
    for name, info in roles.items():
        role = str(name).strip()
        if not role:
            continue
        if not isinstance(info, dict):
            cleaned[role] = {"model": str(info), "settings": {}}
            continue
        model = str(info.get("model") or info.get("model_name") or "")
        settings = info.get("settings") if isinstance(info.get("settings"), dict) else {}
        extra = {
            key: value
            for key, value in info.items()
            if key not in {"model", "model_name", "settings"}
        }
        merged = redact({**extra, **settings})
        cleaned[role] = {
            "model": model,
            "settings": merged if isinstance(merged, dict) else {},
        }
    return cleaned


def _merge_roles(existing: Any, incoming: dict[str, Any]) -> dict[str, Any]:
    base = dict(existing) if isinstance(existing, dict) else {}
    for role, info in incoming.items():
        previous = base.get(role) if isinstance(base.get(role), dict) else {}
        settings = {}
        if isinstance(previous.get("settings"), dict):
            settings.update(previous["settings"])
        if isinstance(info.get("settings"), dict):
            settings.update(info["settings"])
        base[role] = {
            "model": info.get("model") or previous.get("model") or "",
            "settings": settings,
        }
    return base


def _metadata(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if not value:
        return {}
    cleaned = redact(dict(value))
    return cleaned if isinstance(cleaned, dict) else {}


def _notify(run_dir: Path, manifest: dict[str, Any]) -> None:
    notify_manifest(run_dir, manifest)
    notify_status(run_dir, str(manifest.get("status") or ""), "")
    tokens = manifest.get("tokens") if isinstance(manifest.get("tokens"), dict) else {}
    total = int(tokens.get("total") or 0)
    cost = manifest.get("cost_usd")
    notify_cost(run_dir, total, cost if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None)


def load_manifest(run_dir: Path) -> dict[str, Any]:
    """Return the manifest.

    A missing or unreadable file is an empty object. An existing manifest
    must include ``conflicts_resolved_without_new_source`` as an integer
    greater than or equal to 0.
    """
    path = manifest_path(run_dir)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    _require_conflict_total(payload)
    return payload


def start_manifest(
    run_dir: Path,
    *,
    roles: Mapping[str, Any] | None = None,
    sources: list[Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    kind: str = "kb_build",
    run_id: str | None = None,
    git: Mapping[str, Any] | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Open a run manifest.

    ``reset`` replaces start time, totals, roles, sources, and metadata.
    A later call with ``reset`` false keeps the original start time and totals
    and marks the run running again. A fresh start or ``reset`` sets
    ``conflicts_resolved_without_new_source`` to 0. Reopening a manifest that
    already has ``started_at`` requires that field to be an integer >= 0.
    ``git`` skips the git command when given.
    """
    root = Path(run_dir)
    cleaned_roles = _clean_roles(roles)
    cleaned_sources = _clean_sources(sources)
    cleaned_metadata = _metadata(metadata)
    git_info = normalize_git(git) if git is not None else git_snapshot()
    now = _now()
    path = manifest_path(root)
    manifest = _read_lenient(path)
    fresh = bool(reset) or not manifest.get("started_at")
    manifest["records_schema_version"] = RECORDS_SCHEMA_VERSION
    manifest["run_id"] = str(run_id or manifest.get("run_id") or root.name)
    manifest["kind"] = str(kind or manifest.get("kind") or "kb_build")
    manifest["status"] = "running"
    manifest["updated_at"] = now
    manifest["ended_at"] = None
    if fresh:
        manifest["started_at"] = now
        manifest["git"] = git_info
        manifest["roles"] = cleaned_roles or {}
        manifest["sources"] = cleaned_sources or []
        manifest["metadata"] = cleaned_metadata
        manifest["tokens"] = dict(_EMPTY_TOKENS)
        manifest["cost_usd"] = None
    else:
        if cleaned_roles:
            manifest["roles"] = _merge_roles(manifest.get("roles"), cleaned_roles)
        if cleaned_sources is not None:
            manifest["sources"] = cleaned_sources
        if cleaned_metadata:
            previous = manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}
            manifest["metadata"] = {**previous, **cleaned_metadata}
        if git is not None:
            manifest["git"] = git_info
        if "tokens" not in manifest:
            manifest["tokens"] = dict(_EMPTY_TOKENS)
        if "cost_usd" not in manifest:
            manifest["cost_usd"] = None
        if "sources" not in manifest:
            manifest["sources"] = []
        if "roles" not in manifest:
            manifest["roles"] = {}
        if "metadata" not in manifest:
            manifest["metadata"] = {}
        if "git" not in manifest:
            manifest["git"] = git_info
    _store_conflict_total(manifest, reset=fresh)
    _write(path, manifest)
    saved = dict(manifest)
    _notify(root, saved)
    return saved


def add_conflict_without_new_source(run_dir: Path, count: int = 1) -> dict[str, Any]:
    """Count resolved conflicts that credited no literature source.

    The total is ``conflicts_resolved_without_new_source`` on
    ``run_manifest.json``. Per-source ``conflicts_resolved`` is untouched.
    A missing manifest file starts at 0. An existing manifest must already
    hold an integer >= 0. A later ``start_manifest`` that opens the run
    resets the total to 0.
    """
    amount = _non_negative(count, CONFLICTS_RESOLVED_WITHOUT_NEW_SOURCE)
    root = Path(run_dir)
    path = manifest_path(root)
    existed = path.is_file()
    manifest = _read_lenient(path)
    if existed:
        current = _require_conflict_total(manifest)
    else:
        current = 0
    manifest[CONFLICTS_RESOLVED_WITHOUT_NEW_SOURCE] = current + amount
    manifest["records_schema_version"] = RECORDS_SCHEMA_VERSION
    manifest["updated_at"] = _now()
    _write(path, manifest)
    saved = dict(manifest)
    _notify(root, saved)
    return saved


def update_manifest(
    run_dir: Path,
    *,
    roles: Mapping[str, Any] | None = None,
    sources: list[Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    tokens: Mapping[str, Any] | int | None = None,
    cost_usd: Any = _MISSING,
    status: str | None = None,
    git: Mapping[str, Any] | None = None,
    refresh_git: bool = False,
    kind: str | None = None,
) -> dict[str, Any]:
    """Merge fields into an existing manifest. ``cost_usd=None`` clears the cost."""
    root = Path(run_dir)
    path = manifest_path(root)
    cleaned_roles = _clean_roles(roles)
    cleaned_sources = _clean_sources(sources)
    cleaned_metadata = _metadata(metadata) if metadata is not None else None
    manifest = _read(path)
    if manifest is None:
        raise FileNotFoundError(f"No manifest in {root}")
    if cleaned_roles:
        manifest["roles"] = _merge_roles(manifest.get("roles"), cleaned_roles)
    if cleaned_sources is not None:
        manifest["sources"] = cleaned_sources
    if cleaned_metadata is not None:
        previous = manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}
        manifest["metadata"] = {**previous, **cleaned_metadata}
    if tokens is not None:
        manifest["tokens"] = _tokens(tokens)
    if cost_usd is not _MISSING:
        manifest["cost_usd"] = _cost(cost_usd)
    if status is not None:
        manifest["status"] = str(status)
    if kind is not None:
        manifest["kind"] = str(kind)
    if refresh_git:
        manifest["git"] = git_snapshot()
    elif git is not None:
        manifest["git"] = normalize_git(git)
    manifest["records_schema_version"] = RECORDS_SCHEMA_VERSION
    manifest["updated_at"] = _now()
    _write(path, manifest)
    saved = dict(manifest)
    _notify(root, saved)
    return saved


def finalize_manifest(
    run_dir: Path,
    *,
    status: str = "completed",
    tokens: Mapping[str, Any] | int | None = None,
    cost_usd: Any = _MISSING,
    metadata: Mapping[str, Any] | None = None,
    ended_at: str | None = None,
) -> dict[str, Any]:
    """Set the end time, status, and totals. Safe to call once the run has stopped."""
    root = Path(run_dir)
    path = manifest_path(root)
    cleaned_metadata = _metadata(metadata) if metadata is not None else None
    manifest = _read(path)
    if manifest is None:
        raise FileNotFoundError(f"No manifest in {root}")
    if tokens is not None:
        manifest["tokens"] = _tokens(tokens)
    if cost_usd is not _MISSING:
        manifest["cost_usd"] = _cost(cost_usd)
    if cleaned_metadata is not None:
        previous = manifest.get("metadata") if isinstance(manifest.get("metadata"), dict) else {}
        manifest["metadata"] = {**previous, **cleaned_metadata}
    manifest["status"] = str(status or "completed")
    manifest["ended_at"] = str(ended_at) if ended_at else _now()
    manifest["records_schema_version"] = RECORDS_SCHEMA_VERSION
    manifest["updated_at"] = manifest["ended_at"]
    _write(path, manifest)
    saved = dict(manifest)
    _notify(root, saved)
    return saved
