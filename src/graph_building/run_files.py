"""Read versioned run state files for the viewer and offline tools."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graph_building.run_state import Persister, STORES


@dataclass(frozen=True)
class CurrentState:
    """Newest parseable state manifest whose listed files exist (no hash check)."""

    run_dir: Path
    version: int
    manifest_path: Path
    files: dict[str, Path]

    def path_for(self, store_name: str) -> Path:
        try:
            return self.files[store_name]
        except KeyError as exc:
            raise FileNotFoundError(
                f"store {store_name!r} is not in the current state manifest for {self.run_dir}"
            ) from exc


def parse_run_ref(raw: str) -> tuple[str, str | None]:
    """Split a viewer graph path into ``(run, checkpoint_label or None)``.

    ``run/Graph.graphml`` → ``("run", None)``.
    ``run/checkpoints/0001_dx/Graph.graphml`` → ``("run", "0001_dx")``.
    """
    value = str(raw or "").strip().replace("\\", "/").rstrip("/")
    if value.lower().endswith("/graph.graphml"):
        value = value[: -len("/Graph.graphml")]
    parts = [part for part in value.split("/") if part]
    if len(parts) >= 3:
        try:
            idx = parts.index("checkpoints")
        except ValueError:
            idx = -1
        if idx >= 1 and idx + 1 < len(parts):
            return "/".join(parts[:idx]), parts[idx + 1]
    return "/".join(parts) if parts else value, None


def _files_if_complete(persister: Persister, payload: dict[str, Any]) -> dict[str, Path] | None:
    files_meta = payload.get("files")
    if not isinstance(files_meta, dict):
        return None
    resolved: dict[str, Path] = {}
    for name, meta in files_meta.items():
        if name not in STORES or not isinstance(meta, dict):
            continue
        relative = str(meta.get("path") or "").strip()
        if not relative:
            return None
        path = persister.state_dir / relative
        if not path.is_file():
            return None
        resolved[name] = path
    return resolved


def current_state(run_dir: Path) -> CurrentState | None:
    """Return the newest complete manifest, or ``None`` when there is no state dir."""
    root = Path(run_dir)
    persister = Persister(root)
    for version, manifest_path in persister.list_manifest_paths():
        payload = persister.read_manifest(manifest_path)
        if payload is None:
            continue
        resolved = _files_if_complete(persister, payload)
        if resolved is None:
            continue
        return CurrentState(
            run_dir=root,
            version=int(version),
            manifest_path=manifest_path,
            files=resolved,
        )
    return None


def labelled_state(run_dir: Path, label: str) -> CurrentState | None:
    """Return the labelled checkpoint manifest whose files exist, or ``None``."""
    needle = str(label or "").strip()
    if not needle:
        return current_state(run_dir)
    root = Path(run_dir)
    persister = Persister(root)
    matches: list[CurrentState] = []
    for version, manifest_path in persister.list_manifest_paths():
        payload = persister.read_manifest(manifest_path)
        if payload is None:
            continue
        name = str(payload.get("label") or "")
        if name != needle and not name.endswith(f"_{needle}") and needle not in name:
            continue
        resolved = _files_if_complete(persister, payload)
        if resolved is None:
            continue
        matches.append(
            CurrentState(
                run_dir=root,
                version=int(version),
                manifest_path=manifest_path,
                files=resolved,
            )
        )
    if not matches:
        return None
    return max(matches, key=lambda item: item.version)


def state_for(run_dir: Path, label: str | None = None) -> CurrentState | None:
    if label:
        return labelled_state(run_dir, label)
    return current_state(run_dir)


def read_run_file(
    path: Path,
    *,
    run_dir: Path | None = None,
    store_name: str | None = None,
) -> bytes:
    """Read a file in one shot with short retries on transient OS errors."""
    target = Path(path)
    last_error: OSError | None = None
    for attempt in range(3):
        try:
            return target.read_bytes()
        except (PermissionError, FileNotFoundError) as exc:
            last_error = exc
            if isinstance(exc, FileNotFoundError) and run_dir is not None and store_name:
                resolved = current_state(run_dir)
                if resolved is not None and store_name in resolved.files:
                    target = resolved.files[store_name]
            if attempt >= 2:
                raise
            time.sleep(0.1)
    if last_error is not None:
        raise last_error
    raise FileNotFoundError(path)


def read_run_json(
    path: Path,
    *,
    run_dir: Path | None = None,
    store_name: str | None = None,
) -> Any:
    data = read_run_file(path, run_dir=run_dir, store_name=store_name)
    return json.loads(data.decode("utf-8"))


def resolve_graph_file(run_dir: Path, label: str | None = None) -> Path:
    """Graph path from a state manifest. No run-root fallback."""
    resolved = state_for(run_dir, label)
    if resolved is not None and "graph" in resolved.files:
        return resolved.files["graph"]
    raise FileNotFoundError(f"no graph file in the state manifest for {run_dir}")


def state_manifest_stamp(run_dir: Path) -> tuple[int, tuple[int, int]]:
    """Cache stamp from the state manifest version (replaces node_history file mtime)."""
    resolved = current_state(run_dir)
    if resolved is None:
        return 0, (0, 0)
    try:
        st = resolved.manifest_path.stat()
        return resolved.version, (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return resolved.version, (0, 0)


def store_file_path(run_dir: Path, store_name: str) -> Path | None:
    resolved = current_state(run_dir)
    if resolved is None or store_name not in resolved.files:
        return None
    return resolved.files[store_name]
