"""KB content hash, stamps, and the restart-safe deleted-hash set (STA-277).

A finished KB is immutable. ``kb_hash`` is computed once at finish and stored
in ``kb_stamp.json``. Readers use the stored value. Unfinished KBs use the live
content hash (graph + scripts), memoized on path, size, and mtime_ns.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ecgpipeline.content_hash import compute_kb_hash, graph_content_sha256, memoized_file_hash, sha256_text
from ecgpipeline.paths import GENERATED_ROOT, RUNS_DIR
from graph_building.paths import CHECKPOINTS_DIR, GRAPH_NAME, RUN_MANIFEST_NAME
from ecgpipeline.atomic_io import replace_file, unique_tmp, write_text_atomic

KB_STAMP_NAME = "kb_stamp.json"
KB_STAMP_SCHEMA = 1
DELETED_HASHES_PATH = GENERATED_ROOT / "deleted_kb_hashes.json"

_GRAPH_HASH_FN: Callable[[Path], str] | None = None


def set_graph_hash_fn(fn: Callable[[Path], str] | None) -> None:
    """Tests replace graph hashing (spy: a later read must not rehash)."""
    global _GRAPH_HASH_FN
    _GRAPH_HASH_FN = fn


def graph_sha256(graph_path: Path) -> str:
    """sha256 of canonical_json of the graph (nodes + edges). Memoized on file stamp."""
    override = _GRAPH_HASH_FN
    if override is not None:
        return override(Path(graph_path))
    return memoized_file_hash(graph_path, kind="graph_sha256", factory=_hash_graph_file)


def _hash_graph_file(path: Path) -> str:
    import io

    import networkx as nx

    raw = Path(path).read_bytes()
    return graph_content_sha256(nx.read_graphml(io.BytesIO(raw)))


class SelectionIdentityError(RuntimeError):
    """A run's manifest cannot say which source selection the KB was built from."""


def _manifest_selection(run_dir: Path) -> str | None:
    """``extra.selection_hash`` of a run manifest. None when there is no manifest or no such field.

    An unreadable manifest raises: a KB must not be stamped with no selection identity by accident.
    """
    manifest = Path(run_dir) / RUN_MANIFEST_NAME
    if not manifest.is_file():
        return None
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SelectionIdentityError(
            f"run {Path(run_dir).name}: {manifest} is unreadable ({type(exc).__name__}: {exc})"
        ) from exc
    extra = payload.get("extra") if isinstance(payload, dict) else None
    if not isinstance(extra, dict) or "selection_hash" not in extra:
        return None
    return str(extra["selection_hash"] or "")


def selection_hash_for_run(run_dir: Path) -> str:
    """The selection hash a finished builder run recorded. Raises when the manifest cannot give it."""
    found = _manifest_selection(run_dir)
    if found is None:
        raise SelectionIdentityError(
            f"run {Path(run_dir).name}: {Path(run_dir) / RUN_MANIFEST_NAME} has no extra.selection_hash"
        )
    return found


def selection_hash_for_graph(graph_path: Path) -> str:
    """Selection hash beside a graph, for the live hash of an unfinished KB.

    "" only when no run manifest beside the graph records one: the KB was not built from a
    selection. A manifest that exists but cannot be read raises.
    """
    folder = Path(graph_path).parent
    roots = [folder]
    if folder.parent.name == str(CHECKPOINTS_DIR):
        roots.append(folder.parent.parent)
    for root in roots:
        found = _manifest_selection(root)
        if found is not None:
            return found
    return ""


def scripts_hash_for_graph(graph_path: Path) -> str:
    from symptom_detection.ecg_scripts import scripts_hash

    return scripts_hash(Path(graph_path).parent)


def stamp_scripts_hash(stamp: dict[str, Any]) -> str:
    """The stamp's scripts digest on the graph-derived scale: ``''`` means unscripted."""
    from symptom_detection.ecg_scripts import NO_SCRIPTS_HASH

    return str(stamp.get("scripts_hash") or "") or NO_SCRIPTS_HASH


def stamp_path_for_graph(graph_path: Path) -> Path:
    """``kb_stamp.json`` beside the graph: the run dir or a checkpoint folder."""
    path = Path(graph_path)
    parent = path.parent
    if parent.name and parent.parent.name == str(CHECKPOINTS_DIR):
        return parent / KB_STAMP_NAME
    return parent / KB_STAMP_NAME


def read_stamp(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    kb_hash = str(payload.get("kb_hash") or "").strip()
    if not kb_hash:
        return None
    return payload


def write_stamp(
    path: Path,
    *,
    graph_path: Path,
    kb_uid: str,
    finished_at: str,
    graph_digest: str | None = None,
    scripts: str | None = None,
    selection: str | None = None,
) -> dict[str, Any]:
    """Write ``kb_stamp.json`` once. A second call returns the existing stamp."""
    existing = read_stamp(path)
    if existing is not None:
        return existing
    digest = graph_digest if graph_digest is not None else graph_sha256(graph_path)
    scripts_digest = scripts if scripts is not None else scripts_hash_for_graph(graph_path)
    selected = selection if selection is not None else selection_hash_for_graph(graph_path)
    payload = {
        "schema": KB_STAMP_SCHEMA,
        "kb_hash": compute_kb_hash(digest, scripts_digest, kb_uid, selected),
        "selection_hash": selected,
        "graph_sha256": digest,
        "scripts_hash": scripts_digest,
        "kb_uid": str(kb_uid),
        "finished_at": str(finished_at),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp(path)
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        replace_file(tmp, path)
    except OSError:
        if path.is_file():
            tmp.unlink(missing_ok=True)
            existing = read_stamp(path)
            if existing is not None:
                return existing
        raise
    return payload


def new_kb_uid() -> str:
    return uuid.uuid4().hex


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def stamp_completed_run(run_dir: Path, *, kb_uid: str | None = None) -> dict[str, Any]:
    """Write the run stamp and one stamp per checkpoint graph. Idempotent."""
    root = Path(run_dir)
    existing = read_stamp(root / KB_STAMP_NAME)
    uid = str(kb_uid or (existing or {}).get("kb_uid") or new_kb_uid())
    finished_at = str((existing or {}).get("finished_at") or utc_now())
    graph = root / GRAPH_NAME
    if not graph.is_file():
        from graph_building.run_files import current_state

        state = current_state(root)
        if state is not None and "graph" in state.files:
            graph = Path(state.files["graph"])
    if not graph.is_file():
        raise FileNotFoundError(f"No graph to stamp in {root}")
    selection = selection_hash_for_run(root)
    run_stamp = write_stamp(
        root / KB_STAMP_NAME,
        graph_path=graph,
        kb_uid=uid,
        finished_at=finished_at,
        selection=selection,
    )
    checkpoints = root / CHECKPOINTS_DIR
    if checkpoints.is_dir():
        for child in sorted(checkpoints.iterdir()):
            if not child.is_dir():
                continue
            cp_graph = child / GRAPH_NAME
            if not cp_graph.is_file():
                continue
            write_stamp(
                child / KB_STAMP_NAME,
                graph_path=cp_graph,
                kb_uid=uid,
                finished_at=finished_at,
                selection=selection,
            )
    return run_stamp


def run_dir_for_graph(graph_path: Path, *, runs_dir: Path | None = None) -> Path | None:
    path = Path(graph_path).resolve()
    root = Path(runs_dir or RUNS_DIR).resolve()
    try:
        relative = path.relative_to(root)
    except ValueError:
        return None
    parts = relative.parts
    if not parts:
        return None
    return root / parts[0]


def is_finished_run(run_dir: Path) -> bool:
    from graph_building.continuation import load_continuation

    payload = load_continuation(run_dir)
    if not isinstance(payload, dict):
        return False
    return str(payload.get("status") or "") == "completed"


def live_kb_hash(graph_path: Path) -> str:
    """Unfinished KB: hash of current graph + scripts, no uid."""
    digest = graph_sha256(graph_path)
    scripts = scripts_hash_for_graph(graph_path)
    return compute_kb_hash(digest, scripts, "", selection_hash_for_graph(graph_path))


def kb_hash_for_graph(
    graph_path: Path | str,
    *,
    stamp_unfinished_finished: bool = True,
    runs_dir: Path | None = None,
) -> str:
    """Stored stamp hash for a finished KB; live hash otherwise.

    A finished KB without a stamp is stamped once on first read/listing.
    """
    path = Path(graph_path)
    stamp = read_stamp(stamp_path_for_graph(path))
    if stamp is not None:
        return str(stamp["kb_hash"])
    run_dir = run_dir_for_graph(path, runs_dir=runs_dir)
    if run_dir is not None and is_finished_run(run_dir):
        if stamp_unfinished_finished:
            written = stamp_completed_run(run_dir)
            return str(written["kb_hash"])
        return live_kb_hash(path)
    if path.is_file():
        return live_kb_hash(path)
    return ""


def kb_hash_from_relative(
    relative_path: str,
    graph_root: Path,
    *,
    stamp_unfinished_finished: bool = True,
) -> str:
    from app.graph_service import validate_graph_path

    resolved = validate_graph_path(relative_path, graph_root)
    return kb_hash_for_graph(resolved, stamp_unfinished_finished=stamp_unfinished_finished)


def ensure_stamps_for_listed(graph_root: Path) -> list[str]:
    """Stamp every finished listed KB that has no stamp. Returns their hashes."""
    from app.graph_service import list_graphs, validate_graph_path

    hashes: list[str] = []
    for relative in list_graphs(graph_root):
        try:
            resolved = validate_graph_path(relative, graph_root)
        except Exception:
            continue
        hashes.append(kb_hash_for_graph(resolved, stamp_unfinished_finished=True))
    return hashes


def listed_kb_hashes(graph_root: Path | None = None) -> set[str]:
    from app.config import settings
    from app.graph_service import list_graphs, validate_graph_path

    root = Path(graph_root) if graph_root is not None else settings.graph_root_resolved
    found: set[str] = set()
    for relative in list_graphs(root):
        try:
            resolved = validate_graph_path(relative, root)
        except Exception:
            continue
        ident = kb_hash_for_graph(resolved, stamp_unfinished_finished=True)
        if ident:
            found.add(ident)
    return found


def load_deleted_hashes(path: Path | None = None) -> set[str]:
    target = Path(path) if path is not None else DELETED_HASHES_PATH
    if not target.is_file():
        return set()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return set()
    items = payload.get("kb_hashes") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return set()
    return {str(item).strip() for item in items if str(item).strip()}


def mark_kb_deleted(kb_hash: str, path: Path | None = None) -> None:
    ident = str(kb_hash or "").strip()
    if not ident:
        return
    target = Path(path) if path is not None else DELETED_HASHES_PATH
    current = load_deleted_hashes(target)
    if ident in current:
        return
    current.add(ident)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(target, json.dumps({"kb_hashes": sorted(current)}, indent=2) + "\n")


def kb_hash_writable(kb_hash: str, path: Path | None = None) -> bool:
    """False when this hash was deleted (restart-safe write guard)."""
    ident = str(kb_hash or "").strip()
    if not ident:
        return True
    return ident not in load_deleted_hashes(path)


