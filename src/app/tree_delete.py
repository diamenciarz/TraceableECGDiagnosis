"""Mark, rename into ``.trash``, then remove the bytes outside the app lock.

Every reasoning-run and case-session delete uses this helper. The lock covers
the running check and one ``os.replace``. ``rmtree`` runs after the lock is
released. A Windows rename failure is a user-facing 409, or a flat marker for
a background caller.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import uuid
from pathlib import Path

from ecgpipeline.atomic_io import replace_text

logger = logging.getLogger(__name__)

HIDDEN_DIR_NAMES = frozenset({".trash", ".deleting"})
RUN_BUSY_DETAIL = "run is busy, retry"
BUSY_DETAIL = "busy, retry"
PARTIAL_DELETE_DETAIL = "delete is partly done and finishes on the next start"


class TreeBusy(RuntimeError):
    """A running run is in the tree, or the rename failed."""

    def __init__(self, detail: str = BUSY_DETAIL) -> None:
        self.detail = str(detail or BUSY_DETAIL)
        super().__init__(self.detail)


def hidden_part(path: Path) -> bool:
    return any(part in HIDDEN_DIR_NAMES for part in Path(path).parts)


def _marker_dir(root: Path) -> Path:
    return Path(root) / ".deleting"


def _trash_dir(root: Path) -> Path:
    return Path(root) / ".trash"


def _marker_name(target: Path) -> str:
    token = os.path.normcase(str(Path(target)))
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16] + ".json"


def _relative(root: Path, target: Path) -> str:
    try:
        return Path(target).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(target).as_posix().replace("\\", "/")


def write_delete_marker(root: Path, target: Path) -> Path:
    """Flat ``.deleting/<sha16>.json`` holding the path relative to ``root``."""
    folder = _marker_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / _marker_name(target)
    payload = json.dumps({"path": _relative(root, target)}, ensure_ascii=False) + "\n"
    replace_text(path, payload)
    return path


def marker_targets(root: Path) -> list[tuple[Path, Path]]:
    """``(marker file, named target)`` pairs. Missing marker files are skipped."""
    folder = _marker_dir(root)
    if not folder.is_dir():
        return []
    found: list[tuple[Path, Path]] = []
    for marker in folder.iterdir():
        if not marker.is_file() or marker.suffix != ".json":
            continue
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rel = str((payload or {}).get("path") or "").replace("\\", "/").strip("/")
        if not rel or rel.startswith(".."):
            continue
        found.append((marker, Path(root) / rel))
    return found


def path_is_marked(root: Path, target: Path) -> bool:
    """True when a marker names ``target`` or a parent of it."""
    try:
        wanted = Path(target).resolve()
    except OSError:
        wanted = Path(target)
    root_resolved = Path(root).resolve()
    for _marker, named in marker_targets(root):
        try:
            named_resolved = named.resolve()
        except OSError:
            named_resolved = named
        if wanted == named_resolved:
            return True
        try:
            wanted.relative_to(named_resolved)
            return True
        except ValueError:
            continue
        del root_resolved
    return False


def _run_is_running(run_dir: Path) -> bool:
    from app.reasoning_service import reasoning_run_is_running

    return reasoning_run_is_running(run_dir)


def expand_run_folders(target: Path) -> list[Path]:
    """Leaf folders that hold a continuation or a run manifest, skipping trash."""
    folder = Path(target)
    if not folder.exists() or hidden_part(folder):
        return []
    found: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        if hidden_part(path):
            return
        try:
            key = path.resolve()
        except OSError:
            key = path
        if key in seen:
            return
        seen.add(key)
        found.append(path)

    if folder.is_file():
        return []
    if (folder / "continuation.json").is_file() or (folder / "run_manifest.json").is_file():
        add(folder)
    if not folder.is_dir():
        return found
    for name in ("continuation.json", "run_manifest.json"):
        for path in folder.rglob(name):
            if path.is_file() and not hidden_part(path):
                add(path.parent)
    return found


def _rmtree_outside(path: Path) -> None:
    from app.app_lock import note_sensitive

    note_sensitive("rmtree")
    try:
        if path.is_file() or path.is_symlink():
            path.unlink(missing_ok=True)  # a retired file (a typed values file), not a tree
            return
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    except OSError:
        logger.exception("trash cleanup left files at %s", path)


def _flush_trash_paths(paths: list[Path]) -> None:
    parents: list[Path] = []
    for path in paths:
        parents.append(path.parent)
        _rmtree_outside(path)
    for parent in parents:
        if parent.name != ".trash" or not parent.is_dir():
            continue
        try:
            if not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            logger.exception("could not remove empty trash directory %s", parent)


from app.app_lock import set_trash_flusher as _set_trash_flusher

_set_trash_flusher(_flush_trash_paths)


def _rename_to_trash(target: Path, root: Path) -> Path:
    trash_root = _trash_dir(root)
    trash_root.mkdir(parents=True, exist_ok=True)
    dest = trash_root / uuid.uuid4().hex
    os.replace(target, dest)
    return dest


def retire_tree(
    target: Path,
    *,
    trash_root: Path,
    background: bool = False,
    busy_detail: str = BUSY_DETAIL,
) -> int:
    """Rename ``target`` into ``trash_root/.trash`` and remove it after the lock.

    Returns 1 when a tree was renamed. A running child raises ``TreeBusy`` for
    a user-facing caller and writes a marker for a background caller. The same
    split covers a failed rename.
    """
    from app.app_lock import AppBusy, app_mutation_lock

    folder = Path(target)
    root = Path(trash_root)
    if hidden_part(folder):
        return 0
    renamed: Path | None = None
    try:
        with app_mutation_lock(background=background):
            if not folder.exists():
                return 0
            for run_dir in expand_run_folders(folder):
                if _run_is_running(run_dir):
                    if background:
                        write_delete_marker(root, folder)
                        return 0
                    raise TreeBusy(busy_detail)
            try:
                renamed = _rename_to_trash(folder, root)
            except OSError:
                if background:
                    write_delete_marker(root, folder)
                    return 0
                raise TreeBusy(busy_detail) from None
            if renamed is not None:
                from app.app_lock import defer_trash

                defer_trash(renamed)
    except AppBusy:
        if background:
            write_delete_marker(root, folder)
            return 0
        raise
    return 1 if renamed is not None else 0


def refuse_if_running(targets: list[Path], *, busy_detail: str = RUN_BUSY_DETAIL) -> None:
    """Raise ``TreeBusy`` when a target holds a running run. Renames nothing."""
    for target in targets:
        folder = Path(target)
        if hidden_part(folder) or not folder.exists():
            continue
        for run_dir in expand_run_folders(folder):
            if _run_is_running(run_dir):
                raise TreeBusy(busy_detail)


def retire_trees(
    targets: list[Path],
    *,
    trash_root: Path,
    background: bool = False,
    busy_detail: str = BUSY_DETAIL,
) -> int:
    """Check every target, then rename them, in one lock hold.

    A running child raises ``TreeBusy`` before any rename, so a sibling that
    was already eligible is not left in the trash.
    """
    from app.app_lock import AppBusy, app_mutation_lock, defer_trash

    root = Path(trash_root)
    folders: list[Path] = []
    seen: set[Path] = set()
    for target in targets:
        folder = Path(target)
        if hidden_part(folder):
            continue
        try:
            key = folder.resolve()
        except OSError:
            key = folder
        if key in seen:
            continue
        seen.add(key)
        folders.append(folder)
    renamed: list[Path] = []
    try:
        with app_mutation_lock(background=background):
            live = [folder for folder in folders if folder.exists()]
            for folder in live:
                for run_dir in expand_run_folders(folder):
                    if _run_is_running(run_dir):
                        if background:
                            for item in live:
                                write_delete_marker(root, item)
                            return 0
                        raise TreeBusy(busy_detail)
            moved: list[tuple[Path, Path]] = []
            try:
                for folder in live:
                    moved.append((folder, _rename_to_trash(folder, root)))
            except OSError:
                if background:
                    for _original, dest in moved:
                        defer_trash(dest)
                    for folder in live:
                        if folder.exists():
                            write_delete_marker(root, folder)
                    return 0
                stranded: list[Path] = []
                restored: list[Path] = []
                for original, dest in moved:
                    try:
                        os.replace(dest, original)
                    except OSError:
                        stranded.append(dest)
                        logger.exception("delete rollback left %s in the trash", dest)
                    else:
                        restored.append(original)
                if stranded:
                    for folder in (*restored, *live):
                        if folder.exists():
                            write_delete_marker(root, folder)
                    raise TreeBusy(PARTIAL_DELETE_DETAIL) from None
                raise TreeBusy(busy_detail) from None
            renamed = [dest for _original, dest in moved]
            for path in renamed:
                defer_trash(path)
    except AppBusy:
        if background:
            for folder in folders:
                if folder.exists():
                    write_delete_marker(root, folder)
            return 0
        raise
    return len(renamed)


def finish_marked_delete(root: Path, target: Path) -> None:
    """Rename a marked tree into trash. The caller holds the app lock.

    Raises ``TreeBusy`` when the rename fails, so a reused run id cannot keep
    the data the marker said to drop.
    """
    root = Path(root)
    target = Path(target)
    matched = False
    renamed: list[Path] = []
    try:
        wanted = target.resolve()
    except OSError:
        wanted = target
    for marker, named in marker_targets(root):
        try:
            named_resolved = named.resolve()
        except OSError:
            named_resolved = named
        covers = wanted == named_resolved
        if not covers:
            try:
                wanted.relative_to(named_resolved)
                covers = True
            except ValueError:
                try:
                    named_resolved.relative_to(wanted)
                    covers = True
                except ValueError:
                    covers = False
        if not covers:
            continue
        matched = True
        if named.exists():
            try:
                renamed.append(_rename_to_trash(named, root))
            except OSError as exc:
                raise TreeBusy(BUSY_DETAIL) from exc
        try:
            marker.unlink()
        except OSError:
            logger.exception("could not drop delete marker %s", marker)
    if not matched:
        return
    from app.app_lock import defer_trash

    for path in renamed:
        defer_trash(path)


def empty_trash(root: Path) -> None:
    """Remove ``.trash`` children. Failures are logged. Not called under the lock."""
    folder = _trash_dir(root)
    if not folder.is_dir():
        return
    for child in list(folder.iterdir()):
        if child.is_dir():
            _rmtree_outside(child)
        else:
            try:
                child.unlink()
            except OSError:
                logger.exception("could not remove trash file %s", child)
    try:
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    except OSError:
        logger.exception("could not remove empty trash directory %s", folder)


def finish_markers(root: Path) -> list[Path]:
    """Rename marker targets that are still there. Drop markers whose target is gone.

    The caller holds the app lock. Returned paths are trash folders to remove
    after the lock is released.
    """
    renamed: list[Path] = []
    for marker, named in marker_targets(root):
        if not named.exists():
            try:
                marker.unlink()
            except OSError:
                logger.exception("could not drop stale delete marker %s", marker)
            continue
        try:
            renamed.append(_rename_to_trash(named, root))
        except OSError:
            logger.exception("startup sweep could not finish delete of %s", named)
            continue
        try:
            marker.unlink()
        except OSError:
            logger.exception("could not drop delete marker %s", marker)
    from app.app_lock import defer_trash

    for path in renamed:
        defer_trash(path)
    return renamed
