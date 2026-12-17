#!/usr/bin/env python3
"""Convert flat run dirs to ``state/`` plus a v1 state manifest.

Converts ``data/graph_building/runs/`` in place. Writes converted *copies* of
``data/graph_building/archivized_runs/*`` into ``data/graph_building/archivized_runs_v2/``.
Never modifies anything under ``archivized_runs``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from graph_building.paths import GRAPH_BUILDING_ROOT  # noqa: E402
from graph_building.run_state import (  # noqa: E402
    MANIFEST_FORMAT,
    STORES,
    _sha256,
    dumps_json,
    manifest_filename,
    state_dir,
    versioned_filename,
    write_bytes_atomic,
)

DEFAULT_RUNS = GRAPH_BUILDING_ROOT / "runs"
DEFAULT_ARCHIVED_SRC = GRAPH_BUILDING_ROOT / "archivized_runs"
DEFAULT_ARCHIVED_DST = GRAPH_BUILDING_ROOT / "archivized_runs_v2"


def _already_converted(run_dir: Path) -> bool:
    folder = state_dir(run_dir)
    if not folder.is_dir():
        return False
    return any(folder.glob("manifest.v*.json"))


def _under_archivized_runs(path: Path) -> bool:
    for parent in [Path(path), *Path(path).parents]:
        if parent.name == "archivized_runs":
            return True
    return False


def convert_run_dir(run_dir: Path, *, version: int = 1) -> dict[str, str]:
    """Copy present store files into ``state/`` and write a v1 manifest.

    Original root files are left in place. Returns the written relative paths.
    Never modifies a path under ``archivized_runs``.
    """
    root = Path(run_dir)
    if _under_archivized_runs(root):
        raise ValueError(f"refusing to modify {root}: path is under archivized_runs")
    if _already_converted(root):
        return {}
    folder = state_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, object]] = {}
    written: dict[str, str] = {}
    for name, spec in STORES.items():
        source = root / f"{spec.stem}{spec.ext}"
        if not source.is_file():
            continue
        data = source.read_bytes()
        try:
            spec.loader(data)
        except Exception as exc:
            raise ValueError(f"{name}: failed to parse {source.name} ({exc})") from exc
        relative = versioned_filename(spec.stem, version, spec.ext)
        write_bytes_atomic(folder / relative, data)
        files[name] = {
            "path": relative,
            "sha256": _sha256(data),
            "bytes": len(data),
        }
        written[name] = relative
    manifest = {
        "format": MANIFEST_FORMAT,
        "version": int(version),
        "created_at": None,
        "label": None,
        "files": files,
        "migrated": True,
    }
    from datetime import datetime, timezone

    manifest["created_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_bytes_atomic(folder / manifest_filename(version), dumps_json(manifest))
    return written


def convert_runs_tree(runs_dir: Path) -> list[Path]:
    """Convert each immediate child directory of ``runs_dir`` in place."""
    root = Path(runs_dir)
    if not root.is_dir():
        return []
    converted: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        convert_run_dir(child)
        converted.append(child)
    return converted


def convert_archived_copies(src: Path, dest: Path) -> list[Path]:
    """Copy each archived run into ``dest`` and convert the copy. Never touch ``src``."""
    source = Path(src)
    target_root = Path(dest)
    if not source.is_dir():
        return []
    target_root.mkdir(parents=True, exist_ok=True)
    converted: list[Path] = []
    for child in sorted(source.iterdir()):
        if not child.is_dir():
            continue
        dest_run = target_root / child.name
        if dest_run.exists():
            shutil.rmtree(dest_run)
        shutil.copytree(child, dest_run)
        convert_run_dir(dest_run)
        converted.append(dest_run)
    return converted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--archived-src", type=Path, default=DEFAULT_ARCHIVED_SRC)
    parser.add_argument("--archived-dst", type=Path, default=DEFAULT_ARCHIVED_DST)
    parser.add_argument(
        "--skip-archived",
        action="store_true",
        help="Only convert --runs in place.",
    )
    args = parser.parse_args(argv)
    archived_src = args.archived_src.resolve()
    if archived_src.exists():
        try:
            args.runs.resolve().relative_to(archived_src)
            raise SystemExit("refusing to convert a path under archivized_runs")
        except ValueError:
            pass
        if not args.skip_archived:
            try:
                args.archived_dst.resolve().relative_to(archived_src)
                raise SystemExit("refusing to write converted copies into archivized_runs")
            except ValueError:
                pass
    convert_runs_tree(args.runs)
    if not args.skip_archived:
        convert_archived_copies(args.archived_src, args.archived_dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
