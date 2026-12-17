"""Build ``run_20261028_175641_sex_enum`` from the committed demo KB patch (STA-335)."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from app.kb_identity import KB_STAMP_NAME, graph_sha256, read_stamp, scripts_hash_for_graph, stamp_scripts_hash
from ecgpipeline.paths import REPO_ROOT
from graph_building.graph_saving import load_graphml
from graph_building.paths import GRAPH_NAME

SOURCE_RUN = Path("data/graph_building/runs/run_20261028_175641")
OUTPUT_RUN = Path("data/graph_building/runs/run_20261028_175641_sex_enum")
PATCH_PATH = Path("data/demo/kb/sex_enum.patch")
STAMP_PATH = Path("data/demo/kb/kb_stamp.json")
STATE_DIRNAME = "state"

GRAPH_ROOT_FILES = (
    str(GRAPH_NAME),
    "continuation.json",
    "provenance.json",
    "run_manifest.json",
    "source_catalog.json",
    "source_selection.json",
)


class MakeSexEnumKbError(Exception):
    """Refused to build the sex-enum KB folder."""


@dataclass(frozen=True)
class _Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    lines: tuple[str, ...]


def _repo_path(relative: Path | str) -> Path:
    return (REPO_ROOT / Path(relative)).resolve()


def git_status_porcelain(source_dir: Path) -> str:
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--", str(source_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise MakeSexEnumKbError(proc.stderr.strip() or "git status failed")
    return proc.stdout


def assert_source_clean(source_dir: Path) -> None:
    dirty = git_status_porcelain(source_dir).strip()
    if dirty:
        raise MakeSexEnumKbError(
            f"source folder has local git changes; commit or revert them first:\n{dirty}"
        )


def parse_unified_patch(text: str) -> list[_Hunk]:
    hunks: list[_Hunk] = []
    header = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    current: _Hunk | None = None
    body: list[str] = []
    for line in text.splitlines():
        if line.startswith("@@ "):
            if current is not None:
                hunks.append(
                    _Hunk(
                        current.old_start,
                        current.old_count,
                        current.new_start,
                        current.new_count,
                        tuple(body),
                    )
                )
                body = []
            match = header.match(line)
            if not match:
                raise MakeSexEnumKbError(f"invalid patch hunk header: {line!r}")
            old_start = int(match.group(1))
            old_count = int(match.group(2) or "1")
            new_start = int(match.group(3))
            new_count = int(match.group(4) or "1")
            current = _Hunk(old_start, old_count, new_start, new_count, ())
            continue
        if current is None:
            continue
        if not line or line[0] in {" ", "+", "-"}:
            body.append(line)
        else:
            raise MakeSexEnumKbError(f"unexpected patch line: {line!r}")
    if current is not None:
        hunks.append(
            _Hunk(
                current.old_start,
                current.old_count,
                current.new_start,
                current.new_count,
                tuple(body),
            )
        )
    if not hunks:
        raise MakeSexEnumKbError("patch contains no hunks")
    return hunks


def apply_unified_patch(original: str, patch_text: str) -> str:
    """Apply a unified diff to ``original`` text. Raises on hunk mismatch."""
    lines = original.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] = lines[-1] + "\n"
    hunks = parse_unified_patch(patch_text)
    offset = 0
    for hunk in hunks:
        index = hunk.old_start - 1 + offset
        out: list[str] = []
        cursor = index
        for row in hunk.lines:
            if not row:
                continue
            tag, content = row[0], row[1:]
            if not content.endswith("\n"):
                content = content + "\n"
            if tag == " ":
                if cursor >= len(lines) or lines[cursor] != content:
                    raise MakeSexEnumKbError("patch hunk mismatch")
                out.append(lines[cursor])
                cursor += 1
            elif tag == "-":
                if cursor >= len(lines) or lines[cursor] != content:
                    raise MakeSexEnumKbError("patch hunk mismatch")
                cursor += 1
            elif tag == "+":
                out.append(content)
            else:
                raise MakeSexEnumKbError(f"invalid patch line tag: {tag!r}")
        expected_old = sum(1 for row in hunk.lines if row and row[0] in {" ", "-"})
        if cursor - index != expected_old:
            raise MakeSexEnumKbError("patch hunk mismatch")
        lines[index:cursor] = out
        offset += len(out) - (cursor - index)
    return "".join(lines)


def assert_no_script_leaves(graph_path: Path) -> None:
    graph = load_graphml(graph_path)
    for node_id, data in graph.nodes(data=True):
        if str(data.get("type") or "") != "ECG":
            continue
        if str(data.get("feature_script") or "").strip():
            raise MakeSexEnumKbError(
                f"graph contains an ECG script leaf {node_id!r}; "
                "make_sex_enum_kb refuses script-backed features"
            )


def copy_source_tree(source_dir: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in GRAPH_ROOT_FILES:
        src = source_dir / name
        if not src.is_file():
            raise MakeSexEnumKbError(f"missing graph file {src}")
        shutil.copy2(src, dest_dir / name)
    src_state = source_dir / STATE_DIRNAME
    if not src_state.is_dir():
        raise MakeSexEnumKbError(f"missing state folder {src_state}")
    dest_state = dest_dir / STATE_DIRNAME
    if dest_state.exists():
        shutil.rmtree(dest_state)
    shutil.copytree(
        src_state,
        dest_state,
        ignore=shutil.ignore_patterns("ecg_features", "ecg_features/*"),
    )
    if (source_dir / "ecg_features").exists() and (dest_dir / "ecg_features").exists():
        raise MakeSexEnumKbError("refusing to copy ecg_features")


def write_stamp_copy(stamp_source: Path, dest_dir: Path) -> dict:
    if not stamp_source.is_file():
        raise MakeSexEnumKbError(f"missing committed stamp {stamp_source}")
    payload = read_stamp(stamp_source)
    if payload is None:
        raise MakeSexEnumKbError(f"invalid committed stamp {stamp_source}")
    target = dest_dir / KB_STAMP_NAME
    target.write_text(stamp_source.read_text(encoding="utf-8"), encoding="utf-8")
    return payload


def verify_stamp_matches_output(dest_dir: Path, stamp: dict) -> None:
    graph_path = dest_dir / GRAPH_NAME
    digest = graph_sha256(graph_path)
    scripts = scripts_hash_for_graph(graph_path)
    expected_graph = str(stamp.get("graph_sha256") or "").strip()
    expected_scripts = stamp_scripts_hash(stamp)
    expected_hash = str(stamp.get("kb_hash") or "").strip()
    if digest != expected_graph or scripts != expected_scripts:
        raise MakeSexEnumKbError(
            "output digest does not match kb_stamp.json "
            f"(graph_sha256 {digest!r} vs {expected_graph!r}, "
            f"scripts_hash {scripts!r} vs {expected_scripts!r})"
        )
    from ecgpipeline.content_hash import compute_kb_hash

    kb_uid = str(stamp.get("kb_uid") or "").strip()
    live_hash = compute_kb_hash(digest, scripts, kb_uid, "")
    if live_hash != expected_hash:
        raise MakeSexEnumKbError(
            f"kb_hash mismatch ({live_hash!r} vs committed {expected_hash!r})"
        )


def make_sex_enum_kb(
    *,
    source_dir: Path | None = None,
    output_dir: Path | None = None,
    patch_path: Path | None = None,
    stamp_path: Path | None = None,
    force: bool = False,
    check_git: bool = True,
) -> tuple[Path, str]:
    source = _repo_path(source_dir or SOURCE_RUN)
    output = _repo_path(output_dir or OUTPUT_RUN)
    patch_file = _repo_path(patch_path or PATCH_PATH)
    stamp_file = _repo_path(stamp_path or STAMP_PATH)

    if output.exists():
        if not force:
            raise MakeSexEnumKbError(f"output already exists: {output}")
        shutil.rmtree(output)

    if check_git:
        assert_source_clean(source)

    copy_source_tree(source, output)

    graph_path = output / GRAPH_NAME
    patch_text = patch_file.read_text(encoding="utf-8")
    patched = apply_unified_patch(graph_path.read_text(encoding="utf-8"), patch_text)
    graph_path.write_text(patched, encoding="utf-8")

    assert_no_script_leaves(graph_path)

    stamp = write_stamp_copy(stamp_file, output)
    try:
        verify_stamp_matches_output(output, stamp)
    except MakeSexEnumKbError:
        shutil.rmtree(output, ignore_errors=True)
        raise

    return output, str(stamp["kb_hash"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the sex-enum demo KB run from the committed patch and stamp.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete the output run folder if it already exists",
    )
    parser.add_argument(
        "--source",
        default=str(SOURCE_RUN),
        help="Source run directory (default: committed STA demo run)",
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_RUN),
        help="Output run directory",
    )
    parser.add_argument(
        "--patch",
        default=str(PATCH_PATH),
        help="Unified diff applied to Graph.graphml",
    )
    parser.add_argument(
        "--stamp",
        default=str(STAMP_PATH),
        help="Committed kb_stamp.json copied into the output run",
    )
    parser.add_argument(
        "--no-git-check",
        action="store_true",
        help="Skip git status check on the source folder (tests only)",
    )
    args = parser.parse_args(argv)
    try:
        output, kb_hash = make_sex_enum_kb(
            source_dir=Path(args.source),
            output_dir=Path(args.output),
            patch_path=Path(args.patch),
            stamp_path=Path(args.stamp),
            force=bool(args.force),
            check_git=not args.no_git_check,
        )
    except MakeSexEnumKbError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(output)
    print(kb_hash)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
