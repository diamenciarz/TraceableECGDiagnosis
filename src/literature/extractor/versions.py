"""Create, rename, and delete literature version folders with graph-usage checks."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from ecgpipeline.paths import RUNS_DIR
from literature.docx_split import SOURCE_DOCX, write_interface_py
from literature.extractor.docx_io import write_docx
from literature.packages import GENERATED_DIRNAME, parse_version_name, version_dirs

_LABEL_RE = re.compile(r"[^A-Za-z0-9._-]+")
_VERSION_NAME_RE = re.compile(r"^V(\d+)(?:[_\s]+(.*))?$", re.IGNORECASE)


def slug_label(text: str) -> str:
    return _LABEL_RE.sub("_", (text or "").strip()).strip("._-")


def next_version_name(package_dir: Path) -> str:
    numbers = [
        parsed[0]
        for path in version_dirs(package_dir)
        if (parsed := parse_version_name(path.name))
    ]
    return f"V{(max(numbers) + 1) if numbers else 1}"


def normalize_version_name(name: str) -> str:
    text = (name or "").strip()
    match = _VERSION_NAME_RE.match(text)
    if not match:
        raise ValueError("Version names must look like V5 or V5_label.")
    number = int(match.group(1))
    slug = slug_label(match.group(2) or "")
    return f"V{number}_{slug}" if slug else f"V{number}"


def find_version_usage(file_name: str, version: str) -> list[dict[str, Any]]:
    """Runs whose graphs/manifests cite this package version."""
    hits: list[dict[str, Any]] = []
    if not RUNS_DIR.is_dir():
        return hits
    needle = f"{file_name}/{version}/"
    for run_dir in sorted(RUNS_DIR.iterdir()):
        if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
            continue
        used = False
        agent_name = ""
        manifest_path = run_dir / "run_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                manifest = {}
            agent_name = str(manifest.get("agent_name") or "")
            for row in manifest.get("document_overview") or []:
                if row.get("file_name") == file_name and row.get("version") == version:
                    used = True
                    break
            if not used:
                catalog = (manifest.get("extra") or {}).get("source_catalog") or {}
                for item in catalog.get("files") or []:
                    if item.get("name") == file_name and item.get("latest_version") == version:
                        used = True
                        break
        if not used:
            for relative in ("Graph.graphml", "section_reasoning.json", "node_history.json"):
                path = run_dir / relative
                if path.is_file() and needle in path.read_text(encoding="utf-8", errors="ignore"):
                    used = True
                    break
        if used:
            graph = run_dir / "Graph.graphml"
            hits.append(
                {
                    "run_id": run_dir.name,
                    "agent_name": agent_name,
                    "graph_path": str(graph) if graph.is_file() else None,
                }
            )
    return hits


def usage_block(file_name: str, version: str) -> dict[str, Any] | None:
    graphs = find_version_usage(file_name, version)
    if not graphs:
        return None
    return {
        "used": True,
        "graphs": graphs,
        "message": (
            f"Source's version is used by {len(graphs)} graphs. "
            "Rename or delete those graphs first, or copy this version instead."
        ),
    }


def rename_version(package_dir: Path, version: str, label: str) -> str:
    parsed = parse_version_name(version)
    if parsed is None:
        raise ValueError(f"Not a version folder: {version}")
    slug = slug_label(label)
    if not slug:
        raise ValueError("Type a name to append after the version number.")
    number, _current = parsed
    dest_name = f"V{number}_{slug}"
    if dest_name == version:
        return version
    src = package_dir / GENERATED_DIRNAME / version
    dest = package_dir / GENERATED_DIRNAME / dest_name
    if not src.is_dir():
        raise FileNotFoundError(version)
    if dest.exists():
        raise FileExistsError(dest_name)
    block = usage_block(package_dir.name, version)
    if block:
        raise PermissionError(block["message"])
    src.rename(dest)
    return dest_name


def delete_version(package_dir: Path, version: str) -> None:
    src = package_dir / GENERATED_DIRNAME / version
    if not src.is_dir():
        raise FileNotFoundError(version)
    block = usage_block(package_dir.name, version)
    if block:
        raise PermissionError(block["message"])
    shutil.rmtree(src)


def create_version(
    package_dir: Path,
    *,
    mode: str,
    copy_from: str | None = None,
    dest_name: str | None = None,
) -> str:
    generated = package_dir / GENERATED_DIRNAME
    generated.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        source_name = copy_from or (version_dirs(package_dir)[-1].name if version_dirs(package_dir) else "")
        if not source_name:
            raise ValueError("No version to copy.")
        src = generated / source_name
        if not src.is_dir():
            raise FileNotFoundError(source_name)
        requested = (dest_name or "").strip()
        dest_name = normalize_version_name(requested) if requested else next_version_name(package_dir)
        if dest_name == source_name:
            raise ValueError("Choose a different name than the version you are copying.")
        dest = generated / dest_name
        if dest.exists():
            raise FileExistsError(f"Version {dest_name} already exists.")
        shutil.copytree(src, dest)
        from literature.extractor.store import ensure_agent_prompt

        ensure_agent_prompt(package_dir, dest_name)
        return dest_name
    if mode != "empty":
        raise ValueError("mode must be 'empty' or 'copy'")
    from literature.packages import next_version_dir

    dest = next_version_dir(package_dir)
    latest = None
    existing = [path for path in version_dirs(package_dir) if path != dest]
    if existing:
        latest = existing[-1]
    title = package_dir.name.replace("_", " ")
    if latest and (latest / "interface.py").is_file():
        shutil.copy2(latest / "interface.py", dest / "interface.py")
    else:
        write_interface_py(dest, title)
    write_docx(dest / SOURCE_DOCX, "")
    from literature.extractor.store import ensure_agent_prompt

    ensure_agent_prompt(package_dir, dest.name)
    return dest.name
