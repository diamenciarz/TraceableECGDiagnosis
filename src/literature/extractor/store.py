"""Filesystem helpers for literature packages."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from ecgpipeline.paths import LITERATURE_ROOT
from literature.packages import (
    GENERATED_DIRNAME,
    discover_packages,
    latest_version_dir,
    original_file,
    original_format_for_suffix,
    version_dirs,
)

AGENT_DIRNAME = "agents"
DEFAULT_AGENT_FILENAME = "prompts/transcribe.md"
EXTRACTOR_DEFAULTS_DIRNAME = "extractor_defaults"

_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def slug_name(filename: str) -> str:
    stem = Path(filename).stem
    slug = _SLUG_RE.sub("_", stem).strip("_")
    return slug or "Untitled_Source"


def package_payload(package_dir: Path) -> dict[str, Any]:
    original = original_file(package_dir)
    versions = [path.name for path in version_dirs(package_dir)]
    latest = latest_version_dir(package_dir)
    return {
        "name": package_dir.name,
        "original": original.name if original else None,
        "original_kind": original.suffix.lower().lstrip(".") if original else None,
        "original_format": original_format_for_suffix(original.suffix) if original else "text",
        "versions": versions,
        "latest_version": latest.name if latest else None,
        "has_documents": bool(latest and (latest / "book_documents.jsonl").is_file()),
    }


def list_sources(root: Path) -> list[dict[str, Any]]:
    return [package_payload(path) for path in discover_packages(root)]


def save_upload(root: Path, filename: str, data: bytes) -> Path:
    name = slug_name(filename)
    package = root / name
    package.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise ValueError("Upload a PDF or a .txt/.md file.")
    if suffix == ".pdf":
        dest_name = "original.pdf"
    elif suffix == ".md":
        dest_name = "original.md"
    else:
        dest_name = "original.txt"
    dest = package / dest_name
    dest.write_bytes(data)
    return package


def extractor_defaults_dir() -> Path:
    return LITERATURE_ROOT / EXTRACTOR_DEFAULTS_DIRNAME


def resolve_version_dir(package_dir: Path, version: str | None) -> Path:
    if version:
        path = package_dir / GENERATED_DIRNAME / version
        if not path.is_dir():
            raise FileNotFoundError(f"Unknown version {version}")
        return path
    latest = latest_version_dir(package_dir)
    if latest is None:
        raise FileNotFoundError("No versions")
    return latest


def agent_dir(package_dir: Path, version: str | None = None) -> Path:
    path = resolve_version_dir(package_dir, version) / AGENT_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_agent_prompt_files(package_dir: Path, version: str | None = None) -> list[Path]:
    directory = agent_dir(package_dir, version)
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}
    )


def _safe_agent_path(directory: Path, relative: str | None) -> Path:
    raw = (relative or DEFAULT_AGENT_FILENAME).replace("\\", "/").strip()
    rel = Path(raw)
    if not raw or rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Invalid prompt path")
    dest = (directory / rel).resolve()
    root = directory.resolve()
    if dest != root and root not in dest.parents:
        raise ValueError("Invalid prompt path")
    return dest


def _agent_file(package_dir: Path, version: str | None, filename: str | None) -> Path:
    return _safe_agent_path(agent_dir(package_dir, version), filename)


def _file_entry(directory: Path, path: Path) -> dict[str, str]:
    rel = path.relative_to(directory).as_posix()
    if rel.lower() == "readme.md":
        group = "readme"
    elif rel.startswith("prompts/"):
        group = "prompts"
    elif rel.startswith("skills/"):
        group = "skills"
    else:
        group = "other"
    return {"path": rel, "title": path.stem, "group": group}


def _copy_defaults_tree(dest_dir: Path, *, overwrite: bool) -> None:
    src = extractor_defaults_dir()
    if src.is_dir():
        for path in src.rglob("*"):
            if not path.is_file():
                continue
            target = dest_dir / path.relative_to(src)
            if overwrite or not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        return
    raise FileNotFoundError(f"Extractor defaults are missing: {src}")


def ensure_agent_prompt(package_dir: Path, version: str | None = None) -> Path:
    """Copy the default agents/ tree when files are missing."""
    dest_dir = agent_dir(package_dir, version)
    _copy_defaults_tree(dest_dir, overwrite=False)
    files = list_agent_prompt_files(package_dir, version)
    preferred = _agent_file(package_dir, version, DEFAULT_AGENT_FILENAME)
    if preferred.is_file():
        return preferred
    return files[0] if files else preferred


def load_agent_prompt(
    package_dir: Path,
    version: str | None = None,
    filename: str | None = None,
) -> dict[str, Any]:
    version_dir = resolve_version_dir(package_dir, version)
    ensure_agent_prompt(package_dir, version_dir.name)
    directory = agent_dir(package_dir, version_dir.name)
    files = list_agent_prompt_files(package_dir, version_dir.name)
    chosen = _agent_file(package_dir, version_dir.name, filename)
    if not chosen.is_file() and files:
        chosen = files[0]
    entries = [_file_entry(directory, path) for path in files]
    rel = chosen.relative_to(directory).as_posix() if chosen.is_file() else (filename or DEFAULT_AGENT_FILENAME)
    return {
        "filename": rel,
        "path": rel,
        "files": [entry["path"] for entry in entries],
        "tree": entries,
        "text": chosen.read_text(encoding="utf-8") if chosen.is_file() else "",
        "exists": chosen.is_file(),
        "version": version_dir.name,
    }


def save_agent_prompt(
    package_dir: Path,
    text: str,
    version: str | None = None,
    filename: str | None = None,
) -> dict[str, Any]:
    version_dir = resolve_version_dir(package_dir, version)
    dest = _agent_file(package_dir, version_dir.name, filename)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text if text is not None else "", encoding="utf-8")
    rel = dest.relative_to(agent_dir(package_dir, version_dir.name)).as_posix()
    return load_agent_prompt(package_dir, version_dir.name, rel)


def reset_agent_prompt(
    package_dir: Path,
    version: str | None = None,
    filename: str | None = None,
) -> dict[str, Any]:
    version_dir = resolve_version_dir(package_dir, version)
    dest_dir = agent_dir(package_dir, version_dir.name)
    if filename:
        src = _safe_agent_path(extractor_defaults_dir(), filename) if extractor_defaults_dir().is_dir() else None
        dest = _agent_file(package_dir, version_dir.name, filename)
        if src is not None and src.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        else:
            _copy_defaults_tree(dest_dir, overwrite=True)
        return load_agent_prompt(package_dir, version_dir.name, filename)
    _copy_defaults_tree(dest_dir, overwrite=True)
    return load_agent_prompt(package_dir, version_dir.name, DEFAULT_AGENT_FILENAME)


def load_agent_tree_texts(package_dir: Path, version: str | None = None) -> dict[str, str]:
    version_dir = resolve_version_dir(package_dir, version)
    ensure_agent_prompt(package_dir, version_dir.name)
    directory = agent_dir(package_dir, version_dir.name)
    texts: dict[str, str] = {}
    for path in list_agent_prompt_files(package_dir, version_dir.name):
        rel = path.relative_to(directory).as_posix()
        texts[rel] = path.read_text(encoding="utf-8")
    return texts


def save_agent_tree_texts(
    package_dir: Path,
    updates: dict[str, str],
    version: str | None = None,
    deletions: list[str] | None = None,
) -> dict[str, Any]:
    version_dir = resolve_version_dir(package_dir, version)
    ensure_agent_prompt(package_dir, version_dir.name)
    keep = ""
    for relative in deletions or []:
        dest = _agent_file(package_dir, version_dir.name, relative)
        if dest.is_file():
            dest.unlink()
    for relative, text in updates.items():
        dest = _agent_file(package_dir, version_dir.name, relative)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text if text is not None else "", encoding="utf-8")
        keep = dest.relative_to(agent_dir(package_dir, version_dir.name)).as_posix()
    return load_agent_prompt(package_dir, version_dir.name, keep or None)


def load_extraction_prompt(
    package_dir: Path,
    version: str | None = None,
    pass_name: str = "transcribe",
) -> str:
    """Prompt + skills the page transformer receives from this version's agents/ folder."""
    version_dir = resolve_version_dir(package_dir, version)
    ensure_agent_prompt(package_dir, version_dir.name)
    directory = agent_dir(package_dir, version_dir.name)
    files = list_agent_prompt_files(package_dir, version_dir.name)
    plan = (pass_name or "transcribe").strip().lower() == "plan"
    plan_skills = {"skip", "headings"}

    def include(path: Path) -> bool:
        rel = path.relative_to(directory).as_posix().lower()
        if plan:
            if rel.startswith("prompts/") and not rel.endswith("plan.md"):
                return False
            if rel.startswith("skills/") and path.stem.lower() not in plan_skills:
                return False
            return True
        if rel.startswith("prompts/") and rel.endswith("plan.md"):
            return False
        return True

    def sort_key(path: Path) -> tuple[int, str]:
        rel = path.relative_to(directory).as_posix().lower()
        if rel == "readme.md":
            return (0, rel)
        if rel.startswith("prompts/"):
            return (1, rel)
        if rel.startswith("skills/"):
            return (2, rel)
        return (3, rel)

    chunks = [
        path.read_text(encoding="utf-8")
        for path in sorted((item for item in files if include(item)), key=sort_key)
    ]
    return "\n\n".join(chunk.strip() for chunk in chunks if chunk.strip())
