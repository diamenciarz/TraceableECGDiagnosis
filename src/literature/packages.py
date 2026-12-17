from __future__ import annotations

import importlib.util
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

from ecgpipeline.paths import GENERATED_ROOT

INTERFACE_FILENAME = "interface.py"
GENERATED_DIRNAME = "generated_documents"
REQUIRED_INTERFACE_ATTRS = (
    "BOOK_TITLE",
    "load_lines",
    "is_page_break",
    "parse_heading",
    "merge_content_lines",
)
VERSION_RE = re.compile(r"^V(\d+)(?:_(.*))?$", re.IGNORECASE)
ORIGINAL_NAMES = ("original.pdf", "original.txt", "original.md", "original.docx")


def is_literature_package(path: Path) -> bool:
    if not path.is_dir() or path.name.startswith("."):
        return False
    if path.name in {"generated_documents"}:
        return False
    generated = path / GENERATED_DIRNAME
    if generated.is_dir():
        return True
    return any((path / name).is_file() for name in ORIGINAL_NAMES)


def discover_packages(data_dir: Path) -> list[Path]:
    """Return literature packages (folder with original.* and/or generated_documents)."""
    if not data_dir.is_dir():
        return []
    return sorted(
        (child for child in data_dir.iterdir() if is_literature_package(child)),
        key=lambda item: item.name.lower(),
    )


def parse_version_name(name: str) -> tuple[int, str] | None:
    match = VERSION_RE.match(name)
    if not match:
        return None
    return int(match.group(1)), match.group(2) or ""


def version_sort_key(name: str) -> tuple[int, str]:
    parsed = parse_version_name(name)
    return parsed if parsed else (10**9, name)


def version_dirs(package_dir: Path) -> list[Path]:
    generated = package_dir / GENERATED_DIRNAME
    if not generated.is_dir():
        return []
    dirs = [
        child
        for child in generated.iterdir()
        if child.is_dir() and VERSION_RE.match(child.name)
    ]
    dirs.sort(key=lambda item: version_sort_key(item.name))
    return dirs


def latest_version_dir(package_dir: Path) -> Path | None:
    dirs = version_dirs(package_dir)
    return dirs[-1] if dirs else None


def preferred_versions_path() -> Path:
    return GENERATED_ROOT / "ui_preferences.json"


def _version_map(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    preferred: dict[str, str] = {}
    for key, value in raw.items():
        name = str(key or "").strip()
        version = str(value or "").strip()
        if name and version:
            preferred[name] = version
    return preferred


def load_ui_preference_object(path: Path | None = None) -> dict:
    target = path if path is not None else preferred_versions_path()
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def load_preferred_versions(path: Path | None = None) -> dict[str, str]:
    """Builder versions override extractor versions from UI preferences."""
    raw = load_ui_preference_object(path)
    extractor = _version_map(raw.get("extractor_selected_versions"))
    builder = _version_map(raw.get("builder_selected_versions"))
    return {**extractor, **builder}


def load_builder_enabled_sources(path: Path | None = None) -> set[str] | None:
    """Enabled literature packages for graph building.

    ``None`` means every package. An explicit list (including empty) is used as-is.
    """
    raw = load_ui_preference_object(path)
    enabled = raw.get("builder_enabled_sources")
    if not isinstance(enabled, list):
        return None
    names = {str(item).strip() for item in enabled if str(item).strip()}
    return names


def pick_preferred_version(
    name: str,
    versions: Sequence[str],
    preferred: Mapping[str, str] | None = None,
) -> str:
    """Return the UI-preferred version if it still exists, else the highest Vn."""
    if not versions:
        return ""
    chosen = str((preferred or {}).get(name) or "").strip()
    if chosen in versions:
        return chosen
    return versions[-1]


def original_file(package_dir: Path) -> Path | None:
    for name in ORIGINAL_NAMES:
        path = package_dir / name
        if path.is_file():
            return path
    return None


_ORIGINAL_FORMATS = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".pdf": "pdf",
    ".txt": "text",
    ".docx": "docx",
}


def original_format_for_suffix(suffix: str) -> str:
    """Map an upload extension to ``markdown``, ``pdf``, ``text``, or ``docx``."""
    cleaned = str(suffix or "").strip().lower()
    if cleaned and not cleaned.startswith("."):
        cleaned = f".{cleaned}"
    return _ORIGINAL_FORMATS.get(cleaned, "text")


def original_format(package_dir: Path) -> str:
    """Format of the package's original upload. ``text`` when none is stored."""
    original = original_file(package_dir)
    if original is None:
        return "text"
    return original_format_for_suffix(original.suffix)


def load_interface(version_dir: Path) -> ModuleType:
    """Load generated_documents/Vn/interface.py."""
    path = version_dir / INTERFACE_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Missing interface script: {path}")

    spec = importlib.util.spec_from_file_location(
        f"ocr_interface_{version_dir.parent.parent.name}_{version_dir.name}",
        path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load interface script: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    missing = [name for name in REQUIRED_INTERFACE_ATTRS if not hasattr(module, name)]
    if missing:
        raise TypeError(f"{path} is missing required attributes: {', '.join(missing)}")
    return module


def next_version_dir(package_dir: Path) -> Path:
    """Pick generated_documents/V{n+1}, creating V1 if none exist yet."""
    generated_dir = package_dir / GENERATED_DIRNAME
    generated_dir.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(match.group(1))
        for child in generated_dir.iterdir()
        if child.is_dir() and (match := VERSION_RE.match(child.name))
    ]
    version = f"V{(max(numbers) + 1) if numbers else 1}"
    path = generated_dir / version
    path.mkdir(parents=True, exist_ok=True)
    return path
