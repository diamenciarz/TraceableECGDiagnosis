"""Lexical confinement for a run or graph id, before any resolve of that id.

Mirrors ``confine_evaluation_folder``: whole-string rules, then
``confine_path`` (``is_relative_to``), and only then may the caller resolve
and re-check. Windows rooted paths and drive forms are refused on Linux too,
so a POSIX backslash fold cannot turn ``\\x`` into an absolute path that
``resolve`` would touch.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

from ecgpipeline.portable_paths import (
    InvalidFolderPath,
    OutsideFolderPath,
    confine_path,
    whole_string_invalid,
)

_DRIVE = re.compile(r"^[A-Za-z]:")


def _flavour() -> type[PurePosixPath] | type[PureWindowsPath]:
    return PureWindowsPath if os.name == "nt" else PurePosixPath


def _posix_disguised_absolute(text: str) -> bool:
    """A Windows rooted path or drive form. On POSIX, ``Path`` would not call it absolute."""
    return _flavour() is PurePosixPath and (text.startswith("\\") or _DRIVE.match(text) is not None)


def _exact_root(text: str, roots: Sequence[Path], base: Path, flavour: type[PurePath]) -> bool:
    folded = text.replace("\\", "/") if flavour is PurePosixPath else text
    if whole_string_invalid(folded, flavour):
        return False
    parsed = flavour(folded)
    full = parsed if parsed.is_absolute() else flavour(base) / parsed
    return any(full == flavour(root) for root in roots)


def refuse_unconfined(
    raw: str,
    roots: Sequence[Path],
    *,
    base: Path | None = None,
    allow_exact_root: bool = False,
) -> None:
    """Raise ``InvalidFolderPath`` or ``OutsideFolderPath`` without touching ``raw``.

    An exact root is invalid unless ``allow_exact_root`` is set. Callers that
    already treat the root itself as a legal folder pass True.
    """
    text = "" if raw is None else str(raw)
    flavour = _flavour()
    if _posix_disguised_absolute(text) or whole_string_invalid(text, flavour):
        raise InvalidFolderPath()
    root_list = [Path(item) for item in roots]
    if not root_list:
        raise OutsideFolderPath()
    base_path = Path(base) if base is not None else root_list[0]
    try:
        confine_path(text, root_list, base=base_path, flavour=flavour)
    except InvalidFolderPath:
        if allow_exact_root and _exact_root(text, root_list, base_path, flavour):
            return
        raise
