"""Bounded portable path labels plus a canonical-identity digest.

A display label is never identity. ``a:b`` and ``a/b`` do not alias, because the
digest covers the canonical identity, not the sanitized label. Lookup is by the
full digest (or an index of full digests). A shortened prefix does not authorize
a hit. Raw model or provider strings are rejected as path components.

Windows names exclude ``<>:"|?*``, trailing dots and spaces, and reserved
device names. Components stay bounded.

``confine_path`` is the lexical half of folder confinement. It never touches
the filesystem. On the POSIX flavour, backslashes are treated as separators
only after the whole-string rules, matching the historical evaluation
resolver. The Windows flavour is ``PureWindowsPath``, so those rules run on
Linux too.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePath, PurePosixPath, PureWindowsPath
from typing import Any

from ecgpipeline.canonical_json import canonical_json

_FORBIDDEN = '<>:"|?*\\'
_PART_FORBIDDEN = '<>:"|?*'
_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "CONIN$",
    "CONOUT$",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
    # Superscript 1-3, the extra Win32 device names.
    "COM\u00b9",
    "COM\u00b2",
    "COM\u00b3",
    "LPT\u00b9",
    "LPT\u00b2",
    "LPT\u00b3",
}
_DRIVE = re.compile(r"^([A-Za-z]):(.*)$", re.DOTALL)
_LABEL_LIMIT = 32
_MODELISH = re.compile(r"[/\\:@]|provider|openrouter|gpt-|claude", re.IGNORECASE)


class PathIdentityError(ValueError):
    """A path component would alias, collide, or be illegal on Windows."""


class InvalidFolderPath(ValueError):
    """The text is not a folder id. The message never includes a path."""

    def __init__(self) -> None:
        super().__init__("Invalid evaluation folder.")


class OutsideFolderPath(ValueError):
    """The folder is not inside the caller's roots. The message never includes a path."""

    def __init__(self) -> None:
        super().__init__("Evaluation folder is outside the allowed folders.")


@dataclass(frozen=True, slots=True)
class ConfinedLexical:
    """A folder that passed the lexical rules. Not resolved."""

    path: str
    matched_root: str
    relative: str


def full_digest(payload: Mapping[str, Any] | str) -> str:
    """Full sha256 hex of a canonical payload or an already-canonical string."""
    if isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = canonical_json(dict(payload)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def digests_match(stored: str, requested: str) -> bool:
    """Authorize only a full digest match. A prefix is never enough."""
    left = str(stored or "").strip().lower()
    right = str(requested or "").strip().lower()
    if len(left) != 64 or len(right) != 64:
        return False
    if any(ch not in "0123456789abcdef" for ch in left + right):
        return False
    return left == right


def portable_label(text: str, *, limit: int = _LABEL_LIMIT) -> str:
    """Bounded ASCII label. Not an identity. Never a device name or trailing dot."""
    cleaned: list[str] = []
    for ch in str(text or "").strip():
        if ch.isalnum() or ch in "-_":
            cleaned.append(ch)
        else:
            cleaned.append("_")
    label = "".join(cleaned).strip("._ ")
    while "__" in label:
        label = label.replace("__", "_")
    label = label[:limit].strip("._ ")
    if not label or label.upper().split(".")[0] in _RESERVED:
        label = "label"
    return label


def reject_model_path_component(text: str) -> None:
    """Model and provider strings must never become path components."""
    raw = str(text or "")
    if _MODELISH.search(raw) or any(ch in raw for ch in _FORBIDDEN):
        raise PathIdentityError("model or provider strings are not path components")


def path_component(label: str, identity: Mapping[str, Any] | str) -> str:
    """``bounded-label--<full digest>``. The digest is the identity."""
    digest = identity if isinstance(identity, str) and len(identity) == 64 else full_digest(identity)
    if not digests_match(digest, digest):
        raise PathIdentityError("identity digest must be 64 hex characters")
    component = f"{portable_label(label)}--{digest}"
    assert_windows_component(component)
    return component


def assert_windows_component(name: str) -> None:
    text = str(name or "")
    if not text or text.endswith((".", " ")) or any(ch in text for ch in _FORBIDDEN):
        raise PathIdentityError(f"illegal path component {text!r}")
    if any(ord(ch) < 32 for ch in text):
        raise PathIdentityError(f"illegal path component {text!r}")
    if text.split(".")[0].upper() in _RESERVED:
        raise PathIdentityError(f"reserved Windows name {text!r}")


def _blank(text: str) -> bool:
    return text.strip() == ""


def whole_string_invalid(raw: str, flavour: type[PurePath]) -> bool:
    """Rule 1, on the raw text, before backslashes are normalised."""
    text = "" if raw is None else str(raw)
    if _blank(text):
        return True
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        return True
    if len(text) >= 2 and text[0] in "\\/" and text[1] in "\\/":
        return True
    if text.startswith("\\??\\") or text.startswith("\\??/"):
        return True
    drive = _DRIVE.match(text)
    if drive is not None:
        if flavour is PurePosixPath:
            return True
        rest = drive.group(2)
        if rest == "" or rest[0] not in "\\/":
            return True
    if flavour is PureWindowsPath and (text.startswith("\\") or text.startswith("/")):
        return True
    return False


def _bad_part(part: str) -> bool:
    """Rule 3 on one path part below the matched root."""
    if not part or part == ".." or part.endswith(".") or part.endswith(" "):
        return True
    if any(ch in part for ch in _PART_FORBIDDEN):
        return True
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in part):
        return True
    cleaned = part.rstrip(". ")
    stem = cleaned.split(".", 1)[0].rstrip(". ")
    if stem.upper() in _RESERVED or stem in _RESERVED:
        return True
    return False


def _normalise_lexical(text: str, flavour: type[PurePath]) -> str:
    """POSIX keeps today's backslash-to-slash fold. Windows leaves both separators."""
    if flavour is PurePosixPath:
        return text.replace("\\", "/")
    return text


def confine_path(
    raw: str,
    roots: Sequence[str | os.PathLike[str]],
    *,
    base: str | os.PathLike[str],
    flavour: type[PurePath],
) -> ConfinedLexical:
    """Lexical confinement. No filesystem access.

    An absolute id must fall inside one root. A relative id resolves against
    ``base``. Containment is ``PurePath.is_relative_to`` (case-insensitive on
    the Windows flavour), never a string prefix. Device rules apply only to
    the parts below the matched root.
    """
    text = "" if raw is None else str(raw)
    if whole_string_invalid(text, flavour):
        raise InvalidFolderPath()
    parsed = flavour(_normalise_lexical(text, flavour))
    base_path = flavour(os.fspath(base))
    full = parsed if parsed.is_absolute() else base_path / parsed
    root_paths = [flavour(os.fspath(item)) for item in roots]
    matches = [item for item in root_paths if full.is_relative_to(item)]
    if not matches:
        raise OutsideFolderPath()
    matched = max(matches, key=lambda item: len(item.parts))
    below = full.parts[len(matched.parts):]
    if not below or any(_bad_part(part) for part in below):
        raise InvalidFolderPath()
    return ConfinedLexical(
        path=str(full),
        matched_root=str(matched),
        relative="/".join(below),
    )


def strip_extended_prefix(raw: str) -> tuple[str, str]:
    """Drop a resolved ``\\\\?\\X:\\`` prefix.

    Returns ``("ok", stripped)`` or ``("outside", original)``. A resolved
    ``\\\\?\\UNC\\`` or a remaining ``\\\\`` path is outside, not a drive
    prefix. This is the step-4 normalisation, not a raw-input allowance:
    ``confine_path`` still refuses those strings before resolve.
    """
    text = "" if raw is None else str(raw)
    folded = text.replace("/", "\\")
    upper = folded.upper()
    if upper.startswith("\\\\?\\UNC\\") or upper.startswith("\\\\.\\"):
        return "outside", text
    if folded.startswith("\\\\?\\"):
        rest = folded[4:]
        if len(rest) >= 3 and rest[0].isalpha() and rest[1] == ":" and rest[2] == "\\":
            return "ok", rest
        return "outside", text
    if folded.startswith("\\\\"):
        return "outside", text
    return "ok", text


def confine_resolved(
    raw: str,
    roots: Sequence[str | os.PathLike[str]],
    *,
    flavour: type[PurePath],
) -> str:
    """Re-check a resolved path. Strips ``\\\\?\\X:\\`` from the target and the roots.

    A path that resolves to exactly a root, or to ``\\\\?\\UNC\\`` / ``\\\\``,
    is outside. Does not apply the raw-text UNC refusal, so the long-path
    drive form can be inside.
    """
    kind, stripped = strip_extended_prefix(str(raw))
    if kind != "ok":
        raise OutsideFolderPath()
    full = flavour(stripped)
    usable: list[PurePath] = []
    for item in roots:
        root_kind, root_text = strip_extended_prefix(os.fspath(item))
        if root_kind != "ok":
            continue
        usable.append(flavour(root_text))
    if not any(full != root and full.is_relative_to(root) for root in usable):
        raise OutsideFolderPath()
    return stripped


def record_identity(dataset_namespace: str, record_id: str) -> dict[str, str]:
    """Canonical record identity. The dataset namespace is part of it."""
    namespace = str(dataset_namespace or "").strip()
    record = str(record_id or "").strip()
    if not namespace or not record:
        raise PathIdentityError("dataset namespace and record id are required")
    return {"dataset_namespace": namespace, "record_id": record}
