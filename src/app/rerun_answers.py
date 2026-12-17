"""STA-495: doctor answers for a headless ``evaluate rerun``.

The answers JSON is ``{"values": {<leaf Patient name>: true|false}}``, the shape
``save_patient_draft`` stores. Validation happens before any run and applies
nothing on error. An answers rerun is stamped ``answered: true`` with a digest
of the applied answers, and its rules stage key carries the requested digest so
a later plain run never reuses it.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable, Mapping

from ecgpipeline.portable_paths import full_digest

_DRIVE = re.compile(r"^[A-Za-z]:")


class AnswersError(ValueError):
    """The answers file or its contents are refused. Nothing was applied."""


def resolve_answers_path(raw: str, *, windows: bool | None = None) -> Path:
    """A path argument that may be Windows-style. ``windows=None`` means this OS.

    On Windows the string is used as given. Elsewhere a drive letter is dropped
    and backslashes become separators, so ``C:\\runs\\a.json`` and
    ``\\runs\\a.json`` both reach ``/runs/a.json``.
    """
    text = str(raw or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    if not text or "\x00" in text:
        raise AnswersError("--answers needs a file path")
    on_windows = (os.name == "nt") if windows is None else windows
    if on_windows:
        return Path(PureWindowsPath(text))
    if "\\" in text or _DRIVE.match(text):
        win = PureWindowsPath(text)
        parts = [p for p in win.parts if p not in {win.drive, win.anchor, "\\", "/"}]
        head = "/" if (win.root or win.drive) else ""
        return Path(head + str(PurePosixPath(*parts))) if parts else Path(head or ".")
    return Path(text)


def load_answers(raw_path: str, leaf_names: Iterable[str]) -> dict[str, bool]:
    """Read and validate the answers file. Refuses the whole file on any bad key or value."""
    path = resolve_answers_path(raw_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise AnswersError(f"cannot read answers file {path}: {exc.strerror or exc}") from exc
    except json.JSONDecodeError as exc:
        raise AnswersError(f"answers file is not JSON: {exc}") from exc
    values = payload.get("values") if isinstance(payload, dict) else None
    if not isinstance(values, dict) or not values:
        raise AnswersError('answers file needs {"values": {name: true|false}}')
    known = set(leaf_names)
    unknown = sorted(str(k) for k in values if str(k) not in known)
    if unknown:
        raise AnswersError("unknown Patient node(s): " + ", ".join(unknown))
    bad = sorted(str(k) for k, v in values.items() if not isinstance(v, bool))
    if bad:
        raise AnswersError("answers must be true or false, not other types: " + ", ".join(bad))
    return {str(k): v for k, v in values.items()}


def requested_digest(answers: Mapping[str, bool], override_mapped: bool) -> str:
    return full_digest({"answers": dict(sorted(answers.items())), "override_mapped": bool(override_mapped)})


def apply_answers(
    mapped: Mapping[str, Any],
    answers: Mapping[str, bool],
    *,
    override_mapped: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge answers into mapped values. Returns ``(values, stamp)``.

    Only keys present are touched. A field the mapper already set is skipped
    unless ``override_mapped``; an override records field, mapped and answered.
    """
    values = dict(mapped)
    applied: dict[str, bool] = {}
    skipped: list[dict[str, Any]] = []
    overridden: list[dict[str, Any]] = []
    for name in sorted(answers):
        answer = answers[name]
        if name in mapped and mapped[name] is not None:
            if not override_mapped:
                skipped.append({"field": name, "reason": "already_mapped", "mapped": mapped[name], "answered": answer})
                continue
            overridden.append({"field": name, "mapped": mapped[name], "answered": answer})
        values[name] = answer
        applied[name] = answer
    stamp = {
        "answered": True,
        "answers_digest": full_digest({"applied": applied}),
        "answers_applied": sorted(applied),
        "answers_skipped": skipped,
        "answers_overridden": overridden,
    }
    return values, stamp
