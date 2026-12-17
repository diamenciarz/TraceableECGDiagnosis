"""Typed patient values: the file shape, its name, reading, the temp write and the merge.

A clinician's typed values and drafts for one case (patient, recording, KB) live in
``case_sessions/<patient folder>/patient_values-<sha8 signal>-<sha8 KB path>.json``.
This module holds the pure parts. The one writer is ``CaseSession._commit_session_change``;
nothing here takes a lock or assigns a session field.

``typed`` shape::

    rev            integer, bumped by every successful write
    values         {name: {value, label, edit_id}}
    labs           [{...lab row, edit_id}]
    value_drafts   {name: {value, draft_id}}
    lab_drafts     [{...lab row, draft_id}]
    applied        [{edit_id, name, label, value, kind}]   (kind is "value" or "lab")
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import posixpath
from pathlib import Path
from typing import Any, Mapping

from ecgpipeline import atomic_io

logger = logging.getLogger(__name__)

SCHEMA = 1
FILE_PREFIX = "patient_values-"
KIND_VALUE = "value"
KIND_LAB = "lab"

# Read results
READ_OK = "ok"
READ_MISSING = "missing"
READ_BAD = "bad"


def sha8(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:8]


def normalize_kb_path(graph_path: str, graph_root: Path | str | None = None) -> str:
    """KB path relative to ``graph_root``, posix separators, ``normcase`` on Windows."""
    raw = str(graph_path or "").strip().replace("\\", "/")
    if not raw:
        return ""
    if graph_root is not None and (raw.startswith("/") or (len(raw) > 1 and raw[1] == ":")):
        try:
            raw = Path(raw).resolve().relative_to(Path(graph_root).resolve()).as_posix()
        except (OSError, ValueError):
            pass
    text = posixpath.normpath(raw)
    if text == ".":
        return ""
    return os.path.normcase(text).replace("\\", "/")


def signal_prefix(signal_id: str) -> str:
    return f"{FILE_PREFIX}{sha8(signal_id)}-"


def values_file_name(signal_id: str, kb_path: str) -> str:
    return f"{signal_prefix(signal_id)}{sha8(kb_path)}.json"


def is_values_file(name: str) -> bool:
    return name.startswith(FILE_PREFIX) and name.endswith(".json")


def is_values_tmp(name: str) -> bool:
    """A leftover ``patient_values-….json.<pid>.<id>.tmp``."""
    return name.startswith(FILE_PREFIX) and ".json." in name and name.endswith(".tmp")


def empty_typed() -> dict[str, Any]:
    return {
        "rev": 0,
        "values": {},
        "labs": [],
        "value_drafts": {},
        "lab_drafts": [],
        "applied": [],
    }


def clone(typed: Mapping[str, Any] | None) -> dict[str, Any]:
    return copy.deepcopy(dict(typed)) if typed else empty_typed()


def _dict_of_dicts(raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    return {str(key): dict(value) for key, value in raw.items() if isinstance(value, dict) and str(key).strip()}


def _list_of_dicts(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


def sanitize(raw: Any) -> dict[str, Any] | None:
    """A ``typed`` dict from file content, or None when the content is not ours."""
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        return None
    rev = raw.get("rev")
    if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
        return None
    return {
        "rev": rev,
        "values": _dict_of_dicts(raw.get("values")),
        "labs": _list_of_dicts(raw.get("labs")),
        "value_drafts": _dict_of_dicts(raw.get("value_drafts")),
        "lab_drafts": _list_of_dicts(raw.get("lab_drafts")),
        "applied": _list_of_dicts(raw.get("applied")),
    }


def read_file_ex(path: Path) -> tuple[str, dict[str, Any] | None, str, bool]:
    """``(status, typed, run_link, run_start_pending)``.

    A missing, corrupt or unknown-schema file is a clean miss. ``run_start_pending`` is the
    optional file field ``run_start_pending: true`` (STA-428 r4): a run is starting and the file's
    ``run_link`` is "none" until its attach saves the real link. A missing field means not pending,
    so older files load as before.

    An ``OSError`` other than "not found" propagates: the caller says "close the file and retry".
    """
    target = Path(path)
    try:
        text = atomic_io.read_text_locked(target, encoding="utf-8-sig")
    except FileNotFoundError:
        return READ_MISSING, None, "", False
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        logger.warning("typed values file %s is not valid JSON; treated as missing", target.name)
        return READ_BAD, None, "", False
    typed = sanitize(payload)
    if typed is None:
        logger.warning("typed values file %s has an unknown schema; treated as missing", target.name)
        return READ_BAD, None, "", False
    link = payload.get("run_link") if isinstance(payload, dict) else ""
    pending = isinstance(payload, dict) and payload.get("run_start_pending") is True
    return READ_OK, typed, str(link or ""), pending


def read_file(path: Path) -> tuple[str, dict[str, Any] | None, str]:
    """``(status, typed, run_link)``: ``read_file_ex`` without the pending field."""
    status, typed, link, _pending = read_file_ex(path)
    return status, typed, link


def file_payload(
    typed: Mapping[str, Any],
    *,
    patient_id: str,
    signal_id: str,
    kb_path: str,
    run_link: str,
    run_start_pending: bool = False,
) -> dict[str, Any]:
    body = clone(typed)
    payload = {
        "schema": SCHEMA,
        "patient_id": str(patient_id),
        "signal_id": str(signal_id),
        "kb_path": str(kb_path),
        "run_link": str(run_link or ""),
        **body,
    }
    if run_start_pending:
        payload["run_start_pending"] = True  # absent when not pending: the format stays backward compatible
    return payload


def write_tmp(dest: Path, payload: Mapping[str, Any]) -> Path:
    """Write and fsync a unique sibling temp file. ``replace_text`` does not fsync, so this has its own code."""
    tmp = atomic_io.unique_tmp(dest)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        discard(tmp)
        raise
    return tmp


def discard(tmp: Path | None) -> None:
    if tmp is None:
        return
    try:
        Path(tmp).unlink(missing_ok=True)
    except OSError:
        pass


def replace(tmp: Path, dest: Path) -> None:
    """The only place the values file is replaced: ``atomic_io.replace_file`` under the path lock."""
    with atomic_io.path_lock(dest):
        atomic_io.replace_file(tmp, dest)


def lay_values(
    patient_values: Mapping[str, Any] | None,
    provenance: Mapping[str, str] | None,
    typed: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Typed values on top of ``patient_values``. Typed fields keep provenance ``clinician``."""
    values = dict(patient_values or {})
    marks = dict(provenance or {})
    for name, entry in dict(typed.get("values") or {}).items():
        values[str(name)] = entry.get("value")
        marks[str(name)] = "clinician"
    return values, marks


def lay_labs(labs: list[Any] | None, typed: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Labs that did not come from a typed edit, then the typed ones."""
    kept = [dict(row) for row in (labs or []) if isinstance(row, Mapping) and not row.get("edit_id")]
    return [*kept, *[dict(row) for row in typed.get("labs") or []]]


def drafts_view(typed: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Plain ``{name: value}`` and lab rows, the shape the session and the widgets already use."""
    values = {name: entry.get("value") for name, entry in dict(typed.get("value_drafts") or {}).items()}
    labs = [dict(row) for row in typed.get("lab_drafts") or []]
    return values, labs


def last_applied_id(typed: Mapping[str, Any] | None, kind: str, name: str) -> str | None:
    """The "seen" edit id: the last entry for this field in ``applied``."""
    for entry in reversed(list((typed or {}).get("applied") or [])):
        if entry.get("kind", KIND_VALUE) == kind and str(entry.get("name")) == name:
            return str(entry.get("edit_id") or "") or None
    return None


def _disk_value_id(disk: Mapping[str, Any], name: str) -> str | None:
    entry = (disk.get("values") or {}).get(name)
    return (str(entry.get("edit_id") or "") or None) if isinstance(entry, Mapping) else None


def _disk_lab_id(disk: Mapping[str, Any], metric: str) -> str | None:
    found = None
    for row in disk.get("labs") or []:
        if str(row.get("metric") or "lab") == metric:
            found = str(row.get("edit_id") or "") or None
    return found


def merge_unsaved(
    disk: Mapping[str, Any],
    memory: Mapping[str, Any],
    seen: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str], bool]:
    """Merge this window's unsaved applied edits into the disk copy, by edit id.

    ``disk`` is the file as another window left it, ``memory`` this window's ``typed`` and
    ``seen`` the image of the file this window last loaded or wrote (``disk_rev``).
    Returns ``(merged, warnings, values_changed)``; ``merged["rev"]`` is disk rev + 1.
    """
    merged = clone(disk)
    on_disk = {str(item.get("edit_id")) for item in disk.get("applied") or []}
    fresh = [dict(item) for item in memory.get("applied") or [] if str(item.get("edit_id")) not in on_disk]
    fresh_ids = {str(item.get("edit_id")) for item in fresh}
    warnings: list[str] = []
    warned: set[tuple[str, str]] = set()
    seen_values = seen.get("values") or {}
    taken: set[str] = set()  # fresh edits this window wins (the other window did not touch the field)
    for item in fresh:
        kind = item.get("kind", KIND_VALUE)
        name = str(item.get("name"))
        edit_id = str(item.get("edit_id"))
        if kind == KIND_LAB:
            theirs = _disk_lab_id(disk, name)
            touched = theirs != last_applied_id(seen, KIND_LAB, name)
            if not touched:
                taken.add(edit_id)
                rows = [row for row in memory.get("labs") or [] if str(row.get("edit_id")) == edit_id]
                merged["labs"].extend(copy.deepcopy(row) for row in rows)
            elif (kind, name) not in warned:
                warned.add((kind, name))
                warnings.append(
                    f"{item.get('label') or name}: the other window's lab (saved later) was kept; "
                    f"this window's lab value {item.get('value')} stays in the change list"
                )
            continue
        theirs = _disk_value_id(disk, name)
        touched = theirs != last_applied_id(seen, KIND_VALUE, name)
        if not touched:
            taken.add(edit_id)
            entry = (memory.get("values") or {}).get(name)
            if isinstance(entry, Mapping) and str(entry.get("edit_id")) == edit_id:
                merged["values"][name] = copy.deepcopy(dict(entry))
        elif (kind, name) not in warned:
            warned.add((kind, name))
            kept = ((disk.get("values") or {}).get(name) or {}).get("value")
            warnings.append(
                f"{item.get('label') or name}: the other window's {kept} (saved later) "
                f"was kept over {item.get('value')} from this window"
            )
    # Values a lab edit derived (not in ``applied`` by name): copy those the other window did not touch.
    for name, entry in (memory.get("values") or {}).items():
        if str(entry.get("edit_id")) not in taken or name in merged["values"]:
            continue
        if any(str(i.get("name")) == name and i.get("kind", KIND_VALUE) == KIND_VALUE for i in fresh):
            continue
        theirs = _disk_value_id(disk, name)
        mine_seen = (seen_values.get(name) or {}).get("edit_id") if isinstance(seen_values.get(name), Mapping) else None
        if theirs == (str(mine_seen) if mine_seen else None):
            merged["values"][name] = copy.deepcopy(dict(entry))
    position = min(len(list(seen.get("applied") or [])), len(merged["applied"]))
    merged["applied"] = [*merged["applied"][:position], *fresh, *merged["applied"][position:]]
    merged["value_drafts"] = {
        name: entry
        for name, entry in merged["value_drafts"].items()
        if str(entry.get("draft_id")) not in fresh_ids
    }
    merged["lab_drafts"] = [row for row in merged["lab_drafts"] if str(row.get("draft_id")) not in fresh_ids]
    merged["rev"] = int(disk.get("rev") or 0) + 1
    changed = merged["values"] != dict(memory.get("values") or {}) or merged["labs"] != list(memory.get("labs") or [])
    return merged, warnings, changed


def apply_update(typed: Mapping[str, Any], delta: Mapping[str, Any]) -> dict[str, Any]:
    """The typed layer after an Update applied ``delta`` to the layer as it is now.

    Built at commit time from the current layer, so a draft typed during the paid call stays.
    Only the drafts the Update applied (by id) are removed. An edit already in ``applied`` is
    listed once.
    """
    out = clone(typed)
    out["values"].update({name: dict(entry) for name, entry in dict(delta.get("values") or {}).items()})
    out["labs"].extend(dict(row) for row in delta.get("labs") or [])
    listed = {str(item.get("edit_id")) for item in out["applied"]}
    out["applied"].extend(dict(item) for item in delta.get("applied") or [] if str(item.get("edit_id")) not in listed)
    used_values = set(delta.get("used_values") or ())
    used_labs = set(delta.get("used_labs") or ())
    out["value_drafts"] = {
        name: entry for name, entry in out["value_drafts"].items() if str(entry.get("draft_id")) not in used_values
    }
    out["lab_drafts"] = [row for row in out["lab_drafts"] if str(row.get("draft_id")) not in used_labs]
    return out
