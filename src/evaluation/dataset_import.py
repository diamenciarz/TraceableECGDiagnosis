"""Zip/folder import into ``data/datasets/<name>/`` (engine, STA-279)."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import stat
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from ecgpipeline.signal_ids import is_safe_component
from ecgpipeline.signal_labels import Problem
from evaluation.datasets import (
    DatasetStore,
    _read_records_csv,
    fill_context_from_row,
    summarize_datasets,
    validate_dataset_dir,
)

DEFAULT_DATASETS_MAX_UPLOAD_MB = 2048
_CHUNK = 1024 * 1024
_WINDOWS_ABS = re.compile(r"^[A-Za-z]:")
_SKIP_TOP = frozenset({"__macosx", ".ds_store"})


class DatasetImportError(Exception):
    """Failed import. ``status`` is 400, 409 or 413."""

    def __init__(
        self,
        status: int,
        errors: list[Problem],
        warnings: list[Problem] | None = None,
    ) -> None:
        self.status = int(status)
        self.errors = list(errors)
        self.warnings = list(warnings or [])
        super().__init__(self.errors[0].message if self.errors else "dataset import failed")

    def as_json(self) -> dict[str, Any]:
        return {
            "errors": [asdict(item) for item in self.errors],
            "warnings": [asdict(item) for item in self.warnings],
        }


def import_dataset(
    path: str | Path,
    *,
    root: str | Path | None = None,
    max_upload_mb: int | None = None,
) -> tuple[dict[str, Any], list[Problem]]:
    """Copy a zip or folder into ``root/<name>/`` after validation.

    Unzips or copies into ``root/.incoming/<uuid>/``, runs ``validate_dataset_dir``,
    then ``os.rename``s onto ``root/<name>/``. The incoming directory is removed
    on every path, including failure. Never overwrites an existing dataset.
    """
    source = Path(path)
    store = DatasetStore(root)
    datasets_root = store.root
    limit = _max_bytes(max_upload_mb)
    if not source.exists():
        raise DatasetImportError(
            400,
            [Problem(path=".", message=f"path does not exist: {source}")],
        )
    if source.is_symlink():
        raise DatasetImportError(
            400,
            [Problem(path=".", message="symlink is not allowed")],
        )
    datasets_root.mkdir(parents=True, exist_ok=True)
    incoming_root = datasets_root / ".incoming"
    batch = incoming_root / str(uuid4())
    batch.mkdir(parents=True)
    try:
        if source.is_file():
            _extract_zip(source, batch, limit)
        elif source.is_dir():
            _copy_folder(source, batch, limit)
        else:
            raise DatasetImportError(
                400,
                [Problem(path=".", message="not a zip or folder")],
            )
        payload = _unwrap(batch)
        name = _peek_name(payload)
        if name and is_safe_component(name):
            payload = _ensure_named_dir(batch, payload, name)
        _fill_incoming_contexts(payload)
        errors, warnings = validate_dataset_dir(payload)
        if errors:
            raise DatasetImportError(400, errors, warnings)
        if not name:
            name = payload.name
        dest = datasets_root / name
        if dest.exists():
            raise DatasetImportError(
                409,
                [Problem(
                    path="dataset.json#name",
                    message=f"dataset '{name}' already exists",
                )],
                warnings,
            )
        try:
            os.rename(payload, dest)
        except OSError as exc:
            if dest.exists():
                raise DatasetImportError(
                    409,
                    [Problem(
                        path="dataset.json#name",
                        message=f"dataset '{name}' already exists",
                    )],
                    warnings,
                ) from exc
            raise
        summary = _summary_for(store, name)
        return summary, warnings
    except DatasetImportError:
        raise
    except OSError as exc:
        raise DatasetImportError(
            400,
            [Problem(path=".", message=str(exc))],
        ) from exc
    finally:
        if batch.exists():
            shutil.rmtree(batch, ignore_errors=True)


def _fill_incoming_contexts(payload: Path) -> None:
    """Add missing patient-context lines to each incoming record, before validation."""
    csv_path = payload / "records.csv"
    records = payload / "records"
    if not csv_path.is_file() or csv_path.is_symlink() or not records.is_dir():
        return
    try:
        rows = list(_read_records_csv(csv_path))
    except (OSError, UnicodeDecodeError, csv.Error):
        return
    for row in rows:
        record_id = str(row.get("record_id") or "").strip()
        if not record_id or not is_safe_component(record_id):
            continue
        folder = records / record_id
        if folder.is_symlink() or not folder.is_dir():
            continue
        fill_context_from_row(folder, row)


def _max_bytes(max_upload_mb: int | None) -> int:
    if max_upload_mb is not None:
        mb = int(max_upload_mb)
    else:
        raw = os.environ.get("DATASETS_MAX_UPLOAD_MB", "")
        mb = int(raw) if str(raw).strip() else DEFAULT_DATASETS_MAX_UPLOAD_MB
    if mb < 0:
        mb = 0
    return mb * 1024 * 1024


def _summary_for(store: DatasetStore, name: str) -> dict[str, Any]:
    rows = summarize_datasets(store.root)
    for row in rows:
        if row.get("name") == name:
            return row
    return {"name": name, "title": name, "records": 0, "patients": 0, "columns": [], "status": "ok", "problems": []}


def _peek_name(payload: Path) -> str | None:
    path = payload / "dataset.json"
    if not path.is_file() or path.is_symlink():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    name = raw.get("name")
    if name is None or not str(name).strip():
        return None
    return str(name).strip()


def _unwrap(batch: Path) -> Path:
    children = [
        child
        for child in batch.iterdir()
        if child.name.lower() not in _SKIP_TOP and not child.name.startswith("._")
    ]
    dirs = [child for child in children if child.is_dir() and not child.is_symlink()]
    files = [child for child in children if child.is_file()]
    if len(dirs) == 1 and not files:
        return dirs[0]
    return batch


def _ensure_named_dir(batch: Path, payload: Path, name: str) -> Path:
    target = batch / name
    if payload.resolve() == target.resolve():
        return payload
    if payload.parent.resolve() == batch.resolve():
        payload.rename(target)
        return target
    target.mkdir(parents=True, exist_ok=False)
    for child in list(batch.iterdir()):
        if child.resolve() == target.resolve():
            continue
        child.rename(target / child.name)
    return target


def _extract_zip(source: Path, batch: Path, limit: int) -> None:
    try:
        archive = zipfile.ZipFile(source)
    except zipfile.BadZipFile as exc:
        raise DatasetImportError(
            400,
            [Problem(path=".", message=f"not a zip: {exc}")],
        ) from exc
    with archive:
        members = [_check_zip_member(info) for info in archive.infolist()]
        header_total = sum(size for _, size in members)
        if header_total > limit:
            raise DatasetImportError(
                413,
                [_oversize_problem(limit)],
            )
        written = 0
        for info, _size in members:
            rel = _zip_rel(info.filename)
            if _skip_rel(rel):
                continue
            if info.is_dir() or rel.endswith("/"):
                dest_dir = _safe_dest(batch, rel.rstrip("/"))
                dest_dir.mkdir(parents=True, exist_ok=True)
                continue
            dest = _safe_dest(batch, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info, "r") as handle:
                written = _write_limited(handle, dest, written, limit)


def _check_zip_member(info: zipfile.ZipInfo) -> tuple[zipfile.ZipInfo, int]:
    rel = _zip_rel(info.filename)
    if _zip_is_symlink(info):
        raise DatasetImportError(
            400,
            [Problem(path=rel or info.filename, message="symlink is not allowed")],
        )
    if info.file_size < 0:
        raise DatasetImportError(
            400,
            [Problem(path=rel or info.filename, message="unsafe path")],
        )
    if _skip_rel(rel):
        return info, 0
    return info, int(info.file_size)


def _zip_is_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0xFFFF
    return stat.S_ISLNK(mode)


def _zip_rel(name: str) -> str:
    raw = str(name or "").replace("\\", "/")
    if not raw or raw.startswith("/") or _WINDOWS_ABS.match(raw) or _WINDOWS_ABS.match(str(name or "")):
        raise DatasetImportError(
            400,
            [Problem(path=str(name or "."), message="unsafe path")],
        )
    parts = [part for part in raw.split("/") if part and part != "."]
    if any(part == ".." for part in parts):
        raise DatasetImportError(
            400,
            [Problem(path=raw, message="unsafe path")],
        )
    if "\x00" in raw:
        raise DatasetImportError(
            400,
            [Problem(path=raw, message="unsafe path")],
        )
    return "/".join(parts)


def _skip_rel(rel: str) -> bool:
    if not rel:
        return True
    parts = rel.split("/")
    if parts[0].lower() in _SKIP_TOP:
        return True
    return any(part == ".DS_Store" or part.startswith("._") for part in parts)


def _safe_dest(batch: Path, rel: str) -> Path:
    dest = (batch / rel).resolve()
    root = batch.resolve()
    if dest != root and root not in dest.parents:
        raise DatasetImportError(
            400,
            [Problem(path=rel, message="unsafe path")],
        )
    return dest


def _write_limited(handle: Any, dest: Path, written: int, limit: int) -> int:
    with dest.open("wb") as out:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            written += len(chunk)
            if written > limit:
                raise DatasetImportError(413, [_oversize_problem(limit)])
            out.write(chunk)
    return written


def _copy_folder(source: Path, batch: Path, limit: int) -> None:
    header = _folder_uncompressed_size(source)
    if header > limit:
        raise DatasetImportError(413, [_oversize_problem(limit)])
    written = 0
    for dirpath, dirnames, filenames in os.walk(source, followlinks=False):
        current = Path(dirpath)
        rel_dir = current.relative_to(source)
        for name in list(dirnames):
            child = current / name
            child_rel = (rel_dir / name).as_posix() if rel_dir.parts else name
            if child.is_symlink():
                raise DatasetImportError(
                    400,
                    [Problem(path=child_rel, message="symlink is not allowed")],
                )
            if _skip_rel(child_rel):
                dirnames.remove(name)
                continue
            _safe_dest(batch, child_rel).mkdir(parents=True, exist_ok=True)
        for name in filenames:
            child = current / name
            child_rel = (rel_dir / name).as_posix() if rel_dir.parts else name
            if _skip_rel(child_rel):
                continue
            if child.is_symlink():
                raise DatasetImportError(
                    400,
                    [Problem(path=child_rel, message="symlink is not allowed")],
                )
            dest = _safe_dest(batch, child_rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with child.open("rb") as handle:
                written = _write_limited(handle, dest, written, limit)


def _folder_uncompressed_size(source: Path) -> int:
    total = 0
    for dirpath, dirnames, filenames in os.walk(source, followlinks=False):
        current = Path(dirpath)
        rel_dir = current.relative_to(source)
        for name in list(dirnames):
            child = current / name
            child_rel = (rel_dir / name).as_posix() if rel_dir.parts else name
            if child.is_symlink():
                raise DatasetImportError(
                    400,
                    [Problem(path=child_rel, message="symlink is not allowed")],
                )
            if _skip_rel(child_rel):
                dirnames.remove(name)
        for name in filenames:
            child = current / name
            child_rel = (rel_dir / name).as_posix() if rel_dir.parts else name
            if _skip_rel(child_rel):
                continue
            if child.is_symlink():
                raise DatasetImportError(
                    400,
                    [Problem(path=child_rel, message="symlink is not allowed")],
                )
            try:
                total += child.stat().st_size
            except OSError:
                continue
    return total


def _oversize_problem(limit: int) -> Problem:
    mb = limit // (1024 * 1024)
    return Problem(
        path=".",
        message=f"uncompressed size exceeds {mb} MB",
    )
