"""Versioned tune / held-out splits. A split is never part of a cache key.

Split files live at ``data/splits/<dataset>/<version>.json`` (STA-268 §6.7).
Version is the partition content hash; ``made_from``, ``created_at`` and
``note`` are not hashed. There is no default split ratio or seed: with no
selected version every record is tune (STA-268 §6.7, STA-275).
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import replace_text
from ecgpipeline.canonical_json import canonical_json
from ecgpipeline.content_hash import signal_content_hash
from ecgpipeline.paths import SPLITS_ROOT
from evaluation.datasets import DatasetStore

SPLIT_PREFIX = "sp1-"
SPLIT_VERSION = re.compile(rf"^{SPLIT_PREFIX}[0-9a-f]{{12}}$")
SPLIT_SCHEMA = 1
SET_TUNE = "tune"
SET_HELD_OUT = "held-out"
SET_UNASSIGNED = "unassigned"
SETS = (SET_TUNE, SET_HELD_OUT, SET_UNASSIGNED)
# STA-268 §6.7 / STA-275: blank cells form an "unknown" chip.
UNKNOWN_VALUE = "unknown"
# STA-268 §6.7 / STA-275: offer records.csv columns with at most 50 distinct values.
MAX_SPLIT_COLUMN_VALUES = 50
_PATH_COLUMNS = frozenset({"npy", "path", "signal_path", "file", "filename"})
WARN_PATIENT_BOTH = "patient_in_both_sets"
WARN_CONTENT_HASH_BOTH = "content_hash_both_sets"
WARN_UNASSIGNED = "unassigned"
WARN_MISSING_VERSION = "missing_version"


class SplitError(ValueError):
    """Invalid split file or save request."""


def split_version(tune: list[str], held_out: list[str]) -> str:
    payload = {
        "tune": sorted(str(item) for item in tune),
        "held_out": sorted(str(item) for item in held_out),
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return f"{SPLIT_PREFIX}{digest[:12]}"


def splits_dir(dataset: str, root: Path | None = None) -> Path:
    base = Path(root) if root is not None else SPLITS_ROOT
    return base / str(dataset)


def assert_split_versions(versions: Mapping[str, str | None] | None) -> None:
    """Refuse a bad version before any split file is opened.

    ``None`` and ``""`` mean no split and are skipped. Only values are
    validated, plus a dataset key that is not a safe path component. An
    unknown but safe dataset key is left for the caller to ignore.
    """
    from ecgpipeline.signal_ids import is_safe_component

    for key, value in dict(versions or {}).items():
        if value is None:
            continue
        text = str(value).strip()
        if text == "":
            continue
        if not SPLIT_VERSION.fullmatch(text) or not is_safe_component(str(key)):
            raise SplitError("Invalid split version.")


def split_path(dataset: str, version: str, root: Path | None = None) -> Path:
    from ecgpipeline.signal_ids import is_safe_component

    if not is_safe_component(str(dataset or "")) or not SPLIT_VERSION.fullmatch(str(version or "")):
        raise SplitError("Invalid split version.")
    return splits_dir(dataset, root) / f"{version}.json"


def default_split_column(store: DatasetStore, dataset: str) -> str:
    """``split.field``, else the patient id column, else ``record_id`` (STA-268 §6.7)."""
    try:
        manifest = store.load_manifest(dataset)
    except Exception:
        return "record_id"
    return manifest.split_field or manifest.patient_id_column or "record_id"


def cell_value(row: Mapping[str, str], column: str) -> str:
    if column == "record_id":
        return str(row.get("record_id") or "")
    raw = row.get(column)
    if raw is None or str(raw).strip() == "":
        return UNKNOWN_VALUE
    return str(raw).strip()


def validate_split_payload(
    payload: Mapping[str, Any],
    dataset: str,
    record_ids: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise SplitError("split must be a JSON object")
    if payload.get("schema") != SPLIT_SCHEMA:
        raise SplitError("split schema must be 1")
    if str(payload.get("dataset") or "") != dataset:
        raise SplitError(f"split dataset {payload.get('dataset')!r} does not match {dataset!r}")
    tune_raw = payload.get("tune")
    held_raw = payload.get("held_out")
    if not isinstance(tune_raw, list) or not isinstance(held_raw, list):
        raise SplitError("split tune and held_out must be lists")
    tune = [str(item) for item in tune_raw]
    held = [str(item) for item in held_raw]
    version = str(payload.get("version") or "")
    expected = split_version(tune, held)
    if version != expected:
        raise SplitError(f"split version {version} does not match content {expected}")
    overlap = sorted(set(tune) & set(held))
    if overlap:
        raise SplitError(f"id {overlap[0]} is in both tune and held_out")
    if record_ids is not None:
        unknown = [item for item in [*tune, *held] if item not in record_ids]
        if unknown:
            raise SplitError(f"unknown record id {unknown[0]}")
    return dict(payload)


def load_split(
    dataset: str,
    version: str,
    root: Path | None = None,
    *,
    record_ids: set[str] | None = None,
    validate: bool = False,
) -> dict[str, Any] | None:
    path = split_path(dataset, version, root)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if validate or record_ids is not None:
        validate_split_payload(payload, dataset, record_ids)
    return payload


def _record_ids(store: DatasetStore | None, dataset: str) -> set[str] | None:
    if store is None:
        return None
    return {
        str(row.get("record_id") or "")
        for row in store.records_rows(dataset)
        if row.get("record_id")
    }


def _counts_for_lists(
    store: DatasetStore | None,
    dataset: str,
    tune: list[str],
    held_out: list[str],
    unassigned: list[str] | None = None,
) -> dict[str, int]:
    counts = {
        "tune": len(tune),
        "held_out": len(held_out),
        "unassigned": len(unassigned or []),
    }
    if store is None:
        return counts
    try:
        manifest = store.load_manifest(dataset)
    except Exception:
        return counts
    patient_col = manifest.patient_id_column
    rows = {str(row.get("record_id") or ""): row for row in store.records_rows(dataset)}

    def patients(ids: list[str]) -> int:
        names: set[str] = set()
        for record_id in ids:
            row = rows.get(record_id) or {}
            if patient_col:
                pid = str(row.get(patient_col) or "").strip() or record_id
            else:
                pid = record_id
            names.add(pid)
        return len(names)

    counts["tune_patients"] = patients(tune)
    counts["held_out_patients"] = patients(held_out)
    return counts


def list_splits(
    dataset: str,
    root: Path | None = None,
    store: DatasetStore | None = None,
) -> list[dict[str, Any]]:
    folder = splits_dir(dataset, root)
    if not folder.is_dir():
        return []
    record_ids = _record_ids(store, dataset)
    rows: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.json")):
        try:
            payload = load_split(
                dataset, path.stem, root, record_ids=record_ids, validate=True,
            )
        except SplitError:
            continue
        if payload is None:
            continue
        tune = [str(item) for item in (payload.get("tune") or [])]
        held = [str(item) for item in (payload.get("held_out") or [])]
        rows.append(
            {
                "version": str(payload.get("version") or path.stem),
                "created_at": payload.get("created_at"),
                "note": payload.get("note") or "",
                "made_from": payload.get("made_from"),
                "counts": _counts_for_lists(store, dataset, tune, held),
            }
        )
    return rows


def editor_columns(store: DatasetStore, dataset: str) -> tuple[str, list[dict[str, Any]]]:
    """Columns for the New split… editor (STA-268 §6.7)."""
    default = default_split_column(store, dataset)
    try:
        rows = store.records_rows(dataset)
    except Exception:
        rows = []
    try:
        manifest = store.load_manifest(dataset)
        split_field = manifest.split_field
        patient_col = manifest.patient_id_column
    except Exception:
        split_field = None
        patient_col = None
    offered: list[str] = []

    def add(column: str | None) -> None:
        name = str(column or "").strip()
        if name and name not in offered:
            offered.append(name)

    add(split_field)
    add(patient_col)
    add("record_id")
    csv_columns: list[str] = []
    if rows:
        csv_columns = [
            key for key in rows[0]
            if key != "record_id" and key not in _PATH_COLUMNS
        ]
    for column in csv_columns:
        distinct = _value_counts(rows, column)
        if len(distinct) <= MAX_SPLIT_COLUMN_VALUES:
            add(column)
    columns = []
    for column in offered:
        values = [
            {"value": value, "count": count}
            for value, count in sorted(_value_counts(rows, column).items())
        ]
        columns.append({"name": column, "values": values})
    return default, columns


def _value_counts(rows: list[Mapping[str, str]], column: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = cell_value(row, column)
        counts[value] = counts.get(value, 0) + 1
    return counts


def propose_split(
    store: DatasetStore,
    dataset: str,
    column: str,
    held_out_values: list[str],
) -> dict[str, Any]:
    """Build tune / held-out lists. Does not write a file."""
    held_values = {str(item) for item in held_out_values}
    tune: list[str] = []
    held: list[str] = []
    for row in store.records_rows(dataset):
        record_id = str(row.get("record_id") or "")
        if not record_id:
            continue
        if cell_value(row, column) in held_values:
            held.append(record_id)
        else:
            tune.append(record_id)
    version = split_version(tune, held)
    assignment = _assignment_for_lists(store, dataset, tune, held)
    warnings = _dataset_patient_warnings(store, dataset, assignment)
    unassigned = [record_id for record_id, bucket in assignment.items() if bucket == SET_UNASSIGNED]
    return {
        "tune": sorted(tune),
        "held_out": sorted(held),
        "version": version,
        "counts": _counts_for_lists(store, dataset, tune, held, unassigned),
        "warnings": warnings,
        "made_from": {"column": column, "held_out_values": sorted(held_values)},
    }


def save_split(
    dataset: str,
    tune: list[str],
    held_out: list[str],
    *,
    made_from: dict[str, Any] | None = None,
    note: str = "",
    root: Path | None = None,
    clock: datetime | None = None,
    store: DatasetStore | None = None,
) -> dict[str, Any]:
    tune_list = [str(item) for item in tune]
    held_list = [str(item) for item in held_out]
    overlap = sorted(set(tune_list) & set(held_list))
    if overlap:
        raise SplitError(f"id {overlap[0]} is in both tune and held_out")
    record_ids = _record_ids(store, dataset)
    if record_ids is not None:
        unknown = [item for item in [*tune_list, *held_list] if item not in record_ids]
        if unknown:
            raise SplitError(f"unknown record id {unknown[0]}")
    version = split_version(tune_list, held_list)
    existing = load_split(dataset, version, root)
    if existing is not None:
        try:
            validate_split_payload(existing, dataset, record_ids)
        except SplitError:
            existing = None
        else:
            return existing
    moment = clock if clock is not None else datetime.now(timezone.utc)
    payload = {
        "schema": SPLIT_SCHEMA,
        "dataset": dataset,
        "version": version,
        "tune": sorted(tune_list),
        "held_out": sorted(held_list),
        "made_from": made_from,
        "created_at": moment.astimezone(timezone.utc).isoformat(),
        "note": str(note or ""),
    }
    validate_split_payload(payload, dataset, record_ids)
    path = split_path(dataset, version, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_text(path, json.dumps(payload, indent=2) + "\n")
    return payload


def resolve_sets(
    store: DatasetStore,
    versions: Mapping[str, str | None] | None,
    *,
    splits_root: Path | None = None,
) -> tuple[dict[str, str], list[dict[str, str]], dict[str, str | None]]:
    """Return ``{signal_id: set}``, warnings, and the resolved version per dataset.

    A missing or unknown version is treated as no split: every record is tune
    and the recorded version is ``None``.
    """
    assert_split_versions(versions)
    chosen = dict(versions or {})
    sets: dict[str, str] = {}
    warnings: list[dict[str, str]] = []
    recorded: dict[str, str | None] = {}
    assignments: dict[str, dict[str, str]] = {}
    for name in store.list_names():
        version = chosen.get(name)
        version_text = str(version).strip() if version else ""
        rows = store.records_rows(name)
        record_ids = [str(row.get("record_id") or "") for row in rows if row.get("record_id")]
        known = set(record_ids)
        if not version_text:
            recorded[name] = None
            assignment = {record_id: SET_TUNE for record_id in record_ids}
            assignments[name] = assignment
            for record_id in record_ids:
                sets[f"dataset:{name}/{record_id}"] = SET_TUNE
            continue
        try:
            payload = load_split(
                name, version_text, splits_root, record_ids=known, validate=True,
            )
        except SplitError:
            payload = None
        if payload is None:
            warnings.append(
                {
                    "dataset": name,
                    "code": WARN_MISSING_VERSION,
                    "message": f"split {version_text} no longer exists",
                }
            )
            recorded[name] = None
            assignment = {record_id: SET_TUNE for record_id in record_ids}
            assignments[name] = assignment
            for record_id in record_ids:
                sets[f"dataset:{name}/{record_id}"] = SET_TUNE
            continue
        recorded[name] = str(payload.get("version") or version_text)
        tune = [str(item) for item in (payload.get("tune") or [])]
        held = [str(item) for item in (payload.get("held_out") or [])]
        assignment = _assignment_for_lists(store, name, tune, held)
        assignments[name] = assignment
        warnings.extend(_dataset_patient_warnings(store, name, assignment))
        unassigned = [record_id for record_id, bucket in assignment.items() if bucket == SET_UNASSIGNED]
        if unassigned:
            warnings.append(
                {
                    "dataset": name,
                    "code": WARN_UNASSIGNED,
                    "message": (
                        f"{len(unassigned)} record"
                        f"{'s' if len(unassigned) != 1 else ''} unassigned"
                    ),
                }
            )
        for record_id in record_ids:
            sets[f"dataset:{name}/{record_id}"] = assignment[record_id]
    warnings.extend(_content_hash_warnings(store, assignments))
    return sets, warnings, recorded


def resolve_payload(
    store: DatasetStore,
    versions: Mapping[str, str | None] | None,
    *,
    splits_root: Path | None = None,
) -> dict[str, Any]:
    sets, warnings, recorded = resolve_sets(store, versions, splits_root=splits_root)
    counts: dict[str, dict[str, int]] = {}
    for name in store.list_names():
        by_set: dict[str, list[str]] = {SET_TUNE: [], SET_HELD_OUT: [], SET_UNASSIGNED: []}
        prefix = f"dataset:{name}/"
        for signal_id, bucket in sets.items():
            if not signal_id.startswith(prefix):
                continue
            record_id = signal_id[len(prefix):]
            by_set.setdefault(bucket, []).append(record_id)
        counts[name] = _counts_for_lists(
            store,
            name,
            by_set[SET_TUNE],
            by_set[SET_HELD_OUT],
            by_set[SET_UNASSIGNED],
        )
    return {
        "sets": sets,
        "counts": counts,
        "warnings": warnings,
        "recorded": recorded,
    }


def _assignment_for_lists(
    store: DatasetStore,
    dataset: str,
    tune: list[str],
    held_out: list[str],
) -> dict[str, str]:
    tune_set = set(tune)
    held_set = set(held_out)
    overlap = tune_set & held_set
    assignment: dict[str, str] = {}
    for row in store.records_rows(dataset):
        record_id = str(row.get("record_id") or "")
        if not record_id:
            continue
        if record_id in held_set and record_id not in overlap:
            assignment[record_id] = SET_HELD_OUT
        elif record_id in tune_set:
            assignment[record_id] = SET_TUNE
        else:
            assignment[record_id] = SET_UNASSIGNED
    return assignment


def _dataset_patient_warnings(
    store: DatasetStore,
    dataset: str,
    assignment: Mapping[str, str],
) -> list[dict[str, str]]:
    try:
        manifest = store.load_manifest(dataset)
    except Exception:
        return []
    patient_col = manifest.patient_id_column
    if not patient_col:
        return []
    by_patient: dict[str, set[str]] = {}
    for row in store.records_rows(dataset):
        record_id = str(row.get("record_id") or "")
        if not record_id:
            continue
        bucket = assignment.get(record_id)
        if bucket not in {SET_TUNE, SET_HELD_OUT}:
            continue
        pid = str(row.get(patient_col) or "").strip() or record_id
        by_patient.setdefault(pid, set()).add(bucket)
    warnings: list[dict[str, str]] = []
    for pid, buckets in sorted(by_patient.items()):
        if SET_TUNE in buckets and SET_HELD_OUT in buckets:
            warnings.append(
                {
                    "dataset": dataset,
                    "code": WARN_PATIENT_BOTH,
                    "message": f"patient {pid} has records in both sets",
                }
            )
    return warnings


def _content_hash_warnings(
    store: DatasetStore,
    assignments: Mapping[str, Mapping[str, str]],
) -> list[dict[str, str]]:
    by_hash: dict[str, list[tuple[str, str, str]]] = {}
    for dataset, assignment in assignments.items():
        for record_id, bucket in assignment.items():
            if bucket not in {SET_TUNE, SET_HELD_OUT}:
                continue
            path = store.npy_path(dataset, record_id)
            try:
                digest = signal_content_hash(path)
            except Exception:
                continue
            by_hash.setdefault(digest, []).append((dataset, record_id, bucket))
    warnings: list[dict[str, str]] = []
    seen: set[str] = set()
    for digest, items in by_hash.items():
        buckets = {bucket for _dataset, _record_id, bucket in items}
        datasets = {dataset for dataset, _record_id, _bucket in items}
        if SET_TUNE in buckets and SET_HELD_OUT in buckets and len(datasets) > 1:
            if digest in seen:
                continue
            seen.add(digest)
            labels = ", ".join(
                f"{dataset}/{record_id}={bucket}"
                for dataset, record_id, bucket in items
            )
            warnings.append(
                {
                    "dataset": items[0][0],
                    "code": WARN_CONTENT_HASH_BOTH,
                    "message": (
                        "same content hash is tune in one dataset and held-out "
                        f"in another ({labels})"
                    ),
                }
            )
    return warnings
