"""Dataset store, directory validator, and DatasetSignalSource (engine)."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import write_path_atomic
from ecgpipeline.content_hash import signal_content_hash
from ecgpipeline.paths import (
    DATASETS_ROOT,
    UPLOADED_CONTEXT_FILENAME,
    UPLOADED_LABEL_FILENAME,
    UPLOADED_SIGNAL_FILENAME,
)
from ecgpipeline.signal_ids import SignalId, is_safe_component
from ecgpipeline.signal_labels import LABEL_SCHEMA, Problem, validate_signal_labels
from kb.qualifier_context import (
    AGENT_LABEL_KEYS,
    GROUND_TRUTH_KEYS,
    PATIENT_CONTEXT_KEYS,
    append_missing_patient_lines,
)
from ecgpipeline.signal_source import (
    UNKNOWN,
    LoadedSignal,
    SignalContext,
    Unknown,
)

_PATH_COLUMNS = frozenset({"npy", "path", "signal_path", "file", "filename"})

# records.csv columns copied into the reasoning session. Diagnosis and answer
# columns stay out. A deny-list is not enough: LUDB columns such as rhythm and
# axis are not ground-truth keys, and a new column would pass through with them.
# A blank cell in an allow-list column is missing: it is not stored as UNKNOWN.
SESSION_CONTEXT_COLUMNS = frozenset({"age", "sex", "height", "weight"})

# 5.1 on-disk layout. dataset_format_help() is the one source the UI displays.
DATASET_LAYOUT: tuple[tuple[str, str], ...] = (
    (
        "dataset.json",
        "manifest: schema, name, title, source_url, license, version, "
        "patient_id_column, split, derived_from",
    ),
    (
        "records.csv",
        "record_id first, then the dataset's metadata columns; no path column; "
        "joined to record folders by record_id. The reasoning agent receives only "
        "nothing from this file; age, sex, height, and weight cells are copied into "
        "a context.txt line only when that file lacks the line. A blank cell is missing",
    ),
    ("records/<record_id>/signal.npy", "2-D numeric array"),
    ("records/<record_id>/label.json", "ground truth"),
    ("records/<record_id>/context.txt", "optional; patient context only, never an answer key"),
)


@dataclass(frozen=True)
class DatasetManifest:
    schema: int
    name: str
    title: str
    source_url: str | None
    license: str | None
    version: str | None
    patient_id_column: str | None
    split_field: str | None
    derived_from: tuple[str, ...] | None
    raw: Mapping[str, Any]


class DatasetStore:
    """Read ``data/datasets/<ds>/{dataset.json, records.csv, records/<id>/}`` by record_id."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else DATASETS_ROOT

    def dataset_dir(self, name: str) -> Path:
        return self.root / name

    def record_dir(self, name: str, record_id: str) -> Path:
        return self.dataset_dir(name) / "records" / record_id

    def npy_path(self, name: str, record_id: str) -> Path:
        return self.record_dir(name, record_id) / UPLOADED_SIGNAL_FILENAME

    def label_path(self, name: str, record_id: str) -> Path:
        return self.record_dir(name, record_id) / UPLOADED_LABEL_FILENAME

    def context_path(self, name: str, record_id: str) -> Path:
        return self.record_dir(name, record_id) / UPLOADED_CONTEXT_FILENAME

    def list_names(self) -> list[str]:
        if not self.root.is_dir():
            return []
        names: list[str] = []
        for child in sorted(self.root.iterdir()):
            if child.is_dir() and not child.name.startswith(".") and is_safe_component(child.name):
                names.append(child.name)
        return names

    def load_manifest(self, name: str) -> DatasetManifest:
        path = self.dataset_dir(name) / "dataset.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{path} must be a JSON object")
        split = raw.get("split")
        split_field = None
        if isinstance(split, dict):
            field = split.get("field")
            split_field = str(field).strip() if field is not None and str(field).strip() else None
        derived = raw.get("derived_from")
        derived_from = None
        if isinstance(derived, list):
            derived_from = tuple(str(item) for item in derived)
        patient_col = raw.get("patient_id_column")
        patient_id_column = (
            None
            if patient_col is None or str(patient_col).strip() == ""
            else str(patient_col).strip()
        )
        return DatasetManifest(
            schema=int(raw["schema"]) if raw.get("schema") is not None else 1,
            name=str(raw.get("name") or name),
            title=str(raw.get("title") or name),
            source_url=_optional_str(raw.get("source_url")),
            license=_optional_str(raw.get("license")),
            version=_optional_str(raw.get("version")),
            patient_id_column=patient_id_column,
            split_field=split_field,
            derived_from=derived_from,
            raw=raw,
        )

    def records_rows(self, name: str) -> list[dict[str, str]]:
        path = self.dataset_dir(name) / "records.csv"
        return list(_read_records_csv(path))

    def metadata_row(self, name: str, record_id: str) -> dict[str, str] | None:
        for row in self.records_rows(name):
            if row.get("record_id") == record_id:
                return row
        return None


def dataset_format_help() -> str:
    """Short format note generated from DATASET_LAYOUT and LABEL_SCHEMA."""
    lines = [
        "Dataset format",
        "A zip (or folder) whose root, or single top folder, contains:",
    ]
    for rel, note in DATASET_LAYOUT:
        lines.append(f"- {rel} — {note}")
    lines.append("label.json keys:")
    keys = LABEL_SCHEMA.get("keys")
    if isinstance(keys, dict):
        for name, typ in keys.items():
            lines.append(f"- {name}: {typ}")
    types = LABEL_SCHEMA.get("types")
    ground = types.get("ground_truth") if isinstance(types, dict) else None
    if isinstance(ground, dict):
        lines.append("ground_truth fields:")
        for name, typ in ground.items():
            lines.append(f"- {name}: {typ}")
    return "\n".join(lines)


def summarize_datasets(root: str | Path | None = None) -> list[dict[str, Any]]:
    """Cheap dataset list: file presence and records.csv, no label-schema walk."""
    store = DatasetStore(root)
    return [_summarize_dataset(store, name) for name in store.list_names()]


def _summarize_dataset(store: DatasetStore, name: str) -> dict[str, Any]:
    problems: list[str] = []
    title = name
    source_url: str | None = None
    license_value: str | None = None
    patient_id_column: str | None = None
    split_field: str | None = None
    columns: list[str] = []
    records = 0
    patients = 0
    try:
        manifest = store.load_manifest(name)
        title = manifest.title
        source_url = manifest.source_url
        license_value = manifest.license
        patient_id_column = manifest.patient_id_column
        split_field = manifest.split_field
    except FileNotFoundError:
        problems.append("dataset.json: missing")
    except Exception as exc:
        problems.append(f"dataset.json: {exc}")

    csv_path = store.dataset_dir(name) / "records.csv"
    rows: list[dict[str, str]] = []
    if not csv_path.is_file():
        problems.append("records.csv: missing")
    else:
        try:
            rows = store.records_rows(name)
        except Exception as exc:
            problems.append(f"records.csv: {exc}")
            rows = []
        if rows:
            columns = [
                key for key in rows[0]
                if key != "record_id" and key not in _PATH_COLUMNS
            ]
        ids: list[str] = []
        patient_ids: set[str] = set()
        for row in rows:
            record_id = str(row.get("record_id") or "").strip()
            if not record_id:
                problems.append("records.csv: empty record_id")
                continue
            ids.append(record_id)
            if patient_id_column:
                pid = str(row.get(patient_id_column) or "").strip()
                patient_ids.add(pid or record_id)
            else:
                patient_ids.add(record_id)
            if not store.record_dir(name, record_id).is_dir():
                problems.append(f"records/{record_id}: missing folder")
                continue
            if not store.npy_path(name, record_id).is_file():
                problems.append(f"records/{record_id}/signal.npy: missing")
            if not store.label_path(name, record_id).is_file():
                problems.append(f"records/{record_id}/label.json: missing")
        records = len(ids)
        patients = len(patient_ids)
        records_root = store.dataset_dir(name) / "records"
        if records_root.is_dir():
            known = set(ids)
            for child in sorted(records_root.iterdir()):
                if child.is_dir() and child.name not in known:
                    problems.append(f"records/{child.name}: no records.csv row")

    return {
        "name": name,
        "title": title,
        "records": records,
        "patients": patients,
        "source_url": source_url,
        "license": license_value,
        "columns": columns,
        "status": "ok" if not problems else "invalid",
        "problems": problems,
        "patient_id_column": patient_id_column,
        "split_field": split_field,
    }


class DatasetSignalSource:
    """``dataset:<ds>/<record>`` recordings under a DatasetStore."""

    kind = "dataset"

    def __init__(self, store: DatasetStore | None = None) -> None:
        self.store = store if store is not None else DatasetStore()

    def npy_path(self, sid: SignalId) -> Path:
        self._require_kind(sid)
        return self.store.npy_path(sid.group, sid.name)

    def label_path(self, sid: SignalId) -> Path:
        self._require_kind(sid)
        return self.store.label_path(sid.group, sid.name)

    def load(self, sid: SignalId) -> LoadedSignal:
        import numpy as np

        self._require_kind(sid)
        npy = self.npy_path(sid)
        samples = np.load(npy, allow_pickle=False)
        fs, channels = _fs_and_channels(self.label_path(sid))
        return LoadedSignal(
            samples=samples,
            fs=fs,
            channels=channels,
            n_samples=_n_samples(samples, channels),
            content_hash=signal_content_hash(npy),
        )

    def context(self, sid: SignalId) -> SignalContext:
        self._require_kind(sid)
        ctx_path = self.store.context_path(sid.group, sid.name)
        if ctx_path.is_file():
            text: str | Unknown = _normalize_newlines(
                ctx_path.read_text(encoding="utf-8", errors="replace")
            )
        else:
            text = UNKNOWN
        return SignalContext(text=text, editable=False)

    def dataset_index_metadata(self, sid: SignalId) -> dict[str, object]:
        """Patient-context columns of this record's records.csv row.

        Dataset index only: shown in the Evaluation panel, never sent to an
        agent. The agent reads context.txt through ``context``.
        """
        self._require_kind(sid)
        row = self.store.metadata_row(sid.group, sid.name) or {}
        metadata: dict[str, object] = {}
        for key, value in row.items():
            if key == "record_id" or key in _PATH_COLUMNS:
                continue
            if str(key).strip().lower() not in SESSION_CONTEXT_COLUMNS:
                continue
            if _is_blank(value):
                continue
            metadata[key] = value
        return metadata

    def content_hash(self, sid: SignalId) -> str:
        self._require_kind(sid)
        return signal_content_hash(self.npy_path(sid))

    def _require_kind(self, sid: SignalId) -> None:
        if sid.kind != "dataset":
            raise ValueError(f"DatasetSignalSource cannot load '{sid}'")


def fill_context_from_row(record_dir: str | Path, row: Mapping[str, object]) -> bool:
    """Append the patient-context lines ``context.txt`` lacks, from a records.csv row.

    Only ``PATIENT_CONTEXT_KEYS`` columns with a value are used. An existing
    line (any value) is never changed or replaced. The file's own line ending is
    kept and existing bytes are untouched. Returns True when the file changed.
    The file is not opened when the row has nothing to add.
    """
    folder = Path(record_dir)
    wanted: list[str] = []
    for key, value in row.items():
        name = str(key).strip().lower()
        if name in PATIENT_CONTEXT_KEYS and not _is_blank(value):
            wanted.append(f"{name}: {str(value).strip()}")
    if not wanted:
        return False
    path = folder / UPLOADED_CONTEXT_FILENAME
    if path.is_symlink():
        return False
    old = path.read_bytes() if path.is_file() else b""
    text = old.decode("utf-8", errors="replace")
    generated = "\n".join(wanted) + "\n"
    merged = append_missing_patient_lines(text, generated)
    base = text.replace("\r\n", "\n").replace("\r", "\n")
    if base and not base.endswith("\n"):
        base += "\n"
    extra = merged[len(base):]
    if not extra:
        return False
    eol = "\r\n" if b"\r\n" in old else "\n"
    separator = b"" if (not old or old.endswith(b"\n")) else eol.encode("ascii")
    payload = old + separator + extra.replace("\n", eol).encode("utf-8")

    def write_to(tmp: Path) -> None:
        tmp.write_bytes(payload)

    write_path_atomic(path, write_to)
    return True


def validate_dataset_dir(path: str | Path) -> tuple[list[Problem], list[Problem]]:
    """Validate a dataset folder. Paths in Problem are relative to ``path``."""
    root = Path(path)
    errors: list[Problem] = []
    warnings: list[Problem] = []
    _check_unsafe_tree(root, errors)
    manifest, csv_rows, csv_columns = _validate_manifest_and_csv(root, errors, warnings)
    record_ids = _validate_record_join(root, csv_rows, errors)
    label_fields: dict[str, set[str]] = {}
    for record_id in record_ids:
        fields = _validate_record(root, record_id, errors, warnings, csv_columns)
        label_fields[record_id] = fields
    if manifest is not None:
        _validate_manifest_columns(
            manifest, csv_columns, label_fields, errors
        )
    return errors, warnings


def _validate_manifest_and_csv(
    root: Path,
    errors: list[Problem],
    warnings: list[Problem],
) -> tuple[dict[str, Any] | None, list[dict[str, str]], list[str]]:
    manifest = _validate_dataset_json(root, errors)
    csv_path = root / "records.csv"
    if not csv_path.is_file():
        errors.append(Problem(path="records.csv", message="missing"))
        return manifest, [], []
    try:
        rows = list(_read_records_csv(csv_path))
        columns = _csv_columns(csv_path)
    except (OSError, UnicodeDecodeError, csv.Error, ValueError) as exc:
        errors.append(Problem(path="records.csv", message=f"invalid: {exc}"))
        return manifest, [], []
    if "record_id" not in columns:
        errors.append(Problem(path="records.csv", message="no record_id column"))
        return manifest, rows, columns
    seen: dict[str, int] = {}
    for index, row in enumerate(rows):
        rid = row.get("record_id", "")
        if _is_blank(rid):
            errors.append(
                Problem(path="records.csv", message=f"row {index + 2} has a blank record_id")
            )
            continue
        if rid in seen:
            errors.append(
                Problem(path="records.csv", message=f"duplicate record_id '{rid}'")
            )
        seen[rid] = index
        for key, value in row.items():
            if key in {"record_id"} or key in _PATH_COLUMNS:
                continue
            if _is_blank(value):
                warnings.append(
                    Problem(
                        path="records.csv",
                        message=f"record {rid} column {key} is blank",
                    )
                )
    return manifest, rows, columns


def _validate_dataset_json(root: Path, errors: list[Problem]) -> dict[str, Any] | None:
    path = root / "dataset.json"
    if not path.is_file():
        errors.append(Problem(path="dataset.json", message="missing"))
        folder = root.name
        if not is_safe_component(folder):
            errors.append(
                Problem(path="dataset.json#name", message=f"invalid dataset name '{folder}'")
            )
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(Problem(path="dataset.json", message=f"invalid: {exc}"))
        return None
    if not isinstance(raw, dict):
        errors.append(Problem(path="dataset.json", message="must be a JSON object"))
        return None
    name = raw.get("name")
    if name is None or not str(name).strip():
        errors.append(Problem(path="dataset.json#name", message="missing"))
    else:
        text = str(name).strip()
        if not is_safe_component(text):
            errors.append(
                Problem(path="dataset.json#name", message=f"invalid dataset name '{text}'")
            )
        elif text != root.name:
            errors.append(
                Problem(
                    path="dataset.json#name",
                    message=f"does not match folder name '{root.name}'",
                )
            )
    if not is_safe_component(root.name):
        errors.append(
            Problem(path="dataset.json#name", message=f"invalid dataset name '{root.name}'")
        )
    schema = raw.get("schema")
    if schema is not None and schema != 1:
        errors.append(
            Problem(path="dataset.json#schema", message=f"unsupported schema {schema!r}")
        )
    patient_col = raw.get("patient_id_column")
    if patient_col is not None and patient_col != "" and not isinstance(patient_col, str):
        errors.append(
            Problem(path="dataset.json#patient_id_column", message="must be a string or null")
        )
    split = raw.get("split")
    if split is not None and not isinstance(split, dict):
        errors.append(
            Problem(path="dataset.json#split", message="must be an object or null")
        )
    elif isinstance(split, dict) and not str(split.get("field") or "").strip():
        errors.append(Problem(path="dataset.json#split.field", message="missing"))
    return raw


def _validate_record_join(
    root: Path,
    csv_rows: list[dict[str, str]],
    errors: list[Problem],
) -> list[str]:
    records_dir = root / "records"
    folder_ids: set[str] = set()
    if records_dir.is_dir():
        for child in records_dir.iterdir():
            if child.name.startswith("."):
                continue
            if child.is_symlink() or not child.is_dir():
                continue
            folder_ids.add(child.name)
            if not is_safe_component(child.name):
                errors.append(
                    Problem(
                        path=f"records/{child.name}",
                        message=f"unsafe record id '{child.name}'",
                    )
                )
    csv_ids = [row.get("record_id", "") for row in csv_rows if not _is_blank(row.get("record_id"))]
    csv_set = set(csv_ids)
    for rid in csv_ids:
        if rid not in folder_ids:
            errors.append(
                Problem(path=f"records/{rid}", message="no records folder for this row")
            )
    for rid in sorted(folder_ids):
        if rid not in csv_set:
            errors.append(Problem(path=f"records/{rid}", message="no records.csv row"))
    return sorted(folder_ids | csv_set)


def _validate_record(
    root: Path,
    record_id: str,
    errors: list[Problem],
    warnings: list[Problem],
    csv_columns: Iterable[str] = (),
) -> set[str]:
    folder = root / "records" / record_id
    npy = folder / UPLOADED_SIGNAL_FILENAME
    label = folder / UPLOADED_LABEL_FILENAME
    rel_npy = f"records/{record_id}/{UPLOADED_SIGNAL_FILENAME}"
    rel_label = f"records/{record_id}/{UPLOADED_LABEL_FILENAME}"
    npy_ok = npy.is_file() and not npy.is_symlink()
    label_ok = label.is_file() and not label.is_symlink()
    if not folder.is_dir():
        return set()
    if not npy_ok:
        errors.append(Problem(path=rel_npy, message="missing"))
    if not label_ok:
        errors.append(Problem(path=rel_label, message="missing"))
        return set()
    try:
        raw = json.loads(label.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(Problem(path=rel_label, message=f"invalid: {exc}"))
        return set()
    if not isinstance(raw, dict):
        errors.append(Problem(path=rel_label, message="must be a JSON object"))
        return set()
    channels = [str(name) for name in (raw.get("channels") or [])]
    n_samples = _as_int(raw.get("n_samples")) or 0
    _labels, label_errors, label_warnings = validate_signal_labels(raw, channels, n_samples)
    for item in label_errors:
        errors.append(
            Problem(path=_label_problem_path(rel_label, item.path), message=item.message)
        )
    for item in label_warnings:
        warnings.append(
            Problem(path=_label_problem_path(rel_label, item.path), message=item.message)
        )
    if npy_ok:
        _validate_signal_array(npy, rel_npy, channels, errors)
    _validate_context_keys(folder, record_id, raw, csv_columns, errors, warnings)
    return _label_field_names(raw)


# Words an uploader may legitimately use as a context heading. They warn; they
# are an error only when the value repeats the record's own diagnosis.
_GENERIC_CONTEXT_WORDS = frozenset({"diagnosis", "diagnoses", "label", "labels"})
# Identifier keys name the record or patient. They are not answers.
_IDENTIFIER_CONTEXT_KEYS = frozenset(
    {"id", "record_id", "recordid", "patient_id", "patientid", "subject_id", "subjectid"}
)


def _context_key_name(raw: str) -> str:
    return "_".join(str(raw).strip().lower().replace("-", " ").split())


def _flatten_label_keys(value: Any, out: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            out.add(_context_key_name(str(key)))
            _flatten_label_keys(item, out)
    elif isinstance(value, list):
        for item in value:
            _flatten_label_keys(item, out)


def _diagnosis_strings(raw: dict[str, Any]) -> list[str]:
    found: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            text = value.strip().lower()
            if len(text) >= 3:
                found.append(text)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(raw.get("diagnoses"))
    return found


def _context_error_keys(raw: dict[str, Any], csv_columns: Iterable[str]) -> set[str]:
    keys = {_context_key_name(key) for key in GROUND_TRUTH_KEYS}
    _flatten_label_keys(raw, keys)
    keys.update(_context_key_name(column) for column in csv_columns)
    keys -= {_context_key_name(key) for key in AGENT_LABEL_KEYS}
    keys -= {_context_key_name(key) for key in PATIENT_CONTEXT_KEYS}
    keys -= _GENERIC_CONTEXT_WORDS
    keys -= _IDENTIFIER_CONTEXT_KEYS
    keys.discard("")
    return keys


def _validate_context_keys(
    folder: Path,
    record_id: str,
    raw: dict[str, Any],
    csv_columns: Iterable[str],
    errors: list[Problem],
    warnings: list[Problem],
) -> None:
    """context.txt must carry patient context, not a key the dataset scores on."""
    path = folder / UPLOADED_CONTEXT_FILENAME
    if not path.is_file() or path.is_symlink():
        return
    rel = f"records/{record_id}/{UPLOADED_CONTEXT_FILENAME}"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    forbidden = _context_error_keys(raw, csv_columns)
    diagnoses = _diagnosis_strings(raw)
    for number, line in enumerate(text.splitlines(), start=1):
        key, sep, value = line.partition(":")
        name = _context_key_name(key)
        if not sep or not name:
            continue
        if name in forbidden:
            errors.append(
                Problem(
                    path=rel,
                    message=(
                        f"line {number}: '{key.strip()}' is an answer or label key; "
                        "context.txt may carry patient context only"
                    ),
                )
            )
        elif name in _GENERIC_CONTEXT_WORDS:
            shown = value.strip().lower()
            if shown and any(item == shown or item in shown for item in diagnoses):
                errors.append(
                    Problem(
                        path=rel,
                        message=(
                            f"line {number}: '{key.strip()}' repeats this record's diagnosis"
                        ),
                    )
                )
            else:
                warnings.append(
                    Problem(
                        path=rel,
                        message=f"line {number}: '{key.strip()}' may read as an answer key",
                    )
                )


def _validate_signal_array(
    npy: Path,
    rel: str,
    channels: list[str],
    errors: list[Problem],
) -> None:
    import numpy as np

    try:
        array = np.load(npy, allow_pickle=False)
    except Exception as exc:
        errors.append(Problem(path=rel, message=f"not a 2-D numeric array: {exc}"))
        return
    if getattr(array, "ndim", 0) != 2:
        errors.append(Problem(path=rel, message="not a 2-D numeric array"))
        return
    if not np.issubdtype(array.dtype, np.number):
        errors.append(Problem(path=rel, message="not a 2-D numeric array"))
        return
    if channels:
        channel_count = len(channels)
        if array.shape[0] != channel_count and array.shape[1] != channel_count:
            errors.append(
                Problem(
                    path=rel,
                    message=(
                        f"channel count {array.shape[0]} != label.json channels {channel_count}"
                    ),
                )
            )


def _validate_manifest_columns(
    manifest: dict[str, Any],
    csv_columns: list[str],
    label_fields: dict[str, set[str]],
    errors: list[Problem],
) -> None:
    patient_col = manifest.get("patient_id_column")
    if isinstance(patient_col, str) and patient_col.strip():
        column = patient_col.strip()
        if column not in csv_columns:
            errors.append(
                Problem(
                    path="dataset.json#patient_id_column",
                    message=f"column '{column}' is missing from records.csv",
                )
            )
    split = manifest.get("split")
    if isinstance(split, dict):
        field = str(split.get("field") or "").strip()
        if field and field not in csv_columns and not _field_in_labels(field, label_fields):
            errors.append(
                Problem(
                    path="dataset.json#split.field",
                    message=(
                        f"'{field}' is absent from records.csv and the label files"
                    ),
                )
            )


def _check_unsafe_tree(root: Path, errors: list[Problem]) -> None:
    if not root.exists():
        errors.append(Problem(path=".", message="dataset folder is missing"))
        return
    for item in _walk_dataset(root):
        if item == root:
            continue
        rel = item.relative_to(root).as_posix()
        if item.is_symlink():
            errors.append(Problem(path=rel, message="symlink is not allowed"))
            continue
        parts = Path(rel).parts
        if any(part in {".."} or part.startswith("/") for part in parts):
            errors.append(Problem(path=rel, message="unsafe path"))


def _walk_dataset(root: Path) -> Iterator[Path]:
    if not root.is_dir():
        return
    for child in sorted(root.rglob("*")):
        yield child


def _read_records_csv(path: Path) -> Iterator[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return
        for row in reader:
            out: dict[str, str] = {}
            for key, value in row.items():
                if key is None or key in _PATH_COLUMNS:
                    continue
                out[str(key)] = "" if value is None else str(value)
            yield out


def _csv_columns(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return []
    return [str(name) for name in header if name and name not in _PATH_COLUMNS]


def _fs_and_channels(label_path: Path) -> tuple[float, tuple[str, ...]]:
    raw = json.loads(label_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{label_path.name} must be a JSON object")
    fs = float(raw["fs"])
    channels = tuple(str(name) for name in raw["channels"])
    return fs, channels


def _n_samples(samples: object, channels: tuple[str, ...]) -> int:
    import numpy as np

    array = np.asarray(samples)
    if getattr(array, "ndim", 0) != 2:
        return int(np.size(array))
    rows, cols = int(array.shape[0]), int(array.shape[1])
    if channels and rows == len(channels):
        return cols
    if channels and cols == len(channels):
        return rows
    return max(rows, cols)


def _is_blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _as_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _label_problem_path(rel_label: str, inner: str) -> str:
    if not inner:
        return rel_label
    return f"{rel_label}#{inner}"


def _label_field_names(raw: dict[str, Any]) -> set[str]:
    names = set(raw)
    ground = raw.get("ground_truth")
    if isinstance(ground, dict):
        names.update(str(key) for key in ground)
    subject = raw.get("subject")
    if isinstance(subject, dict):
        names.update(str(key) for key in subject)
    return names


def _field_in_labels(field: str, label_fields: dict[str, set[str]]) -> bool:
    return any(field in fields for fields in label_fields.values())
