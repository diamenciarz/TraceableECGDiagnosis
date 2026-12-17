"""One-off migration of uploaded dataset patients into ``data/datasets`` (STA-278).

Backup, then plan. ``--apply`` writes dataset folders, validates them, writes
the id map, and only then removes the old patient entries. Stop the app before
applying. A record that fails validation stays in its source folder and is
left out of the dataset when its ``invalid`` entry is accepted. A later run
migrates that record once the label validates, and does not repeat mismatches
already recorded in the map. Original dataset bytes are copied, never edited.
The command does not read or write caches.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import tarfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ecgpipeline.atomic_io import write_path_atomic
from ecgpipeline.canonical_json import canonical_json
from ecgpipeline.content_hash import sha256_text
from ecgpipeline.paths import (
    DATA_ROOT,
    DATASETS_ROOT,
    PROCESSED_ROOT,
    UPLOADED_ROOT,
    repo_relative,
)
from ecgpipeline.signal_ids import is_safe_component
from evaluation.datasets import fill_context_from_row, validate_dataset_dir

DATASET_NAMES: tuple[str, ...] = ("ludb", "ptb_xl", "staff_iii")
OWN_PATIENT_IDS: tuple[str, ...] = ("Test1", "live")
GROUND_TRUTH_LABEL_KEYS: tuple[str, ...] = (
    "diagnoses",
    "events",
    "regions",
    "ground_truth",
    "territories",
)
_PATH_COLUMNS = frozenset({"npy", "path", "signal_path", "file", "filename"})
_RECORD_FILES = ("signal.npy", "label.json", "context.txt")
_SESSION_NAME = "migration-session.json"

NO_BACKUP = (
    "ecgpipeline datasets migrate --apply refuses without a backup made in the same run"
)
NO_DRY_RUN = (
    "ecgpipeline datasets migrate --apply refuses unless a dry run with the same inputs ran"
)
REFUSE_PREFIX = "ecgpipeline datasets migrate --apply refuses"
ALREADY = "Already migrated; nothing to do."
_RESTORE_NEXT = (
    "Stop the app. Do not delete data/datasets. "
    "Restore the source folder from the backup tar {tar}, "
    "then run ecgpipeline datasets migrate --dry-run and "
    "ecgpipeline datasets migrate --apply."
)

# Public dataset manifests. patient_id_column null means one patient per record.
DATASET_MANIFESTS: dict[str, dict[str, Any]] = {
    "ludb": {
        "schema": 1,
        "name": "ludb",
        "title": "LUDB",
        "source_url": "https://physionet.org/content/ludb/1.0.1/",
        "license": "Open Data Commons Attribution License v1.0",
        "version": "1.0.1",
        "patient_id_column": None,
        "split": None,
        "derived_from": None,
    },
    "ptb_xl": {
        "schema": 1,
        "name": "ptb_xl",
        "title": "PTB-XL",
        "source_url": "https://physionet.org/content/ptb-xl/1.0.3/",
        "license": "Creative Commons Attribution 4.0 International",
        "version": "1.0.3",
        "patient_id_column": "patient_id",
        "split": {"field": "strat_fold"},
        "derived_from": None,
    },
    "staff_iii": {
        "schema": 1,
        "name": "staff_iii",
        "title": "STAFF III",
        "source_url": "https://physionet.org/content/staffiii/1.0.0/",
        "license": "Open Data Commons Attribution License v1.0",
        "version": "1.0.0",
        "patient_id_column": "patient_id",
        "split": None,
        "derived_from": None,
    },
}

# Design 5.3. patient_id on the demo record is the demo patient, not the STAFF III id.
DEMO_RECORDS: tuple[dict[str, str], ...] = (
    {
        "record_id": "039c",
        "patient_id": "Demo_patient_A",
        "note": "documents/demo-patient-a-admission.txt",
    },
    {
        "record_id": "077c",
        "patient_id": "Demo_patient_B",
        "note": "documents/demo-patient-b-admission.txt",
    },
    {
        "record_id": "096c",
        "patient_id": "Demo_patient_C",
        "note": "documents/demo-patient-c-admission.txt",
    },
    {
        "record_id": "039b",
        "patient_id": "Demo_patient_D",
        "note": "documents/demo-patient-d-admission.txt",
    },
)


class MigrationRefused(Exception):
    """Apply stopped. Patient entries and source folders were not removed."""


@dataclass
class Move:
    dataset: str
    record_id: str
    source: Path
    row: dict[str, str]
    signal_id: str
    owners: tuple[str, ...]


@dataclass
class DemoMove:
    record_id: str
    patient_id: str
    note: Path
    source: Path
    row: dict[str, str]
    signal_id: str


@dataclass
class LabelEdit:
    signal_id: str
    path: Path
    removals: list[dict[str, Any]]


@dataclass
class Plan:
    moves: list[Move] = field(default_factory=list)
    demos: list[DemoMove] = field(default_factory=list)
    mismatches: list[dict[str, str]] = field(default_factory=list)
    missing: list[dict[str, str]] = field(default_factory=list)
    partials: list[Move] = field(default_factory=list)
    label_edits: list[LabelEdit] = field(default_factory=list)
    still_quarantined: list[dict[str, str]] = field(default_factory=list)
    per_dataset: dict[str, dict[str, int]] = field(default_factory=dict)
    source_folders: int = 0

    def has_work(self) -> bool:
        return bool(self.moves or self.demos or self.label_edits)


def migrate(
    *,
    apply: bool,
    accept_mismatch: list[str] | tuple[str, ...] | None = None,
    uploaded_root: Path | None = None,
    processed_root: Path | None = None,
    datasets_root: Path | None = None,
    backup_root: Path | None = None,
    stamp: str | None = None,
) -> dict[str, Any]:
    """Backup first. Dry-run writes only that tar. Apply writes datasets after a matching dry-run.

    ``accept_mismatch`` lists ``dataset:kind:record_id`` entries. Apply requires
    the list to be exactly the mismatches this plan detected.
    """
    uploaded = Path(uploaded_root) if uploaded_root is not None else UPLOADED_ROOT
    processed = Path(processed_root) if processed_root is not None else PROCESSED_ROOT
    datasets = Path(datasets_root) if datasets_root is not None else DATASETS_ROOT
    backups = Path(backup_root) if backup_root is not None else DATA_ROOT / "backups"
    token = stamp or _stamp()
    fingerprint = _fingerprint(uploaded, processed)
    backup = write_backup(uploaded, processed, backups, token)
    if apply and (not backup.is_file() or backup.stat().st_size <= 0):
        raise MigrationRefused(NO_BACKUP)

    plan = build_plan(uploaded, processed, datasets)
    if not apply:
        _append_session(backup, {"fingerprint": fingerprint, "created_at": _now()})
        report = _report(
            action="dry-run",
            plan=plan,
            backup=backup,
            signal_ids={},
            patients={},
        )
        return report

    if plan.has_work():
        prior = _find_dry_run(backups, fingerprint, exclude=backup)
        if prior is None:
            raise MigrationRefused(NO_DRY_RUN)
        accepted = [str(item).strip() for item in (accept_mismatch or []) if str(item).strip()]
        _require_exact_accept(plan.mismatches, accepted)

    partial_removed = _finish_published_partials(plan, datasets)
    if not plan.has_work():
        if not partial_removed:
            return _report(
                action="noop",
                plan=plan,
                backup=backup,
                signal_ids={},
                patients={},
                text_prefix=ALREADY,
            )
        return _report(
            action="apply",
            plan=plan,
            backup=backup,
            signal_ids={},
            patients={},
            removed_dirs=partial_removed,
            text_prefix="Finished source removal for published records.",
        )

    staging = datasets / f".migration-{token}"
    published: list[str] = []
    map_path: Path | None = None
    try:
        published = _install_datasets(plan, datasets, staging)
        map_path, signal_ids, patients = _write_migration_map(datasets, token, plan, backup)
    except Exception as exc:
        if map_path is None and published:
            stuck = _rollback_published(datasets, staging, published)
            if stuck:
                raise MigrationRefused(
                    "publish failed and rollback left datasets in place: "
                    + ", ".join(stuck)
                    + ". Stop the app and move those folders aside before retrying."
                ) from exc
        if isinstance(exc, MigrationRefused):
            raise
        raise MigrationRefused(f"publish failed and was rolled back: {exc}") from exc
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        try:
            datasets.rmdir()
        except OSError:
            pass

    try:
        _apply_label_edits(plan)
        removed_dirs, removed_docs = _remove_sources(
            uploaded, plan, map_path=map_path, datasets=datasets,
        )
    except MigrationRefused:
        raise
    except OSError as exc:
        raise MigrationRefused(_resume_text(
            map_path=map_path,
            removed=[],
            failed=Path("label edit"),
            error=exc,
            plan=plan,
            datasets=datasets,
        )) from exc
    if map_path is None:
        raise MigrationRefused("map was not written; nothing was removed")
    report = _report(
        action="apply",
        plan=plan,
        backup=backup,
        signal_ids=signal_ids,
        patients=patients,
        map_path=map_path,
        removed_dirs=partial_removed + removed_dirs,
        removed_docs=removed_docs,
    )
    return report


def write_backup(uploaded: Path, processed: Path, backups: Path, stamp: str) -> Path:
    """Tar patients, the three index.csv files, dataset folders, Test1, live, and documents."""
    dest = backups / f"datasets-migration-{stamp}.tar"
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _write(tmp: Path) -> None:
        with tarfile.open(tmp, "w") as tar:
            registry = uploaded / "patients.json"
            if registry.is_file():
                tar.add(registry, arcname="patients.json", recursive=False)
            for name in DATASET_NAMES:
                index = processed / name / "index.csv"
                if index.is_file():
                    tar.add(index, arcname=f"index/{name}/index.csv", recursive=False)
            for name in (*DATASET_NAMES, *OWN_PATIENT_IDS, "documents"):
                folder = uploaded / name
                if folder.exists() and not folder.is_symlink():
                    tar.add(folder, arcname=f"uploaded/{name}", recursive=True)

    write_path_atomic(dest, _write)
    return dest


def build_plan(uploaded: Path, processed: Path, datasets: Path | None = None) -> Plan:
    datasets = Path(datasets) if datasets is not None else DATASETS_ROOT
    settled = _settled_tokens(datasets)
    registry = _load_registry(uploaded)
    owners = _owners(registry)
    plan = Plan()
    demo_by_record = {item["record_id"]: item for item in DEMO_RECORDS}
    seen_dirs: set[Path] = set()

    for name in DATASET_NAMES:
        index_path = processed / name / "index.csv"
        rows, columns, index_mismatches, raw_rows = _read_index(name, index_path)
        for item in index_mismatches:
            _add_mismatch(plan, datasets, settled, item)
        by_id = {row["record_id"]: row for row in rows}
        folder_root = uploaded / name
        folders = _record_folders(folder_root)
        plan.source_folders += len(folders)
        folder_names = {path.name for path in folders}
        stats = {
            "folders": len(folders),
            "index_rows": raw_rows,
            "moved": 0,
            "rows_without_folder": 0,
            "folders_without_row": 0,
            "invalid": 0,
        }
        # Once the folders are gone, leftover index rows are the previous migration,
        # not a new mismatch. A row without a folder counts only while other folders exist.
        if folders:
            for row in rows:
                record_id = row["record_id"]
                if record_id not in folder_names:
                    if _migrated_record(datasets, name, record_id):
                        continue
                    stats["rows_without_folder"] += 1
                    _add_mismatch(plan, datasets, settled, {
                        "dataset": name,
                        "record_id": record_id,
                        "kind": "missing_folder",
                        "message": f"{name} index.csv row {record_id} has no folder",
                    })
        for folder in folders:
            if folder.name not in by_id:
                stats["folders_without_row"] += 1
                _add_mismatch(plan, datasets, settled, {
                    "dataset": name,
                    "record_id": folder.name,
                    "kind": "folder_without_row",
                    "message": f"{name} folder {folder.name} has no index.csv row",
                })
        folders_by_name = {folder.name: folder for folder in folders}
        for row in rows:
            record_id = row["record_id"]
            folder = folders_by_name.get(record_id)
            if folder is None:
                continue
            signal_id = f"uploaded:{name}/{record_id}"
            reason = _missing_reason(folder)
            if reason:
                if _migrated_record(datasets, name, record_id):
                    plan.partials.append(Move(
                        dataset=name,
                        record_id=record_id,
                        source=folder,
                        row=row,
                        signal_id=signal_id,
                        owners=(),
                    ))
                    seen_dirs.add(folder.resolve())
                else:
                    plan.missing.append({
                        "signal_id": signal_id,
                        "dataset": name,
                        "record_id": record_id,
                        "reason": reason,
                    })
                continue
            if not is_safe_component(record_id):
                _add_mismatch(plan, datasets, settled, {
                    "dataset": name,
                    "record_id": record_id,
                    "kind": "unsafe_record_id",
                    "message": f"{name} record id {record_id!r} is not a safe file name",
                })
                continue
            problems = _invalid_record_problems(folder, record_id)
            if problems:
                stats["invalid"] += 1
                item = {
                    "dataset": name,
                    "record_id": record_id,
                    "kind": "invalid",
                    "message": "; ".join(problems),
                }
                if _token_of(item) in settled:
                    plan.still_quarantined.append(item)
                else:
                    _add_mismatch(plan, datasets, settled, item)
                continue
            owner_ids = tuple(owners.get(signal_id, ()))
            plan.moves.append(Move(
                dataset=name,
                record_id=record_id,
                source=folder,
                row=row,
                signal_id=signal_id,
                owners=owner_ids,
            ))
            seen_dirs.add(folder.resolve())
            stats["moved"] += 1
            spec = demo_by_record.get(record_id) if name == "staff_iii" else None
            if spec is not None:
                note = uploaded / spec["note"]
                if _migrated_record(datasets, "demo", record_id):
                    pass
                elif not note.is_file():
                    _add_mismatch(plan, datasets, settled, {
                        "dataset": "demo",
                        "record_id": record_id,
                        "kind": "missing_admission_note",
                        "message": f"demo admission note missing for {record_id}: {spec['note']}",
                    })
                else:
                    plan.demos.append(DemoMove(
                        record_id=record_id,
                        patient_id=spec["patient_id"],
                        note=note,
                        source=folder,
                        row=row,
                        signal_id=signal_id,
                    ))
        referenced = _referenced_signals(registry, name)
        for signal_id, patient_id in referenced:
            record_id = signal_id.split("/", 1)[1]
            folder = folder_root / record_id
            if folder.resolve() in seen_dirs:
                continue
            if any(item["signal_id"] == signal_id for item in plan.missing):
                continue
            if not (folder / "signal.npy").is_file() or not (folder / "label.json").is_file():
                plan.missing.append({
                    "signal_id": signal_id,
                    "dataset": name,
                    "record_id": record_id,
                    "patient_id": patient_id,
                    "reason": _missing_reason(folder) or "signal.npy or label.json is missing",
                })
        plan.per_dataset[name] = stats

    for patient in registry.get("patients") or []:
        if not isinstance(patient, dict):
            continue
        patient_id = str(patient.get("id") or "")
        if patient_id not in OWN_PATIENT_IDS:
            continue
        for signal_id in patient.get("signal_ids") or []:
            text = str(signal_id)
            if not text.startswith("uploaded:"):
                continue
            group, _, record_id = text.partition(":")[2].partition("/")
            label_path = uploaded / group / record_id / "label.json"
            if not label_path.is_file():
                continue
            try:
                raw = json.loads(label_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            removals = [
                {"signal_id": text, "key": key, "value": raw[key]}
                for key in GROUND_TRUTH_LABEL_KEYS
                if key in raw
            ]
            if removals:
                plan.label_edits.append(LabelEdit(signal_id=text, path=label_path, removals=removals))
    return plan


def _latest_map(datasets_root: Path) -> dict[str, Any]:
    if not datasets_root.is_dir():
        return {}
    files = sorted(path for path in datasets_root.glob("migration-*.json") if path.is_file())
    if not files:
        return {}
    try:
        raw = json.loads(files[-1].read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _write_datasets(plan: Plan, staging: Path, *, only: set[str] | None = None) -> list[str]:
    written: list[str] = []
    by_dataset: dict[str, list[Move]] = {name: [] for name in DATASET_NAMES}
    for move in plan.moves:
        by_dataset.setdefault(move.dataset, []).append(move)
    for name in DATASET_NAMES:
        if only is not None and name not in only:
            continue
        moves = by_dataset.get(name) or []
        if not moves:
            continue
        root = staging / name
        manifest = DATASET_MANIFESTS[name]
        columns = _columns_for(moves)
        _write_json(root / "dataset.json", manifest)
        _write_csv(root / "records.csv", columns, [move.row for move in moves])
        for move in moves:
            _copy_record(move.source, root / "records" / move.record_id)
            fill_context_from_row(root / "records" / move.record_id, move.row)
        written.append(name)
    if plan.demos and (only is None or "demo" in only):
        root = staging / "demo"
        demo_order = {item["record_id"]: index for index, item in enumerate(DEMO_RECORDS)}
        demos = sorted(plan.demos, key=lambda item: demo_order.get(item.record_id, len(demo_order)))
        manifest = {
            "schema": 1,
            "name": "demo",
            "title": "Demo scenarios",
            "source_url": None,
            "license": None,
            "version": None,
            "patient_id_column": "patient_id",
            "split": None,
            "derived_from": ["staff_iii"],
        }
        staff_columns = _metadata_columns(demos[0].row)
        columns = ["record_id", "patient_id", "source_dataset", "source_record", *staff_columns]
        rows = []
        for demo in demos:
            row = {
                "record_id": demo.record_id,
                "patient_id": demo.patient_id,
                "source_dataset": "staff_iii",
                "source_record": demo.record_id,
            }
            for column in staff_columns:
                row[column] = demo.row.get(column, "")
            rows.append(row)
            dest = root / "records" / demo.record_id
            _copy_bytes(demo.source / "signal.npy", dest / "signal.npy")
            _copy_bytes(demo.source / "label.json", dest / "label.json")
            _write_lf(dest / "context.txt", _demo_context(demo))
        _write_json(root / "dataset.json", manifest)
        _write_csv(root / "records.csv", columns, rows)
        written.append("demo")
    return written


def _demo_context(demo: DemoMove) -> str:
    source_path = demo.source / "context.txt"
    source = source_path.read_text(encoding="utf-8") if source_path.is_file() else ""
    note = demo.note.read_text(encoding="utf-8")
    if "\r" in source or "\r" in note:
        source = source.replace("\r\n", "\n").replace("\r", "\n")
        note = note.replace("\r\n", "\n").replace("\r", "\n")
    if source:
        if source.endswith("\n"):
            return source + "\n" + note
        return source + "\n\n" + note
    return note if note.endswith("\n") else note + "\n"


def _validate_written(staging: Path, names: list[str]) -> list[str]:
    problems: list[str] = []
    for name in names:
        errors, _warnings = validate_dataset_dir(staging / name)
        for item in errors:
            problems.append(f"{name}/{item.path}: {item.message}")
    return problems


def _publish(staging: Path, datasets: Path, names: list[str]) -> list[str]:
    datasets.mkdir(parents=True, exist_ok=True)
    published: list[str] = []
    try:
        for name in names:
            dest = datasets / name
            if dest.exists():
                raise MigrationRefused(
                    f"dataset {name} already exists; nothing was removed"
                )
            os.rename(staging / name, dest)
            published.append(name)
    except Exception as exc:
        stuck = _rollback_published(datasets, staging, published)
        if stuck:
            raise MigrationRefused(
                "publish failed and rollback left datasets in place: "
                + ", ".join(stuck)
                + ". Stop the app and move those folders aside before retrying."
            ) from exc
        if isinstance(exc, MigrationRefused):
            raise
        raise MigrationRefused(f"publish failed and was rolled back: {exc}") from exc
    return published


def _rollback_published(datasets: Path, staging: Path, names: list[str]) -> list[str]:
    stuck: list[str] = []
    staging.mkdir(parents=True, exist_ok=True)
    for name in reversed(names):
        src = datasets / name
        if not src.exists():
            continue
        try:
            os.rename(src, staging / name)
        except OSError as exc:
            stuck.append(f"{name} ({exc})")
    return stuck


def _install_datasets(plan: Plan, datasets: Path, staging: Path) -> list[str]:
    """Publish new datasets. Append into a dataset that is already there."""
    fresh: list[str] = []
    by_dataset: dict[str, list[Move]] = {name: [] for name in DATASET_NAMES}
    for move in plan.moves:
        by_dataset.setdefault(move.dataset, []).append(move)
    for name in DATASET_NAMES:
        moves = by_dataset.get(name) or []
        if not moves:
            continue
        dest = datasets / name
        if dest.exists():
            _merge_moves(dest, moves)
        else:
            fresh.append(name)
    if plan.demos:
        dest = datasets / "demo"
        if dest.exists():
            _merge_demos(dest, plan.demos)
        else:
            fresh.append("demo")
    if not fresh:
        return []
    written = _write_datasets(plan, staging, only=set(fresh))
    problems = _validate_written(staging, written)
    if problems:
        raise MigrationRefused(
            "validation failed; nothing was removed: " + "; ".join(problems)
        )
    return _publish(staging, datasets, written)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_file_key(dataset: str, record_id: str, name: str) -> str:
    return f"{dataset}/{record_id}/{name}"


def _merged_record_files(previous: dict[str, Any], datasets: Path, plan: Plan) -> dict[str, str]:
    merged: dict[str, str] = {}
    prior = previous.get("record_files")
    if isinstance(prior, dict):
        merged.update({str(key): str(value) for key, value in prior.items()})
    pairs = [(move.dataset, move.record_id) for move in plan.moves]
    pairs.extend(("demo", demo.record_id) for demo in plan.demos)
    for dataset, record_id in pairs:
        folder = datasets / dataset / "records" / record_id
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir(), key=lambda item: item.name):
            if not path.is_file() or path.is_symlink():
                continue
            merged[_record_file_key(dataset, record_id, path.name)] = _sha256_file(path)
    return merged


@dataclass(frozen=True)
class _CopyCheck:
    covered: bool
    side: str
    name: str = ""
    published_issue: str = ""


def _backup_tar_text(datasets: Path) -> str:
    raw = _latest_map(datasets)
    backup = raw.get("backup") if isinstance(raw, dict) else None
    text = str(backup or "").strip()
    return text if text else "the backup tar named in the map"


def _differ_message(
    *,
    dataset: str,
    record_id: str,
    side: str,
    datasets: Path,
    name: str = "",
    published_issue: str = "",
) -> str:
    tar = _backup_tar_text(datasets)
    named = f" ({name})" if name else ""
    if side == "published":
        which = f"{dataset}/{record_id}: published differs from the map{named}."
        file_label = name if name else "that differs"
        record_path = f"data/datasets/{dataset}/records/{record_id}/"
        if published_issue == "extra":
            restore = (
                "Stop the app. Do not delete data/datasets. "
                f"Remove the extra published file {file_label} from {record_path}, "
                "then run ecgpipeline datasets migrate --dry-run and "
                "ecgpipeline datasets migrate --apply."
            )
        else:
            restore = (
                "Stop the app. Do not delete data/datasets. "
                f"Restore the published file {file_label} from the backup tar {tar}, not the source folder, "
                "then run ecgpipeline datasets migrate --dry-run and "
                "ecgpipeline datasets migrate --apply."
            )
    else:
        which = f"{dataset}/{record_id}: source differs from the published copy{named}."
        restore = _RESTORE_NEXT.format(tar=tar)
    return f"{which} {restore}"


def _latest_map_path(datasets: Path) -> Path | None:
    if not datasets.is_dir():
        return None
    files = sorted(path for path in datasets.glob("migration-*.json") if path.is_file())
    return files[-1] if files else None


def _published_copy_check(
    datasets: Path,
    dataset: str,
    record_id: str,
    source: Path,
    record: Path,
) -> _CopyCheck:
    """Published files must match the map. Every leftover source file must match them."""
    if not record.is_dir():
        return _CopyCheck(False, "published")
    if not source.is_dir():
        return _CopyCheck(False, "source")
    source_entries = list(source.iterdir())
    nested = sorted(path.name for path in source_entries if path.is_symlink() or path.is_dir())
    if nested:
        return _CopyCheck(False, "source", nested[0])
    source_files = [path for path in source_entries if path.is_file()]
    dest_files = {
        path.name: path
        for path in record.iterdir()
        if path.is_file() and not path.is_symlink()
    }
    raw = _latest_map(datasets).get("record_files")
    if not isinstance(raw, dict):
        return _CopyCheck(False, "published")
    prefix = f"{dataset}/{record_id}/"
    expected = {
        str(key)[len(prefix):]: str(value)
        for key, value in raw.items()
        if str(key).startswith(prefix)
    }
    if not expected or set(expected) != set(dest_files):
        extra = sorted(set(dest_files) - set(expected))
        missing = sorted(set(expected) - set(dest_files))
        if extra:
            return _CopyCheck(False, "published", extra[0], published_issue="extra")
        if missing:
            return _CopyCheck(False, "published", missing[0], published_issue="missing")
        return _CopyCheck(False, "published", "")
    for name in sorted(expected):
        if _sha256_file(dest_files[name]) != expected[name]:
            return _CopyCheck(False, "published", name, published_issue="hash")
    source_names = {path.name for path in source_files}
    extra_source = sorted(source_names - set(expected))
    if extra_source:
        return _CopyCheck(False, "source", extra_source[0])
    for path in sorted(source_files, key=lambda item: item.name):
        if path.read_bytes() != dest_files[path.name].read_bytes():
            return _CopyCheck(False, "source", path.name)
    return _CopyCheck(True, "")


def _finish_published_partials(plan: Plan, datasets: Path) -> list[str]:
    """Delete leftover source files that match an already published record.

    A leftover that does not match refuses. Nothing is removed in that case.
    """
    for move in plan.partials:
        record = datasets / move.dataset / "records" / move.record_id
        check = _published_copy_check(
            datasets, move.dataset, move.record_id, move.source, record,
        )
        if not check.covered:
            raise MigrationRefused(_differ_message(
                dataset=move.dataset,
                record_id=move.record_id,
                side=check.side,
                datasets=datasets,
                name=check.name,
                published_issue=check.published_issue,
            ))
    removed: list[str] = []
    parents: set[Path] = set()
    for move in plan.partials:
        source = move.source
        if not source.is_dir():
            continue
        parents.add(source.parent)
        try:
            shutil.rmtree(source)
        except OSError as exc:
            map_path = _latest_map_path(datasets)
            if map_path is None:
                raise MigrationRefused(
                    f"{source} is still locked ({exc}). Stop the app and run the apply again."
                ) from exc
            raise MigrationRefused(_resume_text(
                map_path=map_path,
                removed=removed,
                failed=source,
                error=exc,
                plan=plan,
                datasets=datasets,
            )) from exc
        removed.append(str(source))
    for parent in parents:
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    return removed


def _record_matches(source: Path, dest: Path, *, context: bool) -> bool:
    for name in ("signal.npy", "label.json"):
        src = source / name
        dst = dest / name
        if not src.is_file() or not dst.is_file() or src.read_bytes() != dst.read_bytes():
            return False
    if not context:
        return True
    src_ctx = source / "context.txt"
    dst_ctx = dest / "context.txt"
    if src_ctx.is_file() != dst_ctx.is_file():
        return False
    return not src_ctx.is_file() or src_ctx.read_bytes() == dst_ctx.read_bytes()


def _merge_moves(dest: Path, moves: list[Move]) -> None:
    pending = [move for move in moves if not _already_copied(dest, move)]
    if not pending:
        return
    _append_records(dest, [(move.source, move.record_id, move.row, True) for move in pending])


def _already_copied(dest: Path, move: Move) -> bool:
    record = dest / "records" / move.record_id
    if not record.exists():
        return False
    if _record_matches(move.source, record, context=True):
        return True
    check = _published_copy_check(dest.parent, dest.name, move.record_id, move.source, record)
    if check.covered:
        return True
    raise MigrationRefused(_differ_message(
        dataset=dest.name,
        record_id=move.record_id,
        side=check.side,
        datasets=dest.parent,
        name=check.name,
        published_issue=check.published_issue,
    ))


def _merge_demos(dest: Path, demos: list[DemoMove]) -> None:
    pending: list[tuple[Path, str, dict[str, str], bool]] = []
    order = {item["record_id"]: index for index, item in enumerate(DEMO_RECORDS)}
    demos = sorted(demos, key=lambda item: order.get(item.record_id, len(order)))
    columns_ready = False
    rows: list[dict[str, str]] = []
    for demo in demos:
        record = dest / "records" / demo.record_id
        if record.exists():
            if _record_matches(demo.source, record, context=False):
                continue
            raise MigrationRefused(
                f"demo/{demo.record_id} already exists and bytes differ; "
                "nothing further was removed. Stop the app."
            )
        if not columns_ready:
            staff_columns = _metadata_columns(demo.row)
            columns_ready = True
        row = {
            "record_id": demo.record_id,
            "patient_id": demo.patient_id,
            "source_dataset": "staff_iii",
            "source_record": demo.record_id,
        }
        for column in _metadata_columns(demo.row):
            row[column] = demo.row.get(column, "")
        rows.append(row)
        pending.append((demo.source, demo.record_id, row, False))
    if not pending:
        return
    _append_records(dest, pending, demo_context=demos)


def _append_records(
    dest: Path,
    pending: list[tuple[Path, str, dict[str, str], bool]],
    demo_context: list[DemoMove] | None = None,
) -> None:
    csv_path = dest / "records.csv"
    previous = csv_path.read_bytes() if csv_path.is_file() else None
    columns, rows = _read_csv_rows(csv_path)
    created: list[Path] = []
    contexts = {item.record_id: item for item in demo_context or []}
    try:
        for source, record_id, row, copy_context in pending:
            target = dest / "records" / record_id
            if copy_context:
                _copy_record(source, target)
                fill_context_from_row(target, row)
            else:
                _copy_bytes(source / "signal.npy", target / "signal.npy")
                _copy_bytes(source / "label.json", target / "label.json")
                demo = contexts[record_id]
                _write_lf(target / "context.txt", _demo_context(demo))
            created.append(target)
            for key in row:
                if key in _PATH_COLUMNS or key in columns:
                    continue
                columns.append(key)
            rows.append(row)
        if "record_id" in columns:
            columns.remove("record_id")
            columns.insert(0, "record_id")
        _write_csv(csv_path, columns or ["record_id"], rows)
        errors, _warnings = validate_dataset_dir(dest)
        if errors:
            raise MigrationRefused(
                "validation failed; the new records were removed: "
                + "; ".join(f"{item.path}: {item.message}" for item in errors)
            )
    except Exception:
        for folder in created:
            shutil.rmtree(folder, ignore_errors=True)
        if previous is None:
            csv_path.unlink(missing_ok=True)
        else:
            snapshot = previous

            def restore(tmp: Path) -> None:
                tmp.write_bytes(snapshot)

            write_path_atomic(csv_path, restore)
        raise


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        return [], []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = [str(name) for name in (reader.fieldnames or []) if name]
        rows = []
        for raw in reader:
            rows.append({
                column: "" if raw.get(column) is None else str(raw.get(column))
                for column in columns
            })
    return columns, rows


def _apply_label_edits(plan: Plan) -> None:
    for edit in plan.label_edits:
        raw = json.loads(edit.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            continue
        for item in edit.removals:
            raw.pop(item["key"], None)
        _write_lf(edit.path, json.dumps(raw, indent=2, ensure_ascii=False) + "\n")


def _remove_sources(
    uploaded: Path,
    plan: Plan,
    *,
    map_path: Path,
    datasets: Path,
) -> tuple[list[str], list[str]]:
    registry = _load_registry(uploaded)
    moved_ids = {move.signal_id for move in plan.moves}
    demo_patients = {demo.patient_id for demo in plan.demos}
    demo_signal_ids = {demo.signal_id for demo in plan.demos}
    removed_docs: list[str] = []
    kept: list[dict[str, Any]] = []
    for patient in registry.get("patients") or []:
        if not isinstance(patient, dict):
            kept.append(patient)
            continue
        patient_id = str(patient.get("id") or "")
        signal_ids = [str(item) for item in (patient.get("signal_ids") or [])]
        remaining = [item for item in signal_ids if item not in moved_ids]
        drop_patient = False
        if patient_id in demo_patients and set(signal_ids) <= demo_signal_ids | moved_ids:
            if all(item in moved_ids for item in signal_ids):
                drop_patient = True
                for doc in patient.get("documents") or []:
                    if isinstance(doc, dict):
                        for key in ("link", "text_link"):
                            rel = str(doc.get(key) or "")
                            if rel and rel not in removed_docs:
                                removed_docs.append(rel)
        elif patient_id in DATASET_NAMES and not remaining and not (patient.get("documents") or []):
            drop_patient = True
        if drop_patient:
            continue
        patient["signal_ids"] = remaining
        kept.append(patient)
    registry["patients"] = kept
    _write_json(uploaded / "patients.json", {
        "schema_version": registry.get("schema_version", 1),
        "patients": kept,
    })
    removed_dirs: list[str] = []
    for rel in removed_docs:
        path = uploaded / rel
        if path.is_file() and not _still_referenced(kept, rel):
            path.unlink(missing_ok=True)
    seen: set[Path] = set()
    parents: set[Path] = set()
    for move in plan.moves:
        source = move.source
        if source in seen or not source.is_dir():
            continue
        seen.add(source)
        parents.add(source.parent)
        try:
            shutil.rmtree(source)
        except OSError as exc:
            raise MigrationRefused(_resume_text(
                map_path=map_path,
                removed=removed_dirs,
                failed=source,
                error=exc,
                plan=plan,
                datasets=datasets,
            )) from exc
        removed_dirs.append(str(source))
    for parent in parents:
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    return removed_dirs, removed_docs


def _still_referenced(patients: list[dict[str, Any]], rel: str) -> bool:
    for patient in patients:
        for doc in patient.get("documents") or []:
            if not isinstance(doc, dict):
                continue
            if rel in {str(doc.get("link") or ""), str(doc.get("text_link") or "")}:
                return True
    return False


def _id_maps(plan: Plan, datasets: Path) -> tuple[dict[str, str], dict[str, str]]:
    demo_ids = {demo.record_id for demo in plan.demos}
    for spec in DEMO_RECORDS:
        if (datasets / "demo" / "records" / spec["record_id"] / "signal.npy").is_file():
            demo_ids.add(spec["record_id"])
    demo_patients = {
        spec["patient_id"] for spec in DEMO_RECORDS if spec["record_id"] in demo_ids
    }
    signal_ids: dict[str, str] = {}
    for move in plan.moves:
        if move.dataset == "staff_iii" and move.record_id in demo_ids:
            signal_ids[move.signal_id] = f"dataset:demo/{move.record_id}"
        else:
            signal_ids[move.signal_id] = f"dataset:{move.dataset}/{move.record_id}"
    patients: dict[str, str] = {}
    for move in plan.moves:
        for owner in move.owners:
            if owner in demo_patients:
                continue
            if owner not in patients:
                patients[owner] = owner if owner in DATASET_NAMES else f"{move.dataset}:{owner}"
    for patient_id in sorted(demo_patients):
        patients[patient_id] = f"demo:{patient_id}"
    return signal_ids, patients


def _counts(plan: Plan) -> dict[str, int]:
    by = {name: sum(1 for move in plan.moves if move.dataset == name) for name in DATASET_NAMES}
    demo = len(plan.demos)
    return {
        "source_folders": plan.source_folders,
        "dataset_records": sum(by.values()) + demo,
        "ludb": by["ludb"],
        "ptb_xl": by["ptb_xl"],
        "staff_iii": by["staff_iii"],
        "demo": demo,
        "missing": len(plan.missing),
        "mismatches": len(plan.mismatches),
    }


def _report(
    *,
    action: str,
    plan: Plan,
    backup: Path,
    signal_ids: dict[str, str],
    patients: dict[str, str],
    map_path: Path | None = None,
    removed_dirs: list[str] | None = None,
    removed_docs: list[str] | None = None,
    text_prefix: str = "",
) -> dict[str, Any]:
    counts = _counts(plan)
    lines: list[str] = []
    if text_prefix:
        lines.append(text_prefix)
    lines.append(f"backup: {repo_relative(backup)}")
    for name in DATASET_NAMES:
        stats = plan.per_dataset.get(name) or {}
        lines.append(
            f"{name}: folders {stats.get('folders', 0)}, "
            f"index rows {stats.get('index_rows', 0)}, "
            f"moved {stats.get('moved', 0)}, "
            f"rows without a folder {stats.get('rows_without_folder', 0)}, "
            f"folders without a row {stats.get('folders_without_row', 0)}"
        )
    lines.append(
        f"source folders {counts['source_folders']} -> dataset records {counts['dataset_records']} "
        f"(ludb {counts['ludb']}, ptb_xl {counts['ptb_xl']}, "
        f"staff_iii {counts['staff_iii']}, demo {counts['demo']})"
    )
    if plan.mismatches:
        for item in plan.mismatches:
            lines.append(f"mismatch: {item['message']}")
        lines.append(_accept_flags(_mismatch_tokens(plan.mismatches)))
    else:
        lines.append("mismatch: none")
        lines.append("accept: none")
    for item in plan.still_quarantined:
        lines.append(
            f"still quarantined: {item['dataset']}:{item['record_id']}: {item['message']}"
        )
    if plan.missing:
        for item in plan.missing:
            lines.append(
                f"missing: {item['signal_id']} ({item.get('reason') or 'signal.npy or label.json is missing'})"
            )
    else:
        lines.append("missing: none")
    if plan.label_edits:
        lines.append("label keys removed:")
        for edit in plan.label_edits:
            for item in edit.removals:
                rendered = json.dumps(item["value"], ensure_ascii=False)
                lines.append(f"  {edit.signal_id} {item['key']}: {rendered}")
    else:
        lines.append("label keys removed: none")
    if action == "apply":
        lines.append(f"applied: map {repo_relative(map_path) if map_path else ''}")
        folders = [repo_relative(folder) for folder in (removed_dirs or [])]
        if folders:
            for folder in folders:
                lines.append(f"removed: {folder}")
        else:
            lines.append("removed: none")
    elif action == "dry-run":
        for move in plan.partials:
            names = []
            if move.source.is_dir():
                names = sorted(
                    path.name
                    for path in move.source.iterdir()
                    if path.is_file() and not path.is_symlink()
                )
            listed = ", ".join(names) if names else "no files"
            lines.append(f"leftover: {move.signal_id} ({listed})")
        lines.append("dry-run: no dataset files written")
    text = "\n".join(lines) + "\n"
    return {
        "action": action,
        "text": text,
        "backup": repo_relative(backup),
        "counts": counts,
        "mismatches": plan.mismatches,
        "missing": plan.missing,
        "label_removals": [
            item
            for edit in plan.label_edits
            for item in edit.removals
        ],
        "signal_ids": signal_ids,
        "patients": patients,
        "map": repo_relative(map_path) if map_path else "",
        "removed_dirs": removed_dirs or [],
        "removed_docs": removed_docs or [],
        "ok": True,
    }


def _copy_record(source: Path, dest: Path) -> None:
    for name in _RECORD_FILES:
        src = source / name
        if src.is_file() and not src.is_symlink():
            _copy_bytes(src, dest / name)


def _copy_bytes(src: Path, dest: Path) -> None:
    def write_to(tmp: Path) -> None:
        with src.open("rb") as inp, tmp.open("wb") as out:
            shutil.copyfileobj(inp, out, length=1024 * 1024)

    write_path_atomic(dest, write_to)


def _write_lf(path: Path, text: str) -> None:
    """Write UTF-8 with LF line endings, including on Windows."""
    payload = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")

    def write_to(tmp: Path) -> None:
        tmp.write_bytes(payload)

    write_path_atomic(path, write_to)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    _write_lf(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    _write_lf(path, buffer.getvalue())


def _columns_for(moves: list[Move]) -> list[str]:
    columns: list[str] = []
    for move in moves:
        for key in move.row:
            if key in _PATH_COLUMNS or key in columns:
                continue
            columns.append(key)
    if "record_id" in columns:
        columns.remove("record_id")
        columns.insert(0, "record_id")
    return columns or ["record_id"]


def _metadata_columns(row: dict[str, str]) -> list[str]:
    skip = {"record_id", "patient_id", *_PATH_COLUMNS}
    return [key for key in row if key not in skip]


def _token_of(item: dict[str, str]) -> str:
    return f"{item['dataset']}:{item['kind']}:{item['record_id']}"


def _settled_tokens(datasets: Path) -> set[str]:
    raw = _latest_map(datasets)
    tokens: set[str] = set()
    for key in ("mismatches", "invalid"):
        for item in raw.get(key) or []:
            if isinstance(item, dict) and item.get("dataset") and item.get("kind"):
                tokens.add(_token_of(item))
    return tokens


def _migrated_record(datasets: Path, dataset: str, record_id: str) -> bool:
    return (datasets / dataset / "records" / record_id / "signal.npy").is_file()


def _add_mismatch(
    plan: Plan,
    datasets: Path,
    settled: set[str],
    item: dict[str, str],
) -> None:
    if _token_of(item) in settled:
        return
    if item.get("kind") in {"missing_folder", "duplicate"} and _migrated_record(
        datasets, item["dataset"], item["record_id"],
    ):
        return
    plan.mismatches.append(item)


def _open_accept_flags(plan: Plan, datasets: Path) -> str:
    """Flags still required on the next run. Map entries are already settled."""
    settled = _settled_tokens(datasets)
    pending = [token for token in _mismatch_tokens(plan.mismatches) if token not in settled]
    return _accept_flags(pending)


def _resume_text(
    *,
    map_path: Path,
    removed: list[str],
    failed: Path,
    error: BaseException,
    plan: Plan,
    datasets: Path,
) -> str:
    command = "ecgpipeline datasets migrate --apply"
    accept_flags = _open_accept_flags(plan, datasets)
    if accept_flags:
        command = f"{command} {accept_flags}"
    removed_text = ", ".join(removed) if removed else "none"
    return "\n".join([
        "ecgpipeline datasets migrate --apply stopped after publishing.",
        "Stop the app before resuming.",
        f"map: {repo_relative(map_path)}",
        f"removed: {removed_text}",
        f"still on disk: {failed} ({error})",
        "Resume with:",
        "  ecgpipeline datasets migrate --dry-run",
        f"  {command}",
    ])


def _write_migration_map(
    datasets: Path,
    token: str,
    plan: Plan,
    backup: Path,
) -> tuple[Path, dict[str, str], dict[str, str]]:
    previous = _latest_map(datasets)
    signal_ids, patients = _id_maps(plan, datasets)
    merged_signals = dict(previous.get("signal_ids") or {})
    if not isinstance(previous.get("signal_ids"), dict):
        merged_signals = {}
    merged_signals.update(signal_ids)
    merged_patients = dict(previous.get("patients") or {})
    if not isinstance(previous.get("patients"), dict):
        merged_patients = {}
    merged_patients.update(patients)
    migrated = {(move.dataset, move.record_id) for move in plan.moves}
    migrated.update(("demo", demo.record_id) for demo in plan.demos)

    def _still(item: object) -> bool:
        if not isinstance(item, dict) or not item.get("kind"):
            return False
        if item.get("kind") == "invalid" and (str(item.get("dataset")), str(item.get("record_id"))) in migrated:
            return False
        return True

    mismatches: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in list(previous.get("mismatches") or []) + list(previous.get("invalid") or []):
        if not _still(item):
            continue
        token_text = _token_of(item)
        if token_text in seen:
            continue
        mismatches.append(item)
        seen.add(token_text)
    for item in plan.mismatches:
        token_text = _token_of(item)
        if token_text in seen:
            continue
        mismatches.append(item)
        seen.add(token_text)
    for item in plan.still_quarantined:
        token_text = _token_of(item)
        if token_text in seen:
            continue
        mismatches.append(item)
        seen.add(token_text)
    payload = {
        "signal_ids": merged_signals,
        "patients": merged_patients,
        "counts": _counts(plan),
        "missing": [item["signal_id"] for item in plan.missing],
        "mismatches": mismatches,
        "invalid": [item for item in mismatches if item.get("kind") == "invalid"],
        "backup": repo_relative(backup),
        "record_files": _merged_record_files(previous, datasets, plan),
    }
    map_path = datasets / f"migration-{token}.json"
    _write_lf(map_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return map_path, merged_signals, merged_patients


def _mismatch_tokens(mismatches: list[dict[str, str]]) -> list[str]:
    tokens: list[str] = []
    for item in mismatches:
        token = f"{item['dataset']}:{item['kind']}:{item['record_id']}"
        if token not in tokens:
            tokens.append(token)
    return tokens


def _accept_flags(tokens: list[str]) -> str:
    return " ".join(f"--accept-mismatch {token}" for token in tokens)


def _require_exact_accept(mismatches: list[dict[str, str]], accepted: list[str]) -> None:
    """Apply proceeds only when the listed entries are exactly the detected ones."""
    tokens = _mismatch_tokens(mismatches)
    listed: list[str] = []
    for item in accepted:
        if item not in listed:
            listed.append(item)
    detected = set(tokens)
    missing = [token for token in tokens if token not in set(listed)]
    stale = [token for token in listed if token not in detected]
    if not missing and not stale:
        for item in mismatches:
            item["accepted"] = f"{item['dataset']}:{item['kind']}:{item['record_id']}"
        return
    lines = [REFUSE_PREFIX]
    if missing:
        lines.append("mismatch not accepted: " + ", ".join(missing))
    if stale:
        lines.append("listed mismatch no longer occurs: " + ", ".join(stale))
    lines.append(_accept_flags(tokens) if tokens else "accept: none")
    raise MigrationRefused("\n".join(lines))


def _invalid_record_problems(folder: Path, record_id: str) -> list[str]:
    """Messages ``validate_dataset_dir`` would report for this record. Read-only."""
    from ecgpipeline.signal_labels import validate_signal_labels

    label = folder / "label.json"
    rel_label = f"records/{record_id}/label.json"
    try:
        raw = json.loads(label.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"{rel_label}: invalid: {exc}"]
    if not isinstance(raw, dict):
        return [f"{rel_label}: must be a JSON object"]
    channels = [str(name) for name in (raw.get("channels") or [])]
    n_samples_raw = raw.get("n_samples")
    try:
        n_samples = (
            int(n_samples_raw)
            if n_samples_raw is not None and not isinstance(n_samples_raw, bool)
            else 0
        )
    except (TypeError, ValueError):
        n_samples = 0
    _labels, errors, _warnings = validate_signal_labels(raw, channels, n_samples)
    problems = []
    for item in errors:
        path = rel_label if not item.path else f"{rel_label}#{item.path}"
        problems.append(f"{path}: {item.message}")
    npy = folder / "signal.npy"
    if npy.is_file() and not npy.is_symlink():
        problems.extend(_signal_array_problems(npy, record_id, channels))
    return problems


def _signal_array_problems(npy: Path, record_id: str, channels: list[str]) -> list[str]:
    import numpy as np

    rel = f"records/{record_id}/signal.npy"
    try:
        array = np.load(npy, mmap_mode="r", allow_pickle=False)
    except Exception as exc:
        return [f"{rel}: not a 2-D numeric array: {exc}"]
    if getattr(array, "ndim", 0) != 2:
        return [f"{rel}: not a 2-D numeric array"]
    if not np.issubdtype(array.dtype, np.number):
        return [f"{rel}: not a 2-D numeric array"]
    if channels:
        channel_count = len(channels)
        if array.shape[0] != channel_count and array.shape[1] != channel_count:
            return [
                f"{rel}: channel count {array.shape[0]} != label.json channels {channel_count}"
            ]
    return []


def _read_index(
    dataset: str, path: Path,
) -> tuple[list[dict[str, str]], list[str], list[dict[str, str]], int]:
    mismatches: list[dict[str, str]] = []
    if not path.is_file():
        mismatches.append({
            "dataset": dataset,
            "record_id": "",
            "kind": "missing_index",
            "message": f"{dataset} index.csv is missing",
        })
        return [], [], mismatches, 0
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    raw_rows = 0
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = [str(name) for name in (reader.fieldnames or []) if name]
        for raw in reader:
            row = {
                str(key): "" if value is None else str(value)
                for key, value in raw.items()
                if key is not None
            }
            record_id = row.get("record_id", "").strip()
            if not record_id:
                continue
            raw_rows += 1
            row["record_id"] = record_id
            if record_id in seen:
                mismatches.append({
                    "dataset": dataset,
                    "record_id": record_id,
                    "kind": "duplicate",
                    "message": f"{dataset} index.csv duplicate record_id {record_id}; first row kept",
                    "kept": "first row",
                })
                continue
            seen.add(record_id)
            rows.append(row)
    return rows, fieldnames, mismatches, raw_rows


def _record_folders(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    folders = []
    for child in sorted(root.iterdir(), key=lambda item: item.name):
        if child.is_dir() and not child.is_symlink() and not child.name.startswith("."):
            folders.append(child)
    return folders


def _missing_reason(folder: Path) -> str:
    if not folder.is_dir():
        return "folder is missing"
    if not (folder / "signal.npy").is_file():
        return "signal.npy is missing"
    if not (folder / "label.json").is_file():
        return "label.json is missing"
    return ""


def _load_registry(uploaded: Path) -> dict[str, Any]:
    path = uploaded / "patients.json"
    if not path.is_file():
        return {"schema_version": 1, "patients": []}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise MigrationRefused("patients.json must be a JSON object")
    patients = raw.get("patients")
    if not isinstance(patients, list):
        raw["patients"] = []
    return raw


def _owners(registry: dict[str, Any]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for patient in registry.get("patients") or []:
        if not isinstance(patient, dict):
            continue
        patient_id = str(patient.get("id") or "")
        for signal_id in patient.get("signal_ids") or []:
            found.setdefault(str(signal_id), []).append(patient_id)
    return found


def _referenced_signals(registry: dict[str, Any], dataset: str) -> list[tuple[str, str]]:
    prefix = f"uploaded:{dataset}/"
    rows: list[tuple[str, str]] = []
    for patient in registry.get("patients") or []:
        if not isinstance(patient, dict):
            continue
        patient_id = str(patient.get("id") or "")
        for signal_id in patient.get("signal_ids") or []:
            text = str(signal_id)
            if text.startswith(prefix):
                rows.append((text, patient_id))
    return rows


def _fingerprint(uploaded: Path, processed: Path) -> str:
    parts: list[list[str]] = []
    parts.append(["patients.json", _file_sig(uploaded / "patients.json")])
    for name in DATASET_NAMES:
        parts.append([f"index/{name}", _file_sig(processed / name / "index.csv")])
        root = uploaded / name
        if root.is_dir():
            for folder in _record_folders(root):
                for filename in _RECORD_FILES:
                    rel = f"{name}/{folder.name}/{filename}"
                    parts.append([rel, _file_sig(folder / filename)])
    for patient in OWN_PATIENT_IDS:
        root = uploaded / patient
        if not root.is_dir():
            continue
        for folder in _record_folders(root):
            for filename in _RECORD_FILES:
                rel = f"{patient}/{folder.name}/{filename}"
                parts.append([rel, _file_sig(folder / filename)])
    for spec in DEMO_RECORDS:
        parts.append([spec["note"], _file_sig(uploaded / spec["note"])])
    return sha256_text(canonical_json(parts))[:32]


def _file_sig(path: Path) -> str:
    if not path.is_file():
        return "missing"
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"{stat.st_size}:{digest.hexdigest()}"


def _append_session(tar_path: Path, payload: dict[str, Any]) -> None:
    data = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    info = tarfile.TarInfo(name=_SESSION_NAME)
    info.size = len(data)
    info.mtime = int(datetime.now(timezone.utc).timestamp())
    with tarfile.open(tar_path, "a") as tar:
        tar.addfile(info, io.BytesIO(data))


def _find_dry_run(backups: Path, fingerprint: str, *, exclude: Path) -> Path | None:
    if not backups.is_dir():
        return None
    excluded = exclude.resolve() if exclude.exists() else exclude
    for path in sorted(backups.glob("datasets-migration-*.tar")):
        try:
            if path.resolve() == excluded:
                continue
        except OSError:
            continue
        session = _session_in_tar(path)
        if session and str(session.get("fingerprint") or "") == fingerprint:
            return path
    return None


def _session_in_tar(path: Path) -> dict[str, Any] | None:
    try:
        with tarfile.open(path, "r") as tar:
            try:
                member = tar.getmember(_SESSION_NAME)
            except KeyError:
                return None
            handle = tar.extractfile(member)
            if handle is None:
                return None
            raw = json.loads(handle.read().decode("utf-8"))
    except (OSError, tarfile.TarError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


_STAMP_SEQ = 0


def _stamp() -> str:
    global _STAMP_SEQ
    _STAMP_SEQ += 1
    now = datetime.now(timezone.utc)
    return now.strftime("%Y%m%dT%H%M%S") + f"{now.microsecond:06d}{_STAMP_SEQ:02d}Z"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
