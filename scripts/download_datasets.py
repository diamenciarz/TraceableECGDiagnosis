"""Download public PhysioNet ECG datasets into data/datasets/<name>/.

Supported datasets (all openly licensed on PhysioNet):

* ludb      - Lobachevsky University Electrocardiography Database 1.0.1 (ODC-By 1.0)
* staff_iii - STAFF III Database 1.0.0 (ODC-By 1.0)
* ptb_xl    - PTB-XL 1.0.3 (CC BY 4.0)

Each record is downloaded as WFDB, converted to the repository layout
(records/<id>/signal.npy + label.json + context.txt), appended to
records.csv and validated. By default the raw WFDB files are deleted after
conversion; pass --keep-wfdb to keep them under data/evaluation/raw/.

Examples:

    python scripts/download_datasets.py ludb --records 1 2 3
    python scripts/download_datasets.py ludb --n 20
    python scripts/download_datasets.py ptb_xl --n 24 --strat-fold 10
    python scripts/download_datasets.py staff_iii --records 001a 039c
    python scripts/download_datasets.py all --n 5
    python scripts/download_datasets.py ludb --all-records      # whole LUDB (200 records)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

DATASETS = ("ludb", "staff_iii", "ptb_xl")

MANIFESTS: dict[str, dict[str, Any]] = {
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
}

DEFAULT_COLUMNS: dict[str, list[str]] = {
    "ludb": [
        "record_id", "fs", "n_samples", "age", "sex", "rhythm", "axis", "conduction",
        "extrasystoles", "hypertrophy", "pacing", "ischemia", "nonspecific_repol", "other",
        "n_qrs_annotations_all_leads",
    ],
    "staff_iii": [
        "record_id", "patient_id", "phase", "fs", "n_samples", "duration_s", "age", "sex",
        "occluded_artery", "n_events",
    ],
    "ptb_xl": [
        "record_id", "ecg_id", "patient_id", "sex", "age", "strat_fold", "is_norm",
        "superclasses", "subclasses", "scp_codes",
    ],
}


def _dataset_dir(name: str) -> Path:
    from ecgpipeline.paths import DATASETS_ROOT

    return DATASETS_ROOT / name


def _ensure_manifest(name: str) -> Path:
    root = _dataset_dir(name)
    (root / "records").mkdir(parents=True, exist_ok=True)
    manifest = root / "dataset.json"
    if not manifest.is_file():
        manifest.write_text(json.dumps(MANIFESTS[name], indent=2) + "\n", encoding="utf-8")
    records_csv = root / "records.csv"
    if not records_csv.is_file():
        with records_csv.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle, lineterminator="\n").writerow(DEFAULT_COLUMNS[name])
    return root


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def _append_rows(name: str, rows: list[dict[str, Any]]) -> int:
    """Append converted records to records.csv; rows with the same id are replaced."""
    path = _dataset_dir(name) / "records.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or DEFAULT_COLUMNS[name])
        existing = list(reader)
    new_ids = {str(row["record_id"]) for row in rows}
    kept = [row for row in existing if row.get("record_id") not in new_ids]
    for row in rows:
        kept.append({col: _cell(row.get(col)) for col in columns})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept)
    return len(rows)


def _pick(ids: list[str], n: int | None, seed: int) -> list[str]:
    if n is None or n >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, n))


def download_ludb(args: argparse.Namespace) -> list[dict[str, Any]]:
    from evaluation import common as C

    if args.records:
        ids = [str(r).lstrip("0") or "0" for r in args.records]
    else:
        catalogue = C.load_ludb_catalogue()
        ids = sorted(catalogue["ID"].astype(str).tolist(), key=int)
        ids = ids if args.all_records else _pick(ids, args.n, args.seed)
    return [
        C.acquire_and_convert_ludb(rid, overwrite=args.overwrite, consume=not args.keep_wfdb)
        for rid in ids
    ]


def download_staff(args: argparse.Namespace) -> list[dict[str, Any]]:
    from evaluation import common as C

    annotations = C.load_staff_catalogue()
    available = sorted(set(annotations["record_id"].dropna().astype(str)))
    if args.records:
        ids = [str(r) for r in args.records]
    else:
        ids = available if args.all_records else _pick(available, args.n, args.seed)
    return [
        C.acquire_and_convert_staff(rid, annotations, overwrite=args.overwrite, consume=not args.keep_wfdb)
        for rid in ids
    ]


def download_ptbxl(args: argparse.Namespace) -> list[dict[str, Any]]:
    from evaluation import common as C

    meta, statements = C.load_ptbxl_catalogue()
    if args.records:
        wanted = {int(str(r).split("_")[0]) for r in args.records}
        selected = meta[meta["ecg_id"].isin(wanted)].sort_values("ecg_id")
    elif args.all_records:
        selected = meta.sort_values("ecg_id")
    else:
        selected = C.select_ptbxl_subset(
            meta,
            statements,
            n_records=args.n or 10,
            strat_folds=args.strat_fold or None,
            balanced_norm_abnormal=True,
            seed=args.seed,
        )
    results = []
    for _, row in selected.iterrows():
        rec_id = f"{int(row['ecg_id']):05d}_hr"
        results.append(
            C.acquire_and_convert_ptbxl(
                rec_id,
                row,
                statements,
                filename_hr=str(row["filename_hr"]),
                overwrite=args.overwrite,
                consume=not args.keep_wfdb,
            )
        )
    return results


HANDLERS = {"ludb": download_ludb, "staff_iii": download_staff, "ptb_xl": download_ptbxl}


def run(name: str, args: argparse.Namespace) -> int:
    from evaluation.datasets import validate_dataset_dir

    root = _ensure_manifest(name)
    results = HANDLERS[name](args)
    converted = [r["index_row"] for r in results if r.get("status") == "converted"]
    _append_rows(name, converted)
    failed = [r for r in results if r.get("status") == "failed"]
    skipped = [r for r in results if r.get("status") == "skipped"]
    print(f"[{name}] converted={len(converted)} skipped={len(skipped)} failed={len(failed)}")
    for item in failed:
        print(f"  failed: {item.get('record_id')}: {item.get('reason')}")
    errors, warnings = validate_dataset_dir(root)
    for problem in warnings[:20]:
        print(f"  warning: {problem.path}: {problem.message}")
    for problem in errors[:20]:
        print(f"  error: {problem.path}: {problem.message}")
    print(f"[{name}] validation: {len(errors)} error(s), {len(warnings)} warning(s) -> {root}")
    return 1 if (failed or errors) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=[*DATASETS, "all"])
    parser.add_argument("--records", nargs="+", help="Record ids (LUDB 1, STAFF III 001a, PTB-XL 00400_hr or 400)")
    parser.add_argument("--n", type=int, default=5, help="Random subset size when --records is not given (default 5)")
    parser.add_argument("--all-records", action="store_true", help="Download every record of the dataset")
    parser.add_argument("--strat-fold", type=int, nargs="*", help="PTB-XL only: restrict to these strat_fold values")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Re-convert records that already exist")
    parser.add_argument("--keep-wfdb", action="store_true", help="Keep raw WFDB files under data/evaluation/raw/")
    args = parser.parse_args(argv)

    from ecgpipeline.paths import ensure_repo_cwd

    ensure_repo_cwd()
    if args.dataset == "all" and args.records:
        parser.error("--records needs a single dataset")
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    status = 0
    for name in names:
        status |= run(name, args)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
