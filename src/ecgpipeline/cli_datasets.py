"""CLI for evaluation datasets. Layer 3 entry point (STA-279, STA-278)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ecgpipeline.cli_app import _guard, _json_parent, _print


def cmd_datasets_import(args: argparse.Namespace) -> int:
    from app.config import settings
    from evaluation.dataset_import import DatasetImportError, import_dataset

    source = Path(args.path)
    try:
        summary, warnings = import_dataset(
            source,
            max_upload_mb=settings.datasets_max_upload_mb,
        )
    except DatasetImportError as exc:
        if args.json:
            _print(exc.as_json(), True, "")
        else:
            for item in exc.errors:
                print(f"error {item.path}: {item.message}")
            for item in exc.warnings:
                print(f"warning {item.path}: {item.message}")
        return 1 if exc.status != 409 else 2
    payload = {
        "dataset": summary,
        "warnings": [{"path": item.path, "message": item.message} for item in warnings],
    }
    name = summary.get("name") or source.stem
    _print(payload, args.json, f"imported {name} ({summary.get('records', 0)} records)")
    return 0


def add_datasets_commands(sub: argparse._SubParsersAction) -> None:
    json_parent = _json_parent()
    datasets = sub.add_parser("datasets", help="Evaluation datasets")
    datasets_sub = datasets.add_subparsers(dest="datasets_cmd", required=True)
    import_cmd = datasets_sub.add_parser(
        "import",
        parents=[json_parent],
        help="Import a dataset folder or zip into data/datasets/",
    )
    import_cmd.add_argument("path", help="Folder or .zip with the dataset layout")
    import_cmd.set_defaults(func=_guard(cmd_datasets_import))

    migrate_cmd = datasets_sub.add_parser(
        "migrate",
        help="Move uploaded dataset records into data/datasets (one-off)",
    )
    mode = migrate_cmd.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Backup and print the plan; write nothing else")
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Apply a dry run with the same inputs. Stop the app before applying.",
    )
    migrate_cmd.add_argument(
        "--accept-mismatch",
        action="append",
        default=None,
        metavar="DATASET:KIND:RECORD_ID",
        help=(
            "Accept one detected mismatch. Repeat for every entry the dry-run lists, "
            "and for no others. Kinds include duplicate, missing_folder and invalid. "
            "Example: staff_iii:missing_folder:039a"
        ),
    )
    migrate_cmd.set_defaults(func=cmd_datasets_migrate)


def cmd_datasets_migrate(args: argparse.Namespace) -> int:
    from evaluation.dataset_migration import MigrationRefused, migrate

    try:
        report = migrate(
            apply=bool(args.apply),
            accept_mismatch=list(args.accept_mismatch or []),
        )
    except MigrationRefused as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(report.get("text") or "", end="")
    return 0
