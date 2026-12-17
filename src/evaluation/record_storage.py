"""Committed dataset recordings under ``data/datasets/<ds>/records/<id>``."""

from __future__ import annotations

from pathlib import Path

from ecgpipeline.paths import DATASETS_ROOT, UPLOADED_LABEL_FILENAME, UPLOADED_SIGNAL_FILENAME


def dataset_slug(processed_dir: Path | str) -> str:
    return Path(processed_dir).name


def committed_dataset_root(processed_dir: Path | str) -> Path:
    """Path only. Callers that write a record create the folder themselves."""
    return DATASETS_ROOT / dataset_slug(processed_dir) / "records"


def committed_recording_dir(processed_dir: Path | str, record_id: str) -> Path:
    return committed_dataset_root(processed_dir) / record_id


def committed_ludb_record_ids() -> list[str]:
    root = DATASETS_ROOT / "ludb" / "records"
    if not root.is_dir():
        return []

    def sort_key(name: str) -> tuple[int, str]:
        return (int(name), name) if name.isdigit() else (10**9, name)

    return sorted(
        (
            path.name
            for path in root.iterdir()
            if path.is_dir() and (path / UPLOADED_SIGNAL_FILENAME).is_file()
        ),
        key=sort_key,
    )
