"""Find a committed dataset record on the new layout or the uploaded layout."""

from __future__ import annotations

from pathlib import Path

from ecgpipeline.paths import (
    DATASETS_ROOT,
    UPLOADED_LABEL_FILENAME,
    UPLOADED_ROOT,
    UPLOADED_SIGNAL_FILENAME,
)


def committed_record_dir(dataset: str, record_id: str) -> Path | None:
    """``data/datasets/<dataset>/records/<id>`` when it has both files, else uploaded."""
    candidates = (
        DATASETS_ROOT / dataset / "records" / record_id,
        UPLOADED_ROOT / dataset / record_id,
    )
    for folder in candidates:
        npy = folder / UPLOADED_SIGNAL_FILENAME
        label = folder / UPLOADED_LABEL_FILENAME
        if npy.is_file() and label.is_file():
            return folder
    return None


def missing_record_reason(dataset: str, record_id: str) -> str:
    new = DATASETS_ROOT / dataset / "records" / record_id
    old = UPLOADED_ROOT / dataset / record_id
    return f"{dataset} record {record_id} is not under {new} or {old}"


def record_signal_id(folder: Path, dataset: str, record_id: str) -> str:
    try:
        folder.resolve().relative_to(DATASETS_ROOT.resolve())
    except ValueError:
        return f"uploaded:{dataset}/{record_id}"
    return f"dataset:{dataset}/{record_id}"
