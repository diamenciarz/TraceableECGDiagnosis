"""STA-401: offline evaluation code does not use the pre-migration record layout."""

from __future__ import annotations

from pathlib import Path

import pytest

from ecgpipeline.paths import REPO_ROOT

_OFFLINE = (
    REPO_ROOT / "src/evaluation/common.py",
    REPO_ROOT / "src/evaluation/record_storage.py",
    REPO_ROOT / "src/evaluation/delineation_experiments.py",
    REPO_ROOT / "scripts/check_ecg_script_sandbox.py",
    REPO_ROOT / "scripts/time_ecg_script_eval.py",
    REPO_ROOT / "scripts/measure_chunk_size.py",
)

_FORBIDDEN = (
    "uploaded_recording_dir",
    "uploaded_dataset_root",
    'UPLOADED_ROOT / "ludb"',
    'UPLOADED_ROOT / "ptb_xl"',
    'UPLOADED_ROOT / "staff_iii"',
    '"data" / "uploaded"',
    "data/uploaded/ludb",
    "data/uploaded/ptb_xl",
    "data/uploaded/staff_iii",
    "uploaded:ludb/",
    "uploaded:ptb_xl/",
    "uploaded:staff_iii/",
    "reimport_uploaded_ludb_signals",
    "rewrite_ludb_uploaded_signal",
)

_NOTEBOOK_FORBIDDEN = (
    "uploaded_recording_dir",
    "UPLOADED_ROOT",
    '"data" / "uploaded"',
    "uploaded:ludb/",
    "uploaded:ptb_xl/",
    "uploaded:staff_iii/",
    "data/uploaded/staff_iii",
)


@pytest.mark.parametrize("path", _OFFLINE, ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_offline_modules_avoid_legacy_record_layout(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    hits = [snippet for snippet in _FORBIDDEN if snippet in text]
    assert not hits, f"{path.relative_to(REPO_ROOT)} still mentions {hits!r}"


def test_notebooks_use_committed_recording_dir() -> None:
    root = REPO_ROOT / "notebooks/evaluation"
    for path in root.glob("*.ipynb"):
        text = path.read_text(encoding="utf-8")
        hits = [snippet for snippet in _NOTEBOOK_FORBIDDEN if snippet in text]
        assert not hits, f"{path.name} still mentions {hits!r}"
