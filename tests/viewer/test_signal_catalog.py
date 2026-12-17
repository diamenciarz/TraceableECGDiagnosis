from pathlib import Path

import pytest
from fastapi import HTTPException

from symptom_detection.signal_catalog import (
    LABEL_FILENAME,
    PREFERRED_SIGNAL_ID,
    SIGNAL_FILENAME,
    decode_signal_id,
    find_record,
    list_signal_tree,
    sanitize_dataset_name,
)


def _write_pair(root: Path, dataset: str, name: str, *, npy: bool = True, json: bool = True) -> None:
    folder = root / dataset / name
    folder.mkdir(parents=True, exist_ok=True)
    if npy:
        (folder / SIGNAL_FILENAME).write_bytes(b"not-a-real-npy")
    if json:
        (folder / LABEL_FILENAME).write_text("{\"fs\": 500, \"channels\": [\"I\"]}", encoding="utf-8")


def test_list_tree_marks_complete_and_corrupt_pairs(tmp_path: Path):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    _write_pair(uploaded, "ptb_xl", "00400_hr")
    _write_pair(uploaded, "ludb", "1", json=False)
    _write_pair(uploaded, "mine", "rec", npy=False)

    tree = list_signal_tree(builtin, uploaded)
    by_dataset = {item["name"]: item for item in tree["roots"][0]["datasets"]}
    assert by_dataset["mine"]["records"][0]["selectable"] is False
    assert by_dataset["mine"]["records"][0]["corrupt_reason"] == "signal missing"
    assert by_dataset["ludb"]["records"][0]["corrupt_reason"] == "label missing"
    assert [root["kind"] for root in tree["roots"]] == ["uploaded"]
    assert tree["default_signal_id"] == PREFERRED_SIGNAL_ID
    assert tree["signals"][0]["signal_id"] == PREFERRED_SIGNAL_ID


def test_decode_and_find_record(tmp_path: Path):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    _write_pair(uploaded, "ptb_xl", "00001_hr")
    kind, dataset, name = decode_signal_id("uploaded:ptb_xl/00001_hr")
    assert (kind, dataset, name) == ("uploaded", "ptb_xl", "00001_hr")
    record = find_record("uploaded:ptb_xl/00001_hr", builtin, uploaded)
    assert record.selectable
    with pytest.raises(HTTPException):
        find_record("uploaded:ptb_xl/missing", builtin, uploaded)
    with pytest.raises(HTTPException):
        find_record("builtin:ptb_xl/00001_hr", builtin, uploaded)
    with pytest.raises(HTTPException):
        decode_signal_id("fallback:x")
    with pytest.raises(HTTPException):
        sanitize_dataset_name("../nope")
