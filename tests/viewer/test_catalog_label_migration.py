"""Catalog migration rewrites tmp recording copies. It does not touch data/datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from evaluation.common import (
    UPLOADED_CONTEXT_FILENAME,
    UPLOADED_CONTEXT_ORIGINAL_FILENAME,
    UPLOADED_LABEL_FILENAME,
    UPLOADED_SIGNAL_FILENAME,
    migrate_recordings_from_catalogs,
)


def _write(folder: Path, label: dict, context: str | None = None, original: bytes | None = None) -> bytes:
    folder.mkdir(parents=True)
    signal = b"npy-bytes-untouched"
    (folder / UPLOADED_SIGNAL_FILENAME).write_bytes(signal)
    (folder / UPLOADED_LABEL_FILENAME).write_text(json.dumps(label) + "\n", encoding="utf-8")
    if context is not None:
        (folder / UPLOADED_CONTEXT_FILENAME).write_text(context, encoding="utf-8")
    if original is not None:
        (folder / UPLOADED_CONTEXT_ORIGINAL_FILENAME).write_bytes(original)
    return signal


def _label(folder: Path) -> dict:
    return json.loads((folder / UPLOADED_LABEL_FILENAME).read_text(encoding="utf-8"))


def _context_keys(folder: Path) -> list[str]:
    path = folder / UPLOADED_CONTEXT_FILENAME
    if not path.is_file():
        return []
    keys: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, _value = line.partition(":")
        if sep and key.strip():
            keys.append(key.strip())
    return keys


def _record(root: Path, dataset: str, record_id: str) -> Path:
    return root / dataset / "records" / record_id


def test_migrate_recordings_from_catalogs_is_idempotent(tmp_path: Path) -> None:
    root = tmp_path / "datasets"
    ludb_signal = _write(
        _record(root, "ludb", "2"),
        {
            "dataset": "ludb",
            "record_id": "2",
            "fs": 500,
            "n_samples": 8,
            "channels": ["I", "II"],
            "subject": {"documents": [{"name": "note", "link": "documents/note.txt"}]},
            "diagnoses": [{"id": "dx1", "label": "dx-token", "group": "Rhythm"}],
            "delineation": {"II": {"R_peaks": [3]}},
        },
        context="age: 51\nsex: F\n",
        original=b"age: 51\nsex: F\n",
    )
    _write(
        _record(root, "ludb", "999"),
        {
            "dataset": "ludb",
            "record_id": "999",
            "fs": 500,
            "n_samples": 4,
            "channels": ["II"],
            "subject": {},
        },
        original=b"stale\n",
    )
    ptb_signal = _write(
        _record(root, "ptb_xl", "00400_hr"),
        {
            "dataset": "ptb_xl",
            "record_id": "00400_hr",
            "fs": 500,
            "n_samples": 8,
            "channels": ["I", "II"],
            "subject": {},
            "diagnoses": [],
            "delineation": {"II": {"R_peaks": [4]}},
        },
        context="age: 1\nsex: M\n",
        original=b"age: 1\nsex: M\n",
    )
    staff_signal = _write(
        _record(root, "staff_iii", "039b"),
        {
            "dataset": "staff_iii",
            "record_id": "039b",
            "fs": 100,
            "n_samples": 8,
            "channels": ["I", "II"],
            "subject": {"age": 1},
            "ground_truth": {
                "events": [{"id": "e1", "label": "inflation mark", "sample": 3}],
            },
        },
        context="age: 1\nsex: F\n",
        original=b"age: 1\nsex: F\n",
    )
    _write(
        _record(root, "Test1", "10"),
        {
            "dataset": "ludb",
            "record_id": "10",
            "fs": 500,
            "n_samples": 8,
            "channels": ["I"],
            "subject": {},
            "diagnoses": [{"id": "dx10", "label": "dx-token", "group": "Rhythm"}],
            "delineation": {"I": {"R_peaks": [1]}},
        },
    )

    ludb = pd.DataFrame(
        [
            {"ID": 2, "Age": 99, "Sex": "female"},
            {"ID": 10, "Age": 70, "Sex": "M"},
        ]
    )
    ptbxl = pd.DataFrame(
        [
            {
                "ecg_id": 400,
                "patient_id": 7,
                "age": 64,
                "sex": 1,
                "height": 180,
                "weight": 70,
                "scp_codes": {"NORM": 100.0},
                "report": None,
                "heart_axis": None,
                "infarction_stadium1": None,
                "infarction_stadium2": None,
                "validated_by_human": True,
                "strat_fold": 3,
            }
        ]
    )
    statements = pd.DataFrame(
        [
            {
                "diagnostic": 1.0,
                "diagnostic_class": "NORM",
                "diagnostic_subclass": "NORM",
                "form": 0.0,
                "rhythm": 0.0,
            }
        ],
        index=["NORM"],
    )
    staff = pd.DataFrame(
        [
            {
                "record_id": "039b",
                "patient_id": 39,
                "age": 48,
                "sex": "M",
                "phase": "baseline",
                "phase_slot": "BI1",
                "occluded_artery": "RCA",
                "occluded_artery_raw": "RCA",
                "d0_s": None,
                "d1_s": None,
                "d2_s": None,
                "injection_times_s": [],
                "location_flag": None,
            }
        ]
    )

    first = migrate_recordings_from_catalogs(
        root,
        ludb=ludb,
        ptbxl=ptbxl,
        statements=statements,
        staff=staff,
    )
    assert first["seen"] == 5
    assert first["migrated"] == 5
    assert first["datasets"]["ludb"]["missing_catalog"] == 1
    assert first["datasets"]["ludb"]["seen"] == 2
    assert first["datasets"]["ptb_xl"]["seen"] == 1
    assert first["datasets"]["staff_iii"]["seen"] == 1
    assert first["datasets"]["Test1"]["seen"] == 1

    ludb_label = _label(_record(root, "ludb", "2"))
    assert "subject" not in ludb_label
    assert ludb_label["documents"] == [{"name": "note", "link": "documents/note.txt"}]
    assert [item["id"] for item in ludb_label["diagnoses"]] == ["dx1"]
    assert ludb_label["delineation"]["II"]["R_peaks"] == [3]
    assert _context_keys(_record(root, "ludb", "2")) == ["age", "sex"]
    ludb_context = (_record(root, "ludb", "2") / UPLOADED_CONTEXT_FILENAME).read_text(encoding="utf-8")
    assert "age: 99" in ludb_context
    assert "sex: female" in ludb_context
    assert not (_record(root, "ludb", "2") / UPLOADED_CONTEXT_ORIGINAL_FILENAME).exists()

    missing = _label(_record(root, "ludb", "999"))
    assert "subject" not in missing
    assert "ground_truth" not in missing or "Age" not in missing.get("ground_truth", {})
    assert not (_record(root, "ludb", "999") / UPLOADED_CONTEXT_FILENAME).exists()
    assert not (_record(root, "ludb", "999") / UPLOADED_CONTEXT_ORIGINAL_FILENAME).exists()

    ptb_label = _label(_record(root, "ptb_xl", "00400_hr"))
    assert "subject" not in ptb_label
    assert ptb_label["ground_truth"]["ecg_id"] == 400
    assert ptb_label["ground_truth"]["patient_id"] == 7
    assert "_diagnostic_summary" not in ptb_label
    assert "_scp_pairs" not in ptb_label
    assert ptb_label["delineation"]["II"]["R_peaks"] == [4]
    assert [item["id"] for item in ptb_label["diagnoses"]] == ["NORM"]
    assert _context_keys(_record(root, "ptb_xl", "00400_hr")) == ["age", "sex", "height", "weight"]
    ptb_context = (_record(root, "ptb_xl", "00400_hr") / UPLOADED_CONTEXT_FILENAME).read_text(encoding="utf-8")
    assert "age: 64" in ptb_context
    assert "sex: female" in ptb_context
    assert "height: 180" in ptb_context
    assert "weight: 70" in ptb_context

    staff_label = _label(_record(root, "staff_iii", "039b"))
    assert "subject" not in staff_label
    truth = staff_label["ground_truth"]
    assert truth["patient_id"] == 39
    assert truth["phase"] == "baseline"
    assert truth["phase_slot"] == "BI1"
    assert truth["events"][0]["sample"] == 3
    assert "events" not in staff_label
    staff_context = (_record(root, "staff_iii", "039b") / UPLOADED_CONTEXT_FILENAME).read_text(encoding="utf-8")
    assert "age: 48" in staff_context
    assert "sex: M" in staff_context
    assert _context_keys(_record(root, "staff_iii", "039b")) == ["age", "sex"]

    test1 = _label(_record(root, "Test1", "10"))
    assert "subject" not in test1
    assert [item["id"] for item in test1["diagnoses"]] == ["dx10"]
    assert test1["delineation"]["I"]["R_peaks"] == [1]
    test1_context = (_record(root, "Test1", "10") / UPLOADED_CONTEXT_FILENAME).read_text(encoding="utf-8")
    assert "age: 70" in test1_context
    assert "sex: M" in test1_context

    for folder, signal in (
        (_record(root, "ludb", "2"), ludb_signal),
        (_record(root, "ptb_xl", "00400_hr"), ptb_signal),
        (_record(root, "staff_iii", "039b"), staff_signal),
    ):
        assert (folder / UPLOADED_SIGNAL_FILENAME).read_bytes() == signal
        assert not (folder / UPLOADED_CONTEXT_ORIGINAL_FILENAME).exists()

    second = migrate_recordings_from_catalogs(
        root,
        ludb=ludb,
        ptbxl=ptbxl,
        statements=statements,
        staff=staff,
    )
    assert second["seen"] == 5
    assert second["migrated"] == 0
    assert second["datasets"]["ludb"]["recordings"] == []
