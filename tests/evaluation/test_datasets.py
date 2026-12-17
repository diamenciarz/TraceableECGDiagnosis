from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ecgpipeline.signal_ids import parse_signal_id
from ecgpipeline.signal_source import reasoning_context_text
from evaluation.datasets import (
    DatasetSignalSource,
    DatasetStore,
    validate_dataset_dir,
)

CHANNELS = ["I", "II"]
N_SAMPLES = 8


def _label(record_id: str, extra: dict | None = None) -> dict:
    payload = {
        "fs": 100,
        "n_samples": N_SAMPLES,
        "channels": CHANNELS,
        "dataset": "tiny",
        "record_id": record_id,
    }
    if extra:
        payload.update(extra)
    return payload


def _write_record(folder: Path, record_id: str, samples: np.ndarray, context: str | None = None) -> None:
    record = folder / "records" / record_id
    record.mkdir(parents=True, exist_ok=True)
    np.save(record / "signal.npy", samples)
    (record / "label.json").write_text(json.dumps(_label(record_id)), encoding="utf-8")
    if context is not None:
        (record / "context.txt").write_text(context, encoding="utf-8")


def write_tiny_dataset(root: Path) -> Path:
    ds = root / "tiny"
    ds.mkdir(parents=True)
    (ds / "dataset.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "name": "tiny",
                "title": "Tiny fixture",
                "patient_id_column": None,
                "split": None,
            }
        ),
        encoding="utf-8",
    )
    (ds / "records.csv").write_text(
        "record_id,age,sex\nrec-a,40,M\nrec-b,,F\n",
        encoding="utf-8",
    )
    _write_record(ds, "rec-a", np.arange(16, dtype=np.float64).reshape(2, 8), "sex: M\n")
    _write_record(ds, "rec-b", np.arange(16, 32, dtype=np.float64).reshape(2, 8), "sex: F\n")
    return ds


def test_dataset_signal_source_load_and_unknown_age(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ds = write_tiny_dataset(tmp_path)
    source = DatasetSignalSource(DatasetStore(tmp_path))
    rec_a = parse_signal_id("dataset:tiny/rec-a")
    rec_b = parse_signal_id("dataset:tiny/rec-b")
    loaded_a = source.load(rec_a)
    loaded_b = source.load(rec_b)
    file_a = np.load(ds / "records" / "rec-a" / "signal.npy", allow_pickle=False)
    file_b = np.load(ds / "records" / "rec-b" / "signal.npy", allow_pickle=False)
    np.testing.assert_array_equal(loaded_a.samples, file_a)
    np.testing.assert_array_equal(loaded_b.samples, file_b)
    assert loaded_a.fs == 100
    assert loaded_a.channels == ("I", "II")
    assert loaded_a.n_samples == N_SAMPLES
    ctx_a = source.context(rec_a)
    ctx_b = source.context(rec_b)
    assert ctx_a.editable is False
    assert ctx_b.editable is False
    assert not hasattr(ctx_a, "metadata")
    assert source.dataset_index_metadata(rec_a)["age"] == "40"
    assert "age" not in source.dataset_index_metadata(rec_b)
    assert source.dataset_index_metadata(rec_b)["sex"] == "F"
    # The agent text is context.txt as written; the csv age is not merged in.
    assert reasoning_context_text(ctx_a) == "sex: M\n"
    text = reasoning_context_text(ctx_b)
    assert "Age: unknown" not in text
    assert "sex: F" in text

    from app.patients import documents_for_signal
    from app.signal_sources import source_for

    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", tmp_path)
    source_for_ds = source_for(rec_b, signal_root=tmp_path, uploaded_root=tmp_path, datasets_root=tmp_path)
    rendered = reasoning_context_text(source_for_ds.context(rec_b))
    assert "Age: unknown" not in rendered
    assert "sex: F" in rendered
    docs = documents_for_signal("dataset:tiny/rec-b", tmp_path, tmp_path)
    assert docs
    assert "Age: unknown" not in docs[0]["text"]
    assert "sex: F" in docs[0]["text"]


def test_valid_tiny_dataset_has_blank_warning_only(tmp_path: Path):
    ds = write_tiny_dataset(tmp_path)
    errors, warnings = validate_dataset_dir(ds)
    assert errors == []
    assert any("age" in item.message and "rec-b" in item.message for item in warnings)


def _copy_valid(tmp_path: Path) -> Path:
    return write_tiny_dataset(tmp_path)


def test_validate_reports_each_design_5_2_error(tmp_path: Path):
    cases: list[tuple[str, Path, str]] = []

    missing_json = tmp_path / "missing_json"
    _copy_valid(missing_json)
    (missing_json / "tiny" / "dataset.json").unlink()
    cases.append(("missing dataset.json", missing_json / "tiny", "dataset.json"))

    invalid_json = tmp_path / "invalid_json"
    ds = _copy_valid(invalid_json)
    (ds / "dataset.json").write_text("[]", encoding="utf-8")
    cases.append(("invalid dataset.json", ds, "dataset.json"))

    bad_name = tmp_path / "bad_name"
    ds = _copy_valid(bad_name)
    payload = json.loads((ds / "dataset.json").read_text(encoding="utf-8"))
    payload["name"] = "bad name"
    (ds / "dataset.json").write_text(json.dumps(payload), encoding="utf-8")
    cases.append(("bad dataset name", ds, "dataset.json#name"))

    missing_csv = tmp_path / "missing_csv"
    ds = _copy_valid(missing_csv)
    (ds / "records.csv").unlink()
    cases.append(("missing records.csv", ds, "records.csv"))

    no_record_id = tmp_path / "no_record_id"
    ds = _copy_valid(no_record_id)
    (ds / "records.csv").write_text("age,sex\n40,M\n", encoding="utf-8")
    cases.append(("no record_id column", ds, "records.csv"))

    duplicate = tmp_path / "duplicate"
    ds = _copy_valid(duplicate)
    (ds / "records.csv").write_text(
        "record_id,age,sex\nrec-a,40,M\nrec-a,41,F\nrec-b,,F\n",
        encoding="utf-8",
    )
    cases.append(("duplicate ids", ds, "records.csv"))

    row_without_folder = tmp_path / "row_without_folder"
    ds = _copy_valid(row_without_folder)
    (ds / "records.csv").write_text(
        "record_id,age,sex\nrec-a,40,M\nrec-b,,F\nrec-c,1,M\n",
        encoding="utf-8",
    )
    cases.append(("row without folder", ds, "records/rec-c"))

    folder_without_row = tmp_path / "folder_without_row"
    ds = _copy_valid(folder_without_row)
    extra = ds / "records" / "rec-extra"
    extra.mkdir()
    np.save(extra / "signal.npy", np.zeros((2, 8)))
    (extra / "label.json").write_text(json.dumps(_label("rec-extra")), encoding="utf-8")
    cases.append(("folder without row", ds, "records/rec-extra"))

    missing_npy = tmp_path / "missing_npy"
    ds = _copy_valid(missing_npy)
    (ds / "records" / "rec-a" / "signal.npy").unlink()
    cases.append(("missing signal.npy", ds, "records/rec-a/signal.npy"))

    missing_label = tmp_path / "missing_label"
    ds = _copy_valid(missing_label)
    (ds / "records" / "rec-a" / "label.json").unlink()
    cases.append(("missing label.json", ds, "records/rec-a/label.json"))

    not_2d = tmp_path / "not_2d"
    ds = _copy_valid(not_2d)
    np.save(ds / "records" / "rec-a" / "signal.npy", np.zeros(8))
    cases.append(("signal.npy not 2-D", ds, "records/rec-a/signal.npy"))

    channel_mismatch = tmp_path / "channel_mismatch"
    ds = _copy_valid(channel_mismatch)
    np.save(ds / "records" / "rec-a" / "signal.npy", np.zeros((3, 8)))
    cases.append(("channel count mismatch", ds, "records/rec-a/signal.npy"))

    label_error = tmp_path / "label_error"
    ds = _copy_valid(label_error)
    raw = _label("rec-a")
    raw["ground_truth"] = {"events": [{"label": "late", "sample": N_SAMPLES}]}
    (ds / "records" / "rec-a" / "label.json").write_text(json.dumps(raw), encoding="utf-8")
    cases.append(("label.json validator", ds, "records/rec-a/label.json#ground_truth.events[0].sample"))

    missing_patient_col = tmp_path / "missing_patient_col"
    ds = _copy_valid(missing_patient_col)
    payload = json.loads((ds / "dataset.json").read_text(encoding="utf-8"))
    payload["patient_id_column"] = "patient_id"
    (ds / "dataset.json").write_text(json.dumps(payload), encoding="utf-8")
    cases.append(("patient_id_column missing", ds, "dataset.json#patient_id_column"))

    missing_split = tmp_path / "missing_split"
    ds = _copy_valid(missing_split)
    payload = json.loads((ds / "dataset.json").read_text(encoding="utf-8"))
    payload["split"] = {"field": "strat_fold"}
    (ds / "dataset.json").write_text(json.dumps(payload), encoding="utf-8")
    cases.append(("split.field missing", ds, "dataset.json#split.field"))

    unsafe_record = tmp_path / "unsafe_record"
    ds = _copy_valid(unsafe_record)
    bad = ds / "records" / "bad id"
    bad.mkdir()
    np.save(bad / "signal.npy", np.zeros((2, 8)))
    (bad / "label.json").write_text(json.dumps(_label("bad")), encoding="utf-8")
    cases.append(("unsafe record id", ds, "records/bad id"))

    symlink_ds = tmp_path / "symlink_ds"
    ds = _copy_valid(symlink_ds)
    target = tmp_path / "outside.npy"
    np.save(target, np.zeros((2, 8)))
    link = ds / "records" / "rec-a" / "alias.npy"
    try:
        link.symlink_to(target)
    except OSError:
        link = None
    if link is not None:
        cases.append(("symlink", ds, "records/rec-a/alias.npy"))

    missing: list[str] = []
    for label, folder, expected_path in cases:
        errors, _warnings = validate_dataset_dir(folder)
        paths = [item.path for item in errors]
        if expected_path not in paths:
            missing.append(f"{label}: expected {expected_path!r} in {paths}")
        if not all(item.path for item in errors):
            missing.append(f"{label}: an error has an empty path")
    assert missing == []
