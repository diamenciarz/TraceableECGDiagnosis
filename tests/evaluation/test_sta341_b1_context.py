"""STA-341 B1: the agent context is documents only, plus the named label keys.

Real wiring: DatasetStore on tmp_path, real documents_for_signal, real
load_agent_signal, real import_dataset and the migration writer. No LLM is
involved at this layer, so none is stubbed.
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

import app.signal_service  # noqa: F401  binds session_documents and source_for
from app.patients import documents_for_signal
from ecgpipeline.signal_ids import parse_signal_id
from ecgpipeline.signal_source import SignalContext
from evaluation import dataset_migration
from evaluation.dataset_import import DatasetImportError, import_dataset
from evaluation.datasets import (
    DatasetSignalSource,
    DatasetStore,
    fill_context_from_row,
    validate_dataset_dir,
)
from kb.qualifier_context import (
    AGENT_INDIRECT_LABEL_KEYS,
    AGENT_LABEL_KEYS,
    GROUND_TRUTH_KEYS,
    PATIENT_CONTEXT_KEYS,
    REASONING_LABEL_KEYS,
)
from symptom_detection.signal_eval import (
    agent_label_view,
    load_agent_signal,
    load_signal,
    reasoning_label_opt_in,
    session_documents,
)

DS = "canary"
RECORD = "rec1"
MARK = "ZZMARKER"


def _label(extra: dict | None = None) -> dict:
    payload = {
        "fs": 250,
        "n_samples": 8,
        "channels": ["I", "II"],
        "dataset": DS,
        "record_id": RECORD,
        "diagnoses": [{"name": f"{MARK}_DX", "code": f"{MARK}_CODE"}],
        "delineation": {},
        "ground_truth": {
            "regions": [{"label": f"{MARK}_REGION", "start": 0, "end": 3}],
            "events": [{"label": f"{MARK}_EVENT", "at": 2}],
            f"{MARK}_gt_key": f"{MARK}_gt_value",
        },
        "subject": {"age": 61, f"{MARK}_subject": f"{MARK}_subject_value"},
        f"{MARK}_top": f"{MARK}_top_value",
    }
    if extra:
        payload.update(extra)
    return payload


def _dataset(
    root: Path,
    *,
    context: str | None = "age: 61\nsex: M\n",
    label: dict | str | None = None,
    columns: dict[str, str] | None = None,
    name: str = DS,
) -> Path:
    ds = root / name
    record = ds / "records" / RECORD
    record.mkdir(parents=True)
    (ds / "dataset.json").write_text(
        json.dumps({"schema": 1, "name": name, "title": "Canary", "patient_id_column": None, "split": None}),
        encoding="utf-8",
    )
    row = {"record_id": RECORD, "age": "99", f"{MARK}_csv_col": f"{MARK}_csv_value"}
    row.update(columns or {})
    with (ds / "records.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
    np.save(record / "signal.npy", np.arange(16, dtype=np.float64).reshape(2, 8))
    payload = _label() if label is None else label
    text = payload if isinstance(payload, str) else json.dumps(payload)
    (record / "label.json").write_text(text, encoding="utf-8")
    (record / "annotations.json").write_text(json.dumps({"items": [f"{MARK}_annotation"]}), encoding="utf-8")
    if context is not None:
        (record / "context.txt").write_bytes(context.encode("utf-8"))
    return ds


@pytest.fixture()
def datasets_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "datasets"
    root.mkdir()
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", root)
    return root


def _agent_view(root: Path, tmp_path: Path) -> dict:
    signal_id = f"dataset:{DS}/{RECORD}"
    loaded = load_agent_signal(signal_id, tmp_path, tmp_path)
    return {
        "documents": documents_for_signal(signal_id, tmp_path, tmp_path),
        "session_documents": session_documents(signal_id, tmp_path, tmp_path),
        "labels": loaded.labels,
        "label_view": agent_label_view(signal_id, tmp_path, tmp_path),
    }


# --- names -----------------------------------------------------------------


def test_agent_label_keys_and_aliases() -> None:
    assert AGENT_LABEL_KEYS == ("fs", "n_samples", "channels")
    assert REASONING_LABEL_KEYS is AGENT_LABEL_KEYS
    assert reasoning_label_opt_in is agent_label_view
    assert "delineation" in AGENT_INDIRECT_LABEL_KEYS
    assert not set(AGENT_INDIRECT_LABEL_KEYS) & set(AGENT_LABEL_KEYS)


def test_signal_context_has_no_metadata_field() -> None:
    import ecgpipeline.signal_source as module

    assert "metadata" not in SignalContext.__dataclass_fields__
    assert not hasattr(module, "_metadata_line")


def test_agent_label_view_is_exactly_the_named_keys(datasets_root: Path, tmp_path: Path) -> None:
    _dataset(datasets_root)
    view = agent_label_view(f"dataset:{DS}/{RECORD}", tmp_path, tmp_path)
    assert view == {"fs": 250, "n_samples": 8, "channels": ["I", "II"]}


# --- AC1 canary ------------------------------------------------------------


def test_canary_no_marker_reaches_the_agent_view(datasets_root: Path, tmp_path: Path) -> None:
    _dataset(datasets_root)
    view = _agent_view(datasets_root, tmp_path)
    rendered = json.dumps(view, ensure_ascii=False, default=str)
    assert MARK not in rendered
    assert "annotation" not in rendered
    assert set(view["labels"]) <= {"dataset", "record_id", *AGENT_LABEL_KEYS}
    assert set(view["labels"]) >= {"dataset", "record_id", *AGENT_LABEL_KEYS}
    # The csv age (99) differs from context.txt (61): only the file's line is sent.
    text = "\n".join(str(doc.get("text") or "") for doc in view["documents"])
    assert text.count("age: 61") == 1
    assert "age: 99" not in text and "99" not in text
    assert text == "age: 61\nsex: M\n"


def test_canary_full_load_signal_would_leak_so_load_agent_signal_is_needed(
    datasets_root: Path, tmp_path: Path
) -> None:
    _dataset(datasets_root)
    signal_id = f"dataset:{DS}/{RECORD}"
    full = json.dumps(load_signal(signal_id, tmp_path, tmp_path).labels, default=str)
    assert MARK in full
    assert MARK not in json.dumps(load_agent_signal(signal_id, tmp_path, tmp_path).labels, default=str)


def test_canary_malformed_label_json_leaks_nothing(datasets_root: Path, tmp_path: Path) -> None:
    _dataset(datasets_root, label=f'{{"fs": 250, "{MARK}": [1, 2,')
    signal_id = f"dataset:{DS}/{RECORD}"
    with pytest.raises((HTTPException, ValueError)) as caught:
        load_agent_signal(signal_id, tmp_path, tmp_path)
    assert MARK not in str(getattr(caught.value, "detail", caught.value))
    assert agent_label_view(signal_id, tmp_path, tmp_path) == {}
    assert MARK not in json.dumps(documents_for_signal(signal_id, tmp_path, tmp_path))


def test_record_without_context_txt_maps_with_zero_documents(datasets_root: Path, tmp_path: Path) -> None:
    _dataset(datasets_root, context=None, columns={"sex": "F"})
    signal_id = f"dataset:{DS}/{RECORD}"
    assert documents_for_signal(signal_id, tmp_path, tmp_path) == []
    assert session_documents(signal_id, tmp_path, tmp_path) == []
    source = DatasetSignalSource(DatasetStore(datasets_root))
    # The dataset index still carries the csv columns, for the Evaluation panel only.
    assert source.dataset_index_metadata(parse_signal_id(signal_id))["sex"] == "F"


# --- fill_context_from_row -------------------------------------------------


def test_fill_appends_missing_lines_and_keeps_existing_bytes(tmp_path: Path) -> None:
    folder = tmp_path / "r"
    folder.mkdir()
    original = b"sex: M\r\nNote: free text\r\n"
    (folder / "context.txt").write_bytes(original)
    changed = fill_context_from_row(folder, {"record_id": "r", "age": "40", "sex": "F", "x": "y", "weight": " "})
    assert changed is True
    data = (folder / "context.txt").read_bytes()
    assert data.startswith(original)
    assert data == original + b"age: 40\r\n"
    # Idempotent: second call changes nothing.
    assert fill_context_from_row(folder, {"age": "40", "sex": "F"}) is False
    assert (folder / "context.txt").read_bytes() == data


def test_fill_uses_the_files_line_ending_and_adds_a_missing_final_newline(tmp_path: Path) -> None:
    lf = tmp_path / "lf"
    lf.mkdir()
    (lf / "context.txt").write_bytes(b"note: a")
    assert fill_context_from_row(lf, {"age": "7"}) is True
    assert (lf / "context.txt").read_bytes() == b"note: a\nage: 7\n"
    crlf = tmp_path / "crlf"
    crlf.mkdir()
    (crlf / "context.txt").write_bytes(b"note: a\r\nnote: b")
    assert fill_context_from_row(crlf, {"age": "7", "height": "170"}) is True
    assert (crlf / "context.txt").read_bytes() == b"note: a\r\nnote: b\r\nage: 7\r\nheight: 170\r\n"


def test_fill_never_changes_an_existing_value(tmp_path: Path) -> None:
    folder = tmp_path / "r"
    folder.mkdir()
    (folder / "context.txt").write_bytes(b"age: 61\n")
    assert fill_context_from_row(folder, {"age": "99"}) is False
    assert (folder / "context.txt").read_bytes() == b"age: 61\n"


def test_fill_does_not_open_the_file_when_the_row_has_nothing_to_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "r"
    folder.mkdir()
    (folder / "context.txt").write_bytes(b"x: y\n")
    opened: list[str] = []
    real = Path.read_bytes

    def spy(self: Path) -> bytes:
        opened.append(self.name)
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", spy)
    assert fill_context_from_row(folder, {"record_id": "r", "age": "", "diagnosis": "AF"}) is False
    assert opened == []


def test_fill_only_uses_patient_context_keys(tmp_path: Path) -> None:
    folder = tmp_path / "r"
    folder.mkdir()
    fill_context_from_row(folder, {"age": "1", "sex": "M", "height": "2", "weight": "3", "rhythm": "AF"})
    lines = (folder / "context.txt").read_text(encoding="utf-8").splitlines()
    assert {line.split(":")[0] for line in lines} <= set(PATIENT_CONTEXT_KEYS)
    assert len(lines) == 4


def test_fill_is_idempotent_over_tracked_records_csv(tmp_path: Path) -> None:
    """R1: no tracked records.csv row changes a tracked context.txt by a byte."""
    from ecgpipeline.paths import DATASETS_ROOT
    from evaluation.datasets import _read_records_csv

    checked = 0
    for dataset in sorted(DATASETS_ROOT.iterdir()):
        csv_path = dataset / "records.csv"
        if not csv_path.is_file():
            continue
        for row in _read_records_csv(csv_path):
            source = dataset / "records" / row["record_id"] / "context.txt"
            work = tmp_path / dataset.name / row["record_id"]
            work.mkdir(parents=True)
            before = b""
            if source.is_file():
                before = source.read_bytes()
                (work / "context.txt").write_bytes(before)
            assert fill_context_from_row(work, row) is False, (dataset.name, row["record_id"])
            after = (work / "context.txt").read_bytes() if (work / "context.txt").exists() else b""
            assert after == before
            checked += 1
    assert checked > 0


# --- import and validation -------------------------------------------------


def _zip(folder: Path, target: Path) -> Path:
    with zipfile.ZipFile(target, "w") as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(folder.parent).as_posix())
    return target


def test_import_fills_context_from_row_before_validation(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    folder = _dataset(src, context="note: hello\n", columns={"age": "55"})
    summary, _warnings = import_dataset(_zip(folder, tmp_path / "ok.zip"), root=tmp_path / "root")
    assert summary
    context = (tmp_path / "root" / DS / "records" / RECORD / "context.txt").read_text(encoding="utf-8")
    assert context == "note: hello\nage: 55\n"


def test_import_rejects_a_context_with_an_answer_key(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    folder = _dataset(src, context="age: 61\nOccluded_artery: LAD\n")
    with pytest.raises(DatasetImportError) as caught:
        import_dataset(_zip(folder, tmp_path / "bad.zip"), root=tmp_path / "root")
    assert caught.value.status == 400
    assert any("context.txt" in item.path for item in caught.value.errors)
    assert not (tmp_path / "root" / DS).exists()


@pytest.mark.parametrize(
    "line",
    [
        f"{MARK}_gt_key: x",  # nested label.json key
        f"{MARK}_top: x",  # top-level label.json key
        f"{MARK}_csv_col: x",  # records.csv column
        "Heart axis: normal",  # ground-truth key with a space
        "report: sinus",
    ],
)
def test_context_key_check_errors_on_label_and_csv_keys(tmp_path: Path, line: str) -> None:
    ds = _dataset(tmp_path, context=f"age: 61\n{line}\n")
    errors, _warnings = validate_dataset_dir(ds)
    assert [item for item in errors if item.path.endswith("context.txt")]


def test_context_key_check_allows_patient_agent_identifier_and_free_keys(tmp_path: Path) -> None:
    context = "age: 61\nsex: M\nheight: 170\nweight: 70\nfs: 250\nrecord_id: rec1\npatient_id: p1\nid: 4\nHistory: chest pain\n"
    ds = _dataset(tmp_path, context=context)
    errors, _warnings = validate_dataset_dir(ds)
    assert errors == []


def test_generic_words_warn_and_error_only_on_the_records_own_diagnosis(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    warn = _dataset(tmp_path / "a", context="Diagnosis: pending review\n")
    errors, warnings = validate_dataset_dir(warn)
    assert [item for item in warnings if item.path.endswith("context.txt")]
    assert not [item for item in errors if item.path.endswith("context.txt")]
    (tmp_path / "b").mkdir()
    own = _dataset(tmp_path / "b", context=f"Label: {MARK}_DX\n")
    errors, _warnings = validate_dataset_dir(own)
    assert [item for item in errors if item.path.endswith("context.txt")]


def test_every_ground_truth_key_is_rejected_in_context(tmp_path: Path) -> None:
    for key in sorted(GROUND_TRUTH_KEYS - {"patient_id", "diagnoses"}):
        ds = _dataset(tmp_path, context=f"{key}: x\n", name=f"d_{key}")
        errors, _warnings = validate_dataset_dir(ds)
        assert [item for item in errors if item.path.endswith("context.txt")], key


# --- migration writer ------------------------------------------------------


def test_migration_writer_fills_context_and_validated_written_fails_on_answer_key(tmp_path: Path) -> None:
    source = tmp_path / "source" / RECORD
    source.mkdir(parents=True)
    np.save(source / "signal.npy", np.arange(16, dtype=np.float64).reshape(2, 8))
    (source / "label.json").write_text(json.dumps(_label()), encoding="utf-8")
    (source / "context.txt").write_bytes(b"note: hi\r\n")
    move = dataset_migration.Move(
        dataset="ludb",
        record_id=RECORD,
        source=source,
        row={"record_id": RECORD, "age": "33", "sex": "F"},
        signal_id=f"dataset:ludb/{RECORD}",
        owners=(),
    )
    staging = tmp_path / "staging"
    written = dataset_migration._write_datasets(dataset_migration.Plan(moves=[move]), staging, only={"ludb"})
    assert written == ["ludb"]
    context = (staging / "ludb" / "records" / RECORD / "context.txt").read_bytes()
    assert context == b"note: hi\r\nage: 33\r\nsex: F\r\n"
    assert dataset_migration._validate_written(staging, ["ludb"]) == []
    (staging / "ludb" / "records" / RECORD / "context.txt").write_bytes(b"occluded_artery: LAD\n")
    problems = dataset_migration._validate_written(staging, ["ludb"])
    assert any("context.txt" in item for item in problems)
