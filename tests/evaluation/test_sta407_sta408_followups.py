"""STA-407 and STA-408 follow-ups. Every fixture lives under tmp_path."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import app.signal_service  # noqa: F401  binds session_documents


def test_blank_allow_list_cells_are_missing_not_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    datasets = tmp_path / "datasets"
    folder = datasets / "fixture" / "records" / "rec1"
    folder.mkdir(parents=True)
    (datasets / "fixture" / "dataset.json").write_text(
        json.dumps({"schema": 1, "name": "fixture", "title": "Blank cells"}),
        encoding="utf-8",
    )
    (datasets / "fixture" / "records.csv").write_text(
        "record_id,age,sex,height,rhythm\nrec1,,,180,SecretDxLabel-uniq\n",
        encoding="utf-8",
    )
    (folder / "context.txt").write_text("age: 48\nsex: M\n", encoding="utf-8")
    (folder / "label.json").write_text(
        json.dumps({
            "fs": 100,
            "n_samples": 4,
            "channels": ["I", "II"],
            "diagnoses": [{"label": "SecretDxLabel-uniq"}],
        }),
        encoding="utf-8",
    )
    np.save(folder / "signal.npy", np.zeros((2, 4), dtype=np.float64))
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", datasets)

    from app.evaluation_job import record_context
    from symptom_detection.signal_eval import session_documents

    body = record_context("dataset:fixture/rec1")
    assert "age" not in body["metadata"]
    assert "sex" not in body["metadata"]
    assert body["metadata"]["height"] == {"known": True, "value": "180"}
    assert body["context_text"] == "age: 48\nsex: M\n"

    docs = session_documents("dataset:fixture/rec1", tmp_path, tmp_path)
    text = "\n".join(str(item.get("text") or "") for item in docs)
    assert "age: 48" in text
    assert "sex: M" in text
    # records.csv reaches the agent only through context.txt. The height cell is
    # copied there at import time (fill_context_from_row), not at read time.
    assert "180" not in text
    from evaluation.datasets import fill_context_from_row

    assert fill_context_from_row(folder, {"age": "", "sex": "", "height": "180"}) is True
    docs = session_documents("dataset:fixture/rec1", tmp_path, tmp_path)
    text = "\n".join(str(item.get("text") or "") for item in docs)
    assert "height: 180" in text
    assert "Age: unknown" not in text
    assert "Sex: unknown" not in text
    assert "SecretDxLabel-uniq" not in text
    assert "Rhythm:" not in text


def test_agent_context_allow_list_is_documented() -> None:
    from evaluation.datasets import dataset_format_help

    help_text = dataset_format_help()
    guide = Path("docs/reasoning_agent/REASONING_AGENT.md").read_text(encoding="utf-8")
    for word in ("age", "sex", "height", "weight"):
        assert word in help_text
        assert f"`{word}`" in guide
    assert "blank cell is missing" in help_text
    assert "blank cell is missing" in guide


def test_reading_dataset_paths_does_not_create_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import evaluation.common as common
    import evaluation.record_storage as storage

    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    datasets = tmp_path / "datasets"
    monkeypatch.setattr(common, "RAW_ROOT", raw)
    monkeypatch.setattr(common, "PROCESSED_ROOT", processed)
    monkeypatch.setattr(storage, "DATASETS_ROOT", datasets)
    before = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    raw_dir, proc_dir = common.dataset_dirs("staff_iii")
    root = storage.committed_dataset_root(proc_dir)
    assert raw_dir == raw / "staff_iii"
    assert proc_dir == processed / "staff_iii"
    assert root == datasets / "staff_iii" / "records"
    after = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    assert after == before
    assert not raw.exists()
    assert not processed.exists()
    assert not datasets.exists()
    assert not hasattr(common, "uploaded_ludb_record_ids")


def test_load_index_creates_the_processed_folder_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import evaluation.common as common
    import evaluation.record_storage as storage

    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    datasets = tmp_path / "datasets"
    monkeypatch.setattr(common, "RAW_ROOT", raw)
    monkeypatch.setattr(common, "PROCESSED_ROOT", processed)
    monkeypatch.setattr(storage, "DATASETS_ROOT", datasets)
    record = datasets / "ludb" / "records" / "99"
    record.mkdir(parents=True)
    (record / "label.json").write_text(
        json.dumps({
            "record_id": "99",
            "fs": 500,
            "n_samples": 8,
            "ground_truth": {"age": 28, "sex": "M"},
        }),
        encoding="utf-8",
    )
    raw_dir, proc_dir = common.dataset_dirs("ludb")
    assert not proc_dir.exists()
    index = common.load_index(proc_dir)
    assert proc_dir.is_dir()
    written = (proc_dir / "index.csv").read_text(encoding="utf-8")
    assert "99" in written
    assert list(index["record_id"].astype(str)) == ["99"]
    assert not raw_dir.exists()


def test_write_index_creates_the_processed_folder(tmp_path: Path) -> None:
    import evaluation.common as common

    processed = tmp_path / "processed" / "ludb"
    assert not processed.exists()
    path = common.write_index(processed, [{"record_id": "99", "fs": 500}])
    assert path == processed / "index.csv"
    assert path.is_file()
    assert "99" in path.read_text(encoding="utf-8")


def test_cutting_notebook_writes_cuts_outside_the_published_dataset() -> None:
    notebook = json.loads(
        Path("notebooks/evaluation/Cutting.ipynb").read_text(encoding="utf-8")
    )
    sources: list[str] = []
    for cell in notebook["cells"]:
        sources.append("".join(cell.get("source") or []))
        assert cell.get("outputs") in (None, [])
    text = "\n".join(sources)
    assert 'GENERATED_ROOT / "staff_iii_cuts"' in text
    assert "data/generated/staff_iii_cuts/" in text
    assert 'DATASETS_ROOT / "staff_iii" / "records"' not in text
    assert "data/datasets/staff_iii/records/" not in text
