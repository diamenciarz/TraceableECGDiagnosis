"""STA-279: zip/folder import, HTTP/CLI, safety, format help, migration fixture."""

from __future__ import annotations

import io
import json
import stat
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ecgpipeline.signal_labels import LABEL_SCHEMA
from evaluation.dataset_import import (
    DEFAULT_DATASETS_MAX_UPLOAD_MB,
    DatasetImportError,
    _write_limited,
    import_dataset,
)
from evaluation.datasets import DATASET_LAYOUT, dataset_format_help, validate_dataset_dir
from tests.evaluation.test_datasets import N_SAMPLES, _label, write_tiny_dataset


def _patch_roots(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", root)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", root)


def _incoming_children(root: Path) -> list[Path]:
    incoming = root / ".incoming"
    if not incoming.is_dir():
        return []
    return [child for child in incoming.iterdir()]


def _zip_dir(folder: Path, dest: Path, *, wrap: bool = True) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w") as archive:
        for path in folder.rglob("*"):
            if not path.is_file():
                continue
            arc = path.relative_to(folder.parent if wrap else folder).as_posix()
            archive.write(path, arc)
    return dest


def _error_cases(tmp_path: Path) -> list[tuple[str, Path, str]]:
    cases: list[tuple[str, Path, str]] = []

    missing_json = tmp_path / "missing_json"
    ds = write_tiny_dataset(missing_json)
    (ds / "dataset.json").unlink()
    cases.append(("missing dataset.json", ds, "dataset.json"))

    invalid_json = tmp_path / "invalid_json"
    ds = write_tiny_dataset(invalid_json)
    (ds / "dataset.json").write_text("[]", encoding="utf-8")
    cases.append(("invalid dataset.json", ds, "dataset.json"))

    bad_name = tmp_path / "bad_name"
    ds = write_tiny_dataset(bad_name)
    payload = json.loads((ds / "dataset.json").read_text(encoding="utf-8"))
    payload["name"] = "bad name"
    (ds / "dataset.json").write_text(json.dumps(payload), encoding="utf-8")
    cases.append(("bad dataset name", ds, "dataset.json#name"))

    missing_csv = tmp_path / "missing_csv"
    ds = write_tiny_dataset(missing_csv)
    (ds / "records.csv").unlink()
    cases.append(("missing records.csv", ds, "records.csv"))

    no_record_id = tmp_path / "no_record_id"
    ds = write_tiny_dataset(no_record_id)
    (ds / "records.csv").write_text("age,sex\n40,M\n", encoding="utf-8")
    cases.append(("no record_id column", ds, "records.csv"))

    duplicate = tmp_path / "duplicate"
    ds = write_tiny_dataset(duplicate)
    (ds / "records.csv").write_text(
        "record_id,age,sex\nrec-a,40,M\nrec-a,41,F\nrec-b,,F\n",
        encoding="utf-8",
    )
    cases.append(("duplicate ids", ds, "records.csv"))

    row_without_folder = tmp_path / "row_without_folder"
    ds = write_tiny_dataset(row_without_folder)
    (ds / "records.csv").write_text(
        "record_id,age,sex\nrec-a,40,M\nrec-b,,F\nrec-c,1,M\n",
        encoding="utf-8",
    )
    cases.append(("row without folder", ds, "records/rec-c"))

    folder_without_row = tmp_path / "folder_without_row"
    ds = write_tiny_dataset(folder_without_row)
    extra = ds / "records" / "rec-extra"
    extra.mkdir()
    np.save(extra / "signal.npy", np.zeros((2, 8)))
    (extra / "label.json").write_text(json.dumps(_label("rec-extra")), encoding="utf-8")
    cases.append(("folder without row", ds, "records/rec-extra"))

    missing_npy = tmp_path / "missing_npy"
    ds = write_tiny_dataset(missing_npy)
    (ds / "records" / "rec-a" / "signal.npy").unlink()
    cases.append(("missing signal.npy", ds, "records/rec-a/signal.npy"))

    missing_label = tmp_path / "missing_label"
    ds = write_tiny_dataset(missing_label)
    (ds / "records" / "rec-a" / "label.json").unlink()
    cases.append(("missing label.json", ds, "records/rec-a/label.json"))

    not_2d = tmp_path / "not_2d"
    ds = write_tiny_dataset(not_2d)
    np.save(ds / "records" / "rec-a" / "signal.npy", np.zeros(8))
    cases.append(("signal.npy not 2-D", ds, "records/rec-a/signal.npy"))

    channel_mismatch = tmp_path / "channel_mismatch"
    ds = write_tiny_dataset(channel_mismatch)
    np.save(ds / "records" / "rec-a" / "signal.npy", np.zeros((3, 8)))
    cases.append(("channel count mismatch", ds, "records/rec-a/signal.npy"))

    label_error = tmp_path / "label_error"
    ds = write_tiny_dataset(label_error)
    raw = _label("rec-a")
    raw["ground_truth"] = {"events": [{"label": "late", "sample": N_SAMPLES}]}
    (ds / "records" / "rec-a" / "label.json").write_text(json.dumps(raw), encoding="utf-8")
    cases.append(
        (
            "label.json validator",
            ds,
            "records/rec-a/label.json#ground_truth.events[0].sample",
        )
    )

    missing_patient_col = tmp_path / "missing_patient_col"
    ds = write_tiny_dataset(missing_patient_col)
    payload = json.loads((ds / "dataset.json").read_text(encoding="utf-8"))
    payload["patient_id_column"] = "patient_id"
    (ds / "dataset.json").write_text(json.dumps(payload), encoding="utf-8")
    cases.append(("patient_id_column missing", ds, "dataset.json#patient_id_column"))

    missing_split = tmp_path / "missing_split"
    ds = write_tiny_dataset(missing_split)
    payload = json.loads((ds / "dataset.json").read_text(encoding="utf-8"))
    payload["split"] = {"field": "strat_fold"}
    (ds / "dataset.json").write_text(json.dumps(payload), encoding="utf-8")
    cases.append(("split.field missing", ds, "dataset.json#split.field"))

    return cases


def write_migration_output_fixture(root: Path) -> Path:
    """Tiny stand-in for STA-278 demo output. Never touches data/."""
    ds = root / "demo"
    ds.mkdir(parents=True)
    (ds / "dataset.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "name": "demo",
                "title": "Demo scenarios",
                "patient_id_column": "patient_id",
                "split": None,
                "derived_from": ["staff_iii"],
            }
        ),
        encoding="utf-8",
    )
    (ds / "records.csv").write_text(
        "record_id,patient_id,source_dataset,source_record,phase,occluded_artery\n"
        "039c,Demo_patient_A,staff_iii,039c,balloon,\n"
        "039b,Demo_patient_D,staff_iii,039b,balloon,RCA\n",
        encoding="utf-8",
    )
    for record_id, extra in (
        ("039c", "admission note A"),
        ("039b", "admission note D"),
    ):
        folder = ds / "records" / record_id
        folder.mkdir(parents=True)
        np.save(folder / "signal.npy", np.arange(16, dtype=np.float64).reshape(2, 8))
        payload = _label(record_id)
        payload["dataset"] = "demo"
        (folder / "label.json").write_text(json.dumps(payload), encoding="utf-8")
        (folder / "context.txt").write_text(
            f"age: 60\nsex: M\n\n{extra}\n",
            encoding="utf-8",
        )
    return ds


def test_dataset_format_help_is_generated_from_layout_and_schema() -> None:
    text = dataset_format_help()
    for rel, note in DATASET_LAYOUT:
        assert rel in text
        assert note in text
    keys = LABEL_SCHEMA["keys"]
    assert isinstance(keys, dict)
    for key in keys:
        assert key in text
    ground = LABEL_SCHEMA["types"]["ground_truth"]
    assert isinstance(ground, dict)
    for key in ground:
        assert key in text


def test_settings_max_upload_matches_default() -> None:
    from app.config import Settings

    assert DEFAULT_DATASETS_MAX_UPLOAD_MB == 2048
    assert Settings.model_fields["datasets_max_upload_mb"].default == DEFAULT_DATASETS_MAX_UPLOAD_MB


def test_valid_zip_imports_and_lists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    source = write_tiny_dataset(tmp_path / "src")
    archive = _zip_dir(source, tmp_path / "tiny.zip")
    _patch_roots(monkeypatch, datasets)
    from app.main import app

    client = TestClient(app)
    response = client.post(
        "/api/evaluation/datasets",
        files={"file": ("tiny.zip", archive.read_bytes(), "application/zip")},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["dataset"]["name"] == "tiny"
    assert body["dataset"]["records"] == 2
    assert any("age" in item["message"] for item in body["warnings"])
    listed = client.get("/api/evaluation/datasets")
    assert listed.status_code == 200
    names = [row["name"] for row in listed.json()["datasets"]]
    assert "tiny" in names
    assert listed.json()["format_help"] == dataset_format_help()
    assert (datasets / "tiny" / "dataset.json").is_file()
    assert _incoming_children(datasets) == []


def test_each_design_5_2_error_returns_400_and_leaves_no_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = tmp_path / "datasets"
    _patch_roots(monkeypatch, datasets)
    from app.main import app

    client = TestClient(app)
    missing: list[str] = []
    for label, folder, expected_path in _error_cases(tmp_path / "cases"):
        archive = _zip_dir(folder, tmp_path / "zips" / f"{folder.name}.zip")
        response = client.post(
            "/api/evaluation/datasets",
            files={"file": (f"{folder.name}.zip", archive.read_bytes(), "application/zip")},
        )
        if response.status_code != 400:
            missing.append(f"{label}: status {response.status_code} {response.text}")
            continue
        paths = [item["path"] for item in response.json().get("errors", [])]
        if expected_path not in paths:
            missing.append(f"{label}: expected {expected_path!r} in {paths}")
        dest = datasets / folder.name
        if dest.exists():
            missing.append(f"{label}: left {dest}")
        leftover = _incoming_children(datasets)
        if leftover:
            missing.append(f"{label}: leftover incoming {leftover}")
    assert missing == []


def test_existing_name_returns_409_without_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = tmp_path / "datasets"
    existing = write_tiny_dataset(datasets)
    original = (existing / "records" / "rec-a" / "label.json").read_text(encoding="utf-8")
    archive = _zip_dir(existing, tmp_path / "tiny.zip")
    _patch_roots(monkeypatch, datasets)
    from app.main import app

    client = TestClient(app)
    response = client.post(
        "/api/evaluation/datasets",
        files={"file": ("tiny.zip", archive.read_bytes(), "application/zip")},
    )
    assert response.status_code == 409
    paths = [item["path"] for item in response.json()["errors"]]
    assert "dataset.json#name" in paths
    assert (existing / "records" / "rec-a" / "label.json").read_text(encoding="utf-8") == original
    assert _incoming_children(datasets) == []


def test_zip_slip_and_absolute_paths_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = tmp_path / "datasets"
    _patch_roots(monkeypatch, datasets)
    from app.main import app

    client = TestClient(app)
    slip = tmp_path / "slip.zip"
    with zipfile.ZipFile(slip, "w") as archive:
        archive.writestr(zipfile.ZipInfo("../outside.txt"), "pwned")
    response = client.post(
        "/api/evaluation/datasets",
        files={"file": ("slip.zip", slip.read_bytes(), "application/zip")},
    )
    assert response.status_code == 400
    assert any("unsafe path" in item["message"] for item in response.json()["errors"])
    assert not (tmp_path / "outside.txt").exists()
    assert not (datasets / "outside.txt").exists()
    assert list(datasets.glob("tiny")) == []
    assert _incoming_children(datasets) == []

    absolute = tmp_path / "abs.zip"
    with zipfile.ZipFile(absolute, "w") as archive:
        archive.writestr(zipfile.ZipInfo("/tmp/evil.txt"), "pwned")
    response = client.post(
        "/api/evaluation/datasets",
        files={"file": ("abs.zip", absolute.read_bytes(), "application/zip")},
    )
    assert response.status_code == 400
    assert any("unsafe path" in item["message"] for item in response.json()["errors"])
    assert _incoming_children(datasets) == []

    link = tmp_path / "link.zip"
    info = zipfile.ZipInfo("records/rec-a/alias")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(link, "w") as archive:
        archive.writestr(info, "/tmp/target")
    response = client.post(
        "/api/evaluation/datasets",
        files={"file": ("link.zip", link.read_bytes(), "application/zip")},
    )
    assert response.status_code == 400
    assert any("symlink" in item["message"] for item in response.json()["errors"])
    assert _incoming_children(datasets) == []


def test_oversize_archive_is_rejected_from_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = tmp_path / "datasets"
    _patch_roots(monkeypatch, datasets)
    from app.config import settings
    from app.main import app

    monkeypatch.setattr(settings, "datasets_max_upload_mb", 1)
    blob = tmp_path / "big.zip"
    with zipfile.ZipFile(blob, "w") as archive:
        archive.writestr("pad.bin", "x" * (2 * 1024 * 1024))
    client = TestClient(app)
    response = client.post(
        "/api/evaluation/datasets",
        files={"file": ("big.zip", blob.read_bytes(), "application/zip")},
    )
    assert response.status_code == 413
    assert any("exceeds 1 MB" in item["message"] for item in response.json()["errors"])
    assert _incoming_children(datasets) == []
    assert list(datasets.iterdir()) == [] or all(
        child.name == ".incoming" for child in datasets.iterdir()
    )


def test_extract_counts_bytes_while_writing(tmp_path: Path) -> None:
    dest = tmp_path / "out.bin"
    with pytest.raises(DatasetImportError) as caught:
        _write_limited(io.BytesIO(b"x" * 50), dest, 0, 10)
    assert caught.value.status == 413
    assert any("exceeds" in item.message for item in caught.value.errors)


def test_warnings_do_not_block_import(tmp_path: Path) -> None:
    source = write_tiny_dataset(tmp_path / "src")
    raw = json.loads((source / "records" / "rec-a" / "label.json").read_text(encoding="utf-8"))
    raw["not_a_schema_key"] = True
    (source / "records" / "rec-a" / "label.json").write_text(json.dumps(raw), encoding="utf-8")
    dest_root = tmp_path / "datasets"
    summary, warnings = import_dataset(source, root=dest_root)
    assert summary["name"] == "tiny"
    messages = [item.message for item in warnings]
    assert any("age" in message and "rec-b" in message for message in messages)
    assert any("unknown key" in message for message in messages)
    assert (dest_root / "tiny").is_dir()
    assert _incoming_children(dest_root) == []


def test_migration_output_fixture_passes_the_same_validator(tmp_path: Path) -> None:
    ds = write_migration_output_fixture(tmp_path)
    errors, _warnings = validate_dataset_dir(ds)
    assert errors == []
    summary, warnings = import_dataset(ds, root=tmp_path / "datasets")
    assert summary["name"] == "demo"
    assert summary["records"] == 2
    assert any("occluded_artery" in item.message for item in warnings)
    assert errors == []


def test_cli_import_folder_and_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from ecgpipeline import cli

    datasets = tmp_path / "datasets"
    _patch_roots(monkeypatch, datasets)
    folder = write_tiny_dataset(tmp_path / "src")
    code = cli.main(["datasets", "import", str(folder), "--json"])
    out = capsys.readouterr().out
    assert code == 0, out
    payload = json.loads(out)
    assert payload["dataset"]["name"] == "tiny"

    other = tmp_path / "src2"
    ds = write_tiny_dataset(other)
    payload_json = json.loads((ds / "dataset.json").read_text(encoding="utf-8"))
    payload_json["name"] = "tiny2"
    (ds / "dataset.json").write_text(json.dumps(payload_json), encoding="utf-8")
    ds.rename(other / "tiny2")
    archive = _zip_dir(other / "tiny2", tmp_path / "tiny2.zip")
    code = cli.main(["datasets", "import", str(archive), "--json"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert json.loads(out)["dataset"]["name"] == "tiny2"


def test_http_rejects_non_zip_filename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_roots(monkeypatch, tmp_path / "datasets")
    from app.main import app

    client = TestClient(app)
    response = client.post(
        "/api/evaluation/datasets",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400
    assert any("zip" in item["message"] for item in response.json()["errors"])
