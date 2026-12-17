"""STA-275: versioned tune / held-out split files, routes, and run recording."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from evaluation.splits import (
    MAX_SPLIT_COLUMN_VALUES,
    UNKNOWN_VALUE,
    SplitError,
    default_split_column,
    load_split,
    propose_split,
    resolve_payload,
    save_split,
    split_version,
    validate_split_payload,
)
from tests.evaluation.test_datasets import write_tiny_dataset

CHANNELS = ["I", "II"]
N_SAMPLES = 8


def _label(dataset: str, record_id: str) -> dict:
    return {
        "fs": 100,
        "n_samples": N_SAMPLES,
        "channels": CHANNELS,
        "dataset": dataset,
        "record_id": record_id,
        "diagnoses": [{"label": "STEMI"}],
    }


def _write_record(folder: Path, record_id: str, samples: np.ndarray) -> None:
    record = folder / "records" / record_id
    record.mkdir(parents=True, exist_ok=True)
    np.save(record / "signal.npy", samples)
    (record / "label.json").write_text(
        json.dumps(_label(folder.name, record_id)), encoding="utf-8",
    )
    (record / "context.txt").write_text("age: 40\n", encoding="utf-8")


def write_dataset(
    root: Path,
    name: str,
    rows: list[dict[str, str]],
    *,
    patient_id_column: str | None,
    split_field: str | None,
    samples_by_id: dict[str, np.ndarray] | None = None,
) -> Path:
    ds = root / name
    ds.mkdir(parents=True, exist_ok=True)
    (ds / "dataset.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "name": name,
                "title": name,
                "patient_id_column": patient_id_column,
                "split": {"field": split_field} if split_field else None,
            }
        ),
        encoding="utf-8",
    )
    columns = list(rows[0])
    lines = [",".join(columns)]
    for index, row in enumerate(rows):
        lines.append(",".join(row.get(col, "") for col in columns))
        record_id = row["record_id"]
        if samples_by_id and record_id in samples_by_id:
            samples = samples_by_id[record_id]
        else:
            samples = np.arange(16, dtype=np.float64).reshape(2, 8) + index
        _write_record(ds, record_id, samples)
    (ds / "records.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ds


def tree_digest(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def patch_roots(monkeypatch: pytest.MonkeyPatch, datasets: Path, splits: Path) -> None:
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("ecgpipeline.paths.SPLITS_ROOT", splits)
    monkeypatch.setattr("evaluation.splits.SPLITS_ROOT", splits)


def test_version_is_partition_content_hash(tmp_path: Path) -> None:
    left = split_version(["b", "a"], ["d", "c"])
    right = split_version(["a", "b"], ["c", "d"])
    assert left == right
    assert left.startswith("sp1-")
    assert len(left) == len("sp1-") + 12
    moved = split_version(["a"], ["b", "c", "d"])
    assert moved != left
    first = save_split("tiny", ["b", "a"], ["d", "c"], root=tmp_path, note="first")
    path = tmp_path / "tiny" / f"{first['version']}.json"
    before = path.read_bytes()
    mtime = path.stat().st_mtime_ns
    second = save_split("tiny", ["a", "b"], ["c", "d"], root=tmp_path, note="again")
    assert second["version"] == first["version"]
    assert second["note"] == "first"
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == mtime
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["tune"] = ["a"]
    payload["held_out"] = ["b", "c", "d"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SplitError, match="does not match"):
        validate_split_payload(json.loads(path.read_text(encoding="utf-8")), "tiny")
    with pytest.raises(SplitError, match="does not match"):
        load_split("tiny", first["version"], tmp_path, validate=True)


def test_saving_a_split_leaves_dataset_originals_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    datasets = tmp_path / "datasets"
    splits = tmp_path / "splits"
    write_tiny_dataset(datasets)
    patch_roots(monkeypatch, datasets, splits)
    from evaluation.datasets import DatasetStore

    store = DatasetStore(datasets)
    before = tree_digest(datasets / "tiny")
    save_split("tiny", ["rec-a"], ["rec-b"], root=splits, store=store)
    written = list(splits.rglob("*.json"))
    assert len(written) == 1
    assert written[0].relative_to(splits).as_posix().startswith("tiny/")
    assert not any(path.is_relative_to(datasets) for path in written)
    assert tree_digest(datasets / "tiny") == before


def test_propose_split_ptbxl_ludb_staff_and_unknown(tmp_path: Path) -> None:
    from evaluation.datasets import DatasetStore

    write_dataset(
        tmp_path,
        "ptb_xl",
        [
            {"record_id": "p1a", "patient_id": "1", "strat_fold": "9"},
            {"record_id": "p1b", "patient_id": "1", "strat_fold": "9"},
            {"record_id": "p2a", "patient_id": "2", "strat_fold": "10"},
            {"record_id": "p3a", "patient_id": "3", "strat_fold": "10"},
            {"record_id": "p4a", "patient_id": "4", "strat_fold": ""},
        ],
        patient_id_column="patient_id",
        split_field="strat_fold",
    )
    write_dataset(
        tmp_path,
        "ludb",
        [
            {"record_id": "10", "age": "79"},
            {"record_id": "11", "age": "40"},
        ],
        patient_id_column=None,
        split_field=None,
    )
    write_dataset(
        tmp_path,
        "staff_iii",
        [
            {"record_id": "s1a", "patient_id": "A", "phase": "pre"},
            {"record_id": "s1b", "patient_id": "A", "phase": "peak"},
            {"record_id": "s2a", "patient_id": "B", "phase": "pre"},
            {"record_id": "blank", "patient_id": "", "phase": "pre"},
        ],
        patient_id_column="patient_id",
        split_field=None,
    )
    store = DatasetStore(tmp_path)
    assert default_split_column(store, "ptb_xl") == "strat_fold"
    assert default_split_column(store, "ludb") == "record_id"
    assert default_split_column(store, "staff_iii") == "patient_id"
    ptb = propose_split(store, "ptb_xl", "strat_fold", ["10"])
    assert set(ptb["held_out"]) == {"p2a", "p3a"}
    assert "p1a" in ptb["tune"] and "p4a" in ptb["tune"]
    assert not any(item["code"] == "patient_in_both_sets" for item in ptb["warnings"])
    ludb = propose_split(store, "ludb", "record_id", ["10"])
    assert ludb["held_out"] == ["10"]
    assert ludb["tune"] == ["11"]
    staff = propose_split(store, "staff_iii", "patient_id", ["A"])
    assert set(staff["held_out"]) == {"s1a", "s1b"}
    assert "blank" in staff["tune"]
    unknown = propose_split(store, "staff_iii", "patient_id", [UNKNOWN_VALUE])
    assert unknown["held_out"] == ["blank"]
    assert "s1a" in unknown["tune"]
    from evaluation.splits import editor_columns

    default, columns = editor_columns(store, "ptb_xl")
    assert default == "strat_fold"
    by_name = {row["name"]: row for row in columns}
    unknown_chip = next(item for item in by_name["strat_fold"]["values"] if item["value"] == UNKNOWN_VALUE)
    assert unknown_chip["count"] == 1
    assert MAX_SPLIT_COLUMN_VALUES == 50
    assert editor_columns(store, "ludb")[0] == "record_id"
    assert editor_columns(store, "staff_iii")[0] == "patient_id"


def test_warnings_patient_both_demo_copy_and_unassigned(tmp_path: Path) -> None:
    from evaluation.datasets import DatasetStore

    datasets = tmp_path / "datasets"
    splits = tmp_path / "splits"
    shared = np.arange(16, dtype=np.float64).reshape(2, 8)
    write_dataset(
        datasets,
        "staff_iii",
        [
            {"record_id": "src", "patient_id": "A"},
            {"record_id": "other", "patient_id": "B"},
        ],
        patient_id_column="patient_id",
        split_field=None,
        samples_by_id={"src": shared, "other": shared + 1},
    )
    write_dataset(
        datasets,
        "demo",
        [
            {"record_id": "copy", "patient_id": "A"},
        ],
        patient_id_column="patient_id",
        split_field=None,
        samples_by_id={"copy": shared.copy()},
    )
    write_dataset(
        datasets,
        "split_me",
        [
            {"record_id": "a1", "patient_id": "P"},
            {"record_id": "a2", "patient_id": "P"},
            {"record_id": "b1", "patient_id": "Q"},
        ],
        patient_id_column="patient_id",
        split_field=None,
    )
    store = DatasetStore(datasets)
    both = save_split("split_me", ["a1"], ["a2"], root=splits, store=store)
    resolved = resolve_payload(store, {"split_me": both["version"]}, splits_root=splits)
    assert any(item["code"] == "patient_in_both_sets" for item in resolved["warnings"])
    demo = save_split("demo", [], ["copy"], root=splits, store=store)
    staff = save_split("staff_iii", ["src", "other"], [], root=splits, store=store)
    cross = resolve_payload(
        store,
        {"demo": demo["version"], "staff_iii": staff["version"]},
        splits_root=splits,
    )
    assert any(item["code"] == "content_hash_both_sets" for item in cross["warnings"])
    missing = save_split("split_me", ["a1"], ["a2"], root=splits, store=store)
    assigned = resolve_payload(store, {"split_me": missing["version"]}, splits_root=splits)
    assert assigned["sets"]["dataset:split_me/b1"] == "unassigned"
    assert assigned["counts"]["split_me"]["unassigned"] == 1
    assert assigned["counts"]["split_me"]["tune"] == 1
    assert assigned["counts"]["split_me"]["held_out"] == 1
    assert any(item["code"] == "unassigned" for item in assigned["warnings"])


def test_http_split_routes_and_idempotent_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import app

    datasets = tmp_path / "datasets"
    splits = tmp_path / "splits"
    write_tiny_dataset(datasets)
    patch_roots(monkeypatch, datasets, splits)
    client = TestClient(app)
    listed = client.get("/api/evaluation/datasets/tiny/splits")
    assert listed.status_code == 200
    body = listed.json()
    assert body["splits"] == []
    assert body["default_column"] == "record_id"
    assert any(row["name"] == "record_id" for row in body["columns"])
    proposed = client.post(
        "/api/evaluation/datasets/tiny/splits/propose",
        json={"column": "record_id", "held_out_values": ["rec-b"]},
    )
    assert proposed.status_code == 200
    assert proposed.json()["held_out"] == ["rec-b"]
    created = client.post(
        "/api/evaluation/datasets/tiny/splits",
        json={"tune": ["rec-a"], "held_out": ["rec-b"], "note": "hold b"},
    )
    assert created.status_code == 201
    version = created.json()["version"]
    path = splits / "tiny" / f"{version}.json"
    before = path.read_bytes()
    again = client.post(
        "/api/evaluation/datasets/tiny/splits",
        json={"tune": ["rec-b", "rec-a"], "held_out": ["rec-b"], "note": "nope"},
    )
    # rec-a and rec-b both in tune and rec-b in held_out → 400 overlap
    assert again.status_code == 400
    same = client.post(
        "/api/evaluation/datasets/tiny/splits",
        json={"tune": ["rec-a"], "held_out": ["rec-b"]},
    )
    assert same.status_code == 200
    assert same.json()["version"] == version
    assert path.read_bytes() == before
    resolved = client.post(
        "/api/evaluation/splits/resolve",
        json={"splits": {"tiny": version}},
    )
    assert resolved.status_code == 200
    assert resolved.json()["sets"]["dataset:tiny/rec-b"] == "held-out"
    overlap = client.post(
        "/api/evaluation/datasets/tiny/splits",
        json={"tune": ["rec-a"], "held_out": ["rec-a"]},
    )
    assert overlap.status_code == 400


def test_evaluation_splits_put_get_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import ui_preferences
    from app.main import app

    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(ui_preferences, "PREFERENCES_PATH", path)
    client = TestClient(app)
    saved = client.put(
        "/api/ui-preferences",
        json={"evaluation_splits": {"ptb_xl": "sp1-abcabcabcabc", "staff_iii": "sp1-defdefdefdef"}},
    )
    assert saved.status_code == 200
    assert saved.json()["evaluation_splits"] == {
        "ptb_xl": "sp1-abcabcabcabc",
        "staff_iii": "sp1-defdefdefdef",
    }
    loaded = client.get("/api/ui-preferences")
    assert loaded.json()["evaluation_splits"] == saved.json()["evaluation_splits"]
    kept = client.put("/api/ui-preferences", json={"builder_left_ratio": 0.2})
    assert kept.json()["evaluation_splits"] == saved.json()["evaluation_splits"]
