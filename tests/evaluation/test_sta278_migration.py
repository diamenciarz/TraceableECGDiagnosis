"""STA-278: one-off migration of dataset patients into data/datasets, plus demo."""

from __future__ import annotations

import csv
import hashlib
import json
import shlex
import tarfile
from pathlib import Path

import numpy as np
import pytest

from evaluation.dataset_migration import MigrationRefused, migrate
from evaluation.datasets import validate_dataset_dir

CHANNELS = ["I", "II"]
N_SAMPLES = 8
FIXTURE_ACCEPT = ["staff_iii:missing_folder:039a"]
DIAGNOSES = [
    {"id": "sinus_rhythm", "label": "Sinus rhythm", "group": "Rhythm"},
    {"id": "left_axis_deviation", "label": "left axis deviation", "group": "Electric axis of the heart"},
    {"id": "complete_right_bundle_branch_block", "label": "Complete right bundle branch block", "group": "Conduction abnormalities"},
    {"id": "left_atrial_hypertrophy", "label": "Left atrial hypertrophy", "group": "Hypertrophies"},
    {"id": "scar_formation_inferior_wall", "label": "Scar formation: inferior wall", "group": "Ischemia"},
]


def _label(dataset: str, record_id: str, extra: dict | None = None) -> dict:
    payload = {
        "dataset": dataset,
        "record_id": record_id,
        "fs": 100,
        "n_samples": N_SAMPLES,
        "channels": list(CHANNELS),
        "subject": {"id": record_id},
    }
    if extra:
        payload.update(extra)
    return payload


def _write_record(folder: Path, dataset: str, record_id: str, seed: int, context: str, extra: dict | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    samples = np.arange(seed, seed + 16, dtype=np.float64).reshape(2, N_SAMPLES)
    np.save(folder / "signal.npy", samples)
    (folder / "label.json").write_text(
        json.dumps(_label(dataset, record_id, extra), indent=2) + "\n",
        encoding="utf-8",
    )
    if context:
        (folder / "context.txt").write_text(context, encoding="utf-8")


def _patient(patient_id: str, name: str, signal_ids: list[str], documents: list[dict] | None = None) -> dict:
    return {
        "id": patient_id,
        "name": name,
        "kind": "user",
        "signal_ids": signal_ids,
        "documents": documents or [],
    }


def build_fixture(
    tmp_path: Path,
    *,
    missing_signal: bool = False,
    bad_label: bool = False,
    duplicate: bool = False,
) -> dict[str, Path]:
    uploaded = tmp_path / "uploaded"
    processed = tmp_path / "processed"
    datasets = tmp_path / "datasets"
    backups = tmp_path / "backups"
    uploaded.mkdir()
    datasets.mkdir()
    staff_context = "age: 48\nsex: M\n"
    notes = {
        "Demo_patient_A": ("039c", "documents/demo-patient-a-admission.txt", "Admission note\nSudden chest pressure.\n"),
        "Demo_patient_B": ("077c", "documents/demo-patient-b-admission.txt", "Admission note\nAbdominal discomfort.\n"),
        "Demo_patient_C": ("096c", "documents/demo-patient-c-admission.txt", "Admission note\nTired for several days.\n"),
        "Demo_patient_D": ("039b", "documents/demo-patient-d-admission.txt", "Admission note\nHere for a planned check.\n"),
    }
    _write_record(uploaded / "ludb" / "99", "ludb", "99", 0, "age: 28\nsex: M\n")
    _write_record(uploaded / "ludb" / "1", "ludb", "1", 20, "age: 51\nsex: F\n")
    if bad_label:
        label_path = uploaded / "ludb" / "1" / "label.json"
        raw = json.loads(label_path.read_text(encoding="utf-8"))
        raw["ground_truth"] = {"events": [{"id": "late", "label": "late", "sample": N_SAMPLES}]}
        label_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    if missing_signal:
        missing = uploaded / "ludb" / "7"
        missing.mkdir(parents=True)
        (missing / "label.json").write_text(
            json.dumps(_label("ludb", "7"), indent=2) + "\n",
            encoding="utf-8",
        )
    _write_record(uploaded / "ptb_xl" / "00400_hr", "ptb_xl", "00400_hr", 40, "age: 38\nsex: F\n")
    _write_record(uploaded / "staff_iii" / "001a", "staff_iii", "001a", 60, staff_context)
    _write_record(uploaded / "staff_iii" / "004a", "staff_iii", "004a", 80, staff_context)
    for patient_id, (record_id, _note, _text) in notes.items():
        _write_record(uploaded / "staff_iii" / record_id, "staff_iii", record_id, 100 + len(record_id), staff_context)
    _write_record(
        uploaded / "Test1" / "10",
        "ludb",
        "10",
        140,
        "age: 79\nsex: F\n",
        extra={
            "diagnoses": DIAGNOSES,
            "delineation": {"II": {"R_peaks": [1, 3]}},
        },
    )
    _write_record(
        uploaded / "Clinic" / "keep",
        "clinic",
        "keep",
        160,
        "age: 70\nsex: F\n",
        extra={"diagnoses": [{"id": "own", "label": "Own note", "group": "Rhythm"}]},
    )
    for _patient_id, (_record_id, rel, text) in notes.items():
        path = uploaded / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    ludb_ids = ["uploaded:ludb/99", "uploaded:ludb/1"]
    if missing_signal:
        ludb_ids.append("uploaded:ludb/7")
    patients = [
        _patient("ludb", "LUDB", ludb_ids),
        _patient("ptb_xl", "PTB-XL", ["uploaded:ptb_xl/00400_hr"]),
        _patient("staff_iii", "STAFF III", ["uploaded:staff_iii/001a", "uploaded:staff_iii/004a"]),
        _patient("Test1", "Test1", ["uploaded:Test1/10"], [{
            "name": "cardiology-admission-note",
            "link": "documents/cardiology-admission-note.txt",
            "text_link": "documents/cardiology-admission-note.txt",
        }]),
        _patient("Clinic", "Clinic", ["uploaded:Clinic/keep"]),
        _patient("live", "live", ["uploaded:live/a1341283"]),
    ]
    for patient_id, (record_id, rel, _text) in notes.items():
        patients.append(_patient(patient_id, patient_id.replace("_", " "), [f"uploaded:staff_iii/{record_id}"], [{
            "name": "Admission note",
            "link": rel,
            "text_link": rel,
        }]))
    (uploaded / "documents" / "cardiology-admission-note.txt").write_text(
        "Cardiology admission.\n",
        encoding="utf-8",
    )
    (uploaded / "patients.json").write_text(
        json.dumps({"schema_version": 1, "patients": patients}, indent=2) + "\n",
        encoding="utf-8",
    )
    (processed / "ludb").mkdir(parents=True)
    ludb_rows = [
        "record_id,age,sex,npy",
        r"99,28,M,data\evaluation\processed\ludb\signals\99.npy",
        r"1,51,F,data\evaluation\processed\ludb\signals\1.npy",
    ]
    if duplicate:
        ludb_rows.insert(2, r"99,99,F,data\evaluation\processed\ludb\signals\99.npy")
    if missing_signal:
        ludb_rows.append(r"7,44,M,data\evaluation\processed\ludb\signals\7.npy")
    (processed / "ludb" / "index.csv").write_text("\n".join(ludb_rows) + "\n", encoding="utf-8")
    (processed / "ptb_xl").mkdir()
    (processed / "ptb_xl" / "index.csv").write_text(
        "record_id,patient_id,sex,age,strat_fold,npy\n"
        r"00400_hr,10987,female,38,3,data\evaluation\processed\ptb_xl\signals\00400_hr.npy" + "\n",
        encoding="utf-8",
    )
    (processed / "staff_iii").mkdir()
    (processed / "staff_iii" / "index.csv").write_text(
        "record_id,patient_id,phase,age,sex,occluded_artery,npy\n"
        r"039a,39,baseline_room,,,,data\evaluation\processed\staff_iii\signals\039a.npy" + "\n"
        "039b,39,baseline_cathlab,70,M,\n"
        "039c,39,inflation,48,M,LAD\n"
        "077c,77,inflation,55,M,RCA\n"
        "096c,96,inflation,76,M,LCX\n"
        "001a,1,baseline_room,60,F,\n"
        "004a,4,baseline_cathlab,62,M,\n",
        encoding="utf-8",
    )
    return {
        "root": tmp_path,
        "uploaded": uploaded,
        "processed": processed,
        "datasets": datasets,
        "backups": backups,
    }


def _printed_commands(message: str) -> list[str]:
    commands: list[str] = []
    resume = False
    for line in message.splitlines():
        if line.strip() == "Resume with:":
            resume = True
            continue
        if resume and line.strip().startswith("ecgpipeline "):
            commands.append(line.strip())
    return commands


def _run_printed(paths: dict[str, Path], commands: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from evaluation import dataset_migration as mod
    from ecgpipeline.cli import main

    monkeypatch.setattr(mod, "UPLOADED_ROOT", paths["uploaded"])
    monkeypatch.setattr(mod, "PROCESSED_ROOT", paths["processed"])
    monkeypatch.setattr(mod, "DATASETS_ROOT", paths["datasets"])
    monkeypatch.setattr(mod, "DATA_ROOT", paths["root"])
    for command in commands:
        assert main(shlex.split(command)[1:]) == 0, command


def _call(paths: dict[str, Path], **kwargs):
    return migrate(
        uploaded_root=paths["uploaded"],
        processed_root=paths["processed"],
        datasets_root=paths["datasets"],
        backup_root=paths["backups"],
        **kwargs,
    )


def _snapshot(root: Path, skip: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    skip_resolved = skip.resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if skip_resolved in path.resolve().parents or path.resolve() == skip_resolved:
            continue
        found[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def _hashes_under(root: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    if not root.exists():
        return found
    for path in sorted(root.rglob("*")):
        if path.is_file():
            found[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def test_dry_run_writes_only_the_backup_and_reports_the_mismatch(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path)
    before = _snapshot(paths["root"], paths["backups"])
    report = _call(paths, apply=False)
    after = _snapshot(paths["root"], paths["backups"])
    assert after == before
    tars = list(paths["backups"].glob("*.tar"))
    assert len(tars) == 1
    assert tars[0].stat().st_size > 0
    text = report["text"]
    assert "source folders 9 -> dataset records 13 (ludb 2, ptb_xl 1, staff_iii 6, demo 4)" in text
    assert "039a" in text
    assert "mismatch:" in text
    assert "--accept-mismatch staff_iii:missing_folder:039a" in text
    assert "dry-run: no dataset files written" in text
    assert not any(paths["datasets"].iterdir())
    removals = [item for item in report["label_removals"] if item["key"] == "diagnoses"]
    assert len(removals) == 1
    assert len(removals[0]["value"]) == 5
    assert "Sinus rhythm" in text
    assert "scar_formation_inferior_wall" in text or "Scar formation" in text


def test_apply_moves_dataset_records_and_leaves_other_patients(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path)
    source_hashes = {
        name: _hashes_under(paths["uploaded"] / name)
        for name in ("ludb", "ptb_xl", "staff_iii")
    }
    source_bytes = {}
    for record_id in ("039c", "077c", "096c", "039b"):
        folder = paths["uploaded"] / "staff_iii" / record_id
        source_bytes[record_id] = {
            "signal.npy": (folder / "signal.npy").read_bytes(),
            "label.json": (folder / "label.json").read_bytes(),
            "context.txt": (folder / "context.txt").read_text(encoding="utf-8"),
        }
    notes = {
        record_id: (paths["uploaded"] / f"documents/demo-patient-{letter}-admission.txt").read_text(encoding="utf-8")
        for record_id, letter in (("039c", "a"), ("077c", "b"), ("096c", "c"), ("039b", "d"))
    }
    clinic_before = (paths["uploaded"] / "Clinic" / "keep" / "label.json").read_bytes()
    test1_before = (paths["uploaded"] / "Test1" / "10" / "label.json").read_bytes()
    index_before = {
        name: (paths["processed"] / name / "index.csv").read_bytes()
        for name in ("ludb", "ptb_xl", "staff_iii")
    }
    _call(paths, apply=False)
    report = _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    assert report["action"] == "apply"
    assert report["counts"]["dataset_records"] == 13
    assert report["signal_ids"]["uploaded:ludb/99"] == "dataset:ludb/99"
    assert report["signal_ids"]["uploaded:staff_iii/039c"] == "dataset:demo/039c"
    assert report["patients"]["Demo_patient_A"] == "demo:Demo_patient_A"
    ludb_csv_bytes = (paths["datasets"] / "ludb" / "records.csv").read_bytes()
    assert b"\r" not in ludb_csv_bytes

    for name in ("ludb", "ptb_xl", "staff_iii", "demo"):
        errors, _warnings = validate_dataset_dir(paths["datasets"] / name)
        assert errors == [], (name, [(item.path, item.message) for item in errors])

    for name, hashes in source_hashes.items():
        copied = _hashes_under(paths["datasets"] / name / "records")
        assert copied == hashes
        assert not (paths["uploaded"] / name).exists()
    for name, blob in index_before.items():
        assert (paths["processed"] / name / "index.csv").read_bytes() == blob

    ludb_csv = (paths["datasets"] / "ludb" / "records.csv").read_text(encoding="utf-8")
    assert "npy" not in ludb_csv.splitlines()[0].split(",")
    assert "\\" not in ludb_csv
    staff_rows = list(csv.DictReader((paths["datasets"] / "staff_iii" / "records.csv").open(encoding="utf-8")))
    staff_ids = [row["record_id"] for row in staff_rows]
    assert "039a" not in staff_ids
    assert staff_ids == ["039b", "039c", "077c", "096c", "001a", "004a"]
    by_staff = {row["record_id"]: row for row in staff_rows}
    assert by_staff["039c"]["patient_id"] == "39"

    demo_rows = list(csv.DictReader((paths["datasets"] / "demo" / "records.csv").open(encoding="utf-8")))
    by_demo = {row["record_id"]: row for row in demo_rows}
    assert [row["record_id"] for row in demo_rows] == ["039c", "077c", "096c", "039b"]
    assert by_demo["039c"]["patient_id"] == "Demo_patient_A"
    assert by_demo["077c"]["patient_id"] == "Demo_patient_B"
    assert by_demo["096c"]["patient_id"] == "Demo_patient_C"
    assert by_demo["039b"]["patient_id"] == "Demo_patient_D"
    for row in demo_rows:
        assert row["source_dataset"] == "staff_iii"
        assert row["source_record"] == row["record_id"]
    manifest = json.loads((paths["datasets"] / "demo" / "dataset.json").read_text(encoding="utf-8"))
    assert manifest["derived_from"] == ["staff_iii"]
    assert manifest["split"] is None
    assert manifest["patient_id_column"] == "patient_id"
    for record_id, blobs in source_bytes.items():
        record = paths["datasets"] / "demo" / "records" / record_id
        assert (record / "signal.npy").read_bytes() == blobs["signal.npy"]
        assert (record / "label.json").read_bytes() == blobs["label.json"]
        context = (record / "context.txt").read_text(encoding="utf-8")
        assert context.startswith(blobs["context.txt"])
        assert notes[record_id] in context
        staff_copy = paths["datasets"] / "staff_iii" / "records" / record_id / "context.txt"
        assert staff_copy.read_bytes() == blobs["context.txt"].encode("utf-8")

    registry = json.loads((paths["uploaded"] / "patients.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in registry["patients"]}
    assert "ludb" not in by_id
    assert "ptb_xl" not in by_id
    assert "staff_iii" not in by_id
    for patient_id in ("Demo_patient_A", "Demo_patient_B", "Demo_patient_C", "Demo_patient_D"):
        assert patient_id not in by_id
    assert by_id["Clinic"]["signal_ids"] == ["uploaded:Clinic/keep"]
    assert by_id["live"]["signal_ids"] == ["uploaded:live/a1341283"]
    assert by_id["Test1"]["signal_ids"] == ["uploaded:Test1/10"]
    assert (paths["uploaded"] / "Clinic" / "keep" / "label.json").read_bytes() == clinic_before
    clinic_label = json.loads(clinic_before)
    assert clinic_label["diagnoses"][0]["label"] == "Own note"
    for letter in "abcd":
        assert not (paths["uploaded"] / "documents" / f"demo-patient-{letter}-admission.txt").exists()
    assert (paths["uploaded"] / "documents" / "cardiology-admission-note.txt").is_file()

    label = json.loads((paths["uploaded"] / "Test1" / "10" / "label.json").read_text(encoding="utf-8"))
    assert "diagnoses" not in label
    for key in ("fs", "n_samples", "channels", "dataset", "record_id", "subject", "delineation"):
        assert key in label
    assert not (paths["uploaded"] / "Test1" / "10" / "annotations.json").exists()
    with tarfile.open(Path(report["backup"]), "r") as tar:
        original = tar.extractfile("uploaded/Test1/10/label.json")
        assert original is not None
        assert original.read() == test1_before

    import app.signal_service  # noqa: F401  (binds annotations_document_for_signal)
    from symptom_detection.signal_eval import session_documents

    docs = session_documents("uploaded:Test1/10", paths["processed"], paths["uploaded"])
    assert docs
    assert all(item.get("name") != "annotations" and item.get("source") != "annotations" for item in docs)


def test_apply_refuses_without_a_prior_dry_run_and_backup_holds_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = build_fixture(tmp_path)
    with pytest.raises(MigrationRefused, match="dry run"):
        _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    assert (paths["uploaded"] / "patients.json").is_file()
    assert (paths["uploaded"] / "ludb" / "99" / "signal.npy").is_file()
    assert not any(paths["datasets"].iterdir())

    from evaluation import dataset_migration as mod

    state: dict[str, Path | None] = {"backup": None}
    real_backup = mod.write_backup
    real_text = mod._write_lf
    real_copy = mod._copy_bytes

    def backup(*args, **kwargs):
        path = real_backup(*args, **kwargs)
        assert path.is_file() and path.stat().st_size > 0
        state["backup"] = path
        return path

    def text(*args, **kwargs):
        assert state["backup"] is not None and state["backup"].is_file()
        return real_text(*args, **kwargs)

    def copy(*args, **kwargs):
        assert state["backup"] is not None and state["backup"].is_file()
        return real_copy(*args, **kwargs)

    monkeypatch.setattr(mod, "write_backup", backup)
    monkeypatch.setattr(mod, "_write_lf", text)
    monkeypatch.setattr(mod, "_copy_bytes", copy)
    _call(paths, apply=False)
    state["backup"] = None
    report = _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    assert state["backup"] is not None
    with tarfile.open(state["backup"], "r") as tar:
        names = tar.getnames()
    assert "patients.json" in names
    indexes = [name for name in names if name.endswith("index.csv")]
    assert len(indexes) == 3
    assert any(name.endswith("ludb/99/signal.npy") for name in names)
    assert any("staff_iii/039c/signal.npy" in name for name in names)
    assert any("ptb_xl/00400_hr/signal.npy" in name for name in names)
    assert report["action"] == "apply"


def test_apply_refuses_without_a_backup_made_in_this_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    from evaluation import dataset_migration as mod

    def missing_backup(*_args, **_kwargs):
        return paths["backups"] / "not-written.tar"

    monkeypatch.setattr(mod, "write_backup", missing_backup)
    with pytest.raises(MigrationRefused, match="backup made in the same run"):
        _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    assert (paths["uploaded"] / "ludb" / "99").is_dir()
    assert not (paths["datasets"] / "ludb").exists()


def test_apply_stops_on_mismatch_without_accept(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path)
    before = (paths["uploaded"] / "patients.json").read_bytes()
    _call(paths, apply=False)
    with pytest.raises(MigrationRefused, match="accept-mismatch") as raised:
        _call(paths, apply=True)
    assert raised.value.args[0].splitlines()[-1] == "--accept-mismatch staff_iii:missing_folder:039a"
    assert (paths["uploaded"] / "patients.json").read_bytes() == before
    assert (paths["uploaded"] / "ludb" / "99" / "signal.npy").is_file()
    assert not (paths["datasets"] / "ludb").exists()


def test_unlisted_mismatch_refuses_with_the_exact_flag_set(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path, bad_label=True)
    before = _snapshot(paths["root"], paths["backups"])
    _call(paths, apply=False)
    with pytest.raises(MigrationRefused) as raised:
        _call(paths, apply=True, accept_mismatch=["staff_iii:missing_folder:039a"])
    message = str(raised.value)
    assert "mismatch not accepted: ludb:invalid:1" in message
    assert message.splitlines()[-1] == (
        "--accept-mismatch ludb:invalid:1 --accept-mismatch staff_iii:missing_folder:039a"
    )
    assert _snapshot(paths["root"], paths["backups"]) == before
    assert (paths["uploaded"] / "ludb" / "1" / "label.json").is_file()
    assert not (paths["datasets"] / "ludb").exists()


def test_stale_accept_entry_refuses(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path)
    before = (paths["uploaded"] / "patients.json").read_bytes()
    _call(paths, apply=False)
    with pytest.raises(MigrationRefused) as raised:
        _call(paths, apply=True, accept_mismatch=[
            "staff_iii:missing_folder:039a",
            "ludb:duplicate:99",
        ])
    message = str(raised.value)
    assert "listed mismatch no longer occurs: ludb:duplicate:99" in message
    assert message.splitlines()[-1] == "--accept-mismatch staff_iii:missing_folder:039a"
    assert (paths["uploaded"] / "patients.json").read_bytes() == before
    assert not (paths["datasets"] / "ludb").exists()


def test_invalid_record_is_quarantined(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path, bad_label=True)
    source = paths["uploaded"] / "ludb" / "1"
    label_before = (source / "label.json").read_bytes()
    signal_before = (source / "signal.npy").read_bytes()
    _call(paths, apply=False)
    report = _call(paths, apply=True, accept_mismatch=[
        "ludb:invalid:1",
        "staff_iii:missing_folder:039a",
    ])
    assert report["action"] == "apply"
    assert (source / "label.json").read_bytes() == label_before
    assert (source / "signal.npy").read_bytes() == signal_before
    assert not (paths["datasets"] / "ludb" / "records" / "1").exists()
    ludb_ids = [
        row["record_id"]
        for row in csv.DictReader((paths["datasets"] / "ludb" / "records.csv").open(encoding="utf-8"))
    ]
    assert ludb_ids == ["99"]
    errors, _warnings = validate_dataset_dir(paths["datasets"] / "ludb")
    assert errors == []
    payload = json.loads((paths["datasets"] / Path(report["map"]).name).read_text(encoding="utf-8"))
    invalid = payload["invalid"]
    assert len(invalid) == 1
    assert invalid[0]["kind"] == "invalid"
    assert invalid[0]["dataset"] == "ludb"
    assert invalid[0]["record_id"] == "1"
    assert invalid[0]["accepted"] == "ludb:invalid:1"
    assert "sample 8 is at or past n_samples 8" in invalid[0]["message"]
    assert "records/1/label.json#ground_truth.events[0].sample" in invalid[0]["message"]
    registry = json.loads((paths["uploaded"] / "patients.json").read_text(encoding="utf-8"))
    ludb = next(item for item in registry["patients"] if item["id"] == "ludb")
    assert ludb["signal_ids"] == ["uploaded:ludb/1"]


def test_duplicate_record_keeps_the_first_row(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path, duplicate=True)
    _call(paths, apply=False)
    report = _call(paths, apply=True, accept_mismatch=[
        "ludb:duplicate:99",
        "staff_iii:missing_folder:039a",
    ])
    rows = list(csv.DictReader((paths["datasets"] / "ludb" / "records.csv").open(encoding="utf-8")))
    by_id = {row["record_id"]: row for row in rows}
    assert [row["record_id"] for row in rows] == ["99", "1"]
    assert by_id["99"]["age"] == "28"
    payload = json.loads((paths["datasets"] / Path(report["map"]).name).read_text(encoding="utf-8"))
    duplicate = next(item for item in payload["mismatches"] if item["kind"] == "duplicate")
    assert duplicate["dataset"] == "ludb"
    assert duplicate["record_id"] == "99"
    assert duplicate["kept"] == "first row"
    assert duplicate["accepted"] == "ludb:duplicate:99"
    assert "first row kept" in duplicate["message"]


def test_validation_error_stops_before_anything_is_removed(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path, bad_label=True)
    before = _snapshot(paths["root"], paths["backups"])
    _call(paths, apply=False)
    with pytest.raises(MigrationRefused) as raised:
        _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    message = str(raised.value)
    assert "ludb:invalid:1" in message
    assert message.splitlines()[-1] == (
        "--accept-mismatch ludb:invalid:1 --accept-mismatch staff_iii:missing_folder:039a"
    )
    after = _snapshot(paths["root"], paths["backups"])
    assert after == before
    assert (paths["uploaded"] / "ludb" / "1").is_dir()
    assert not (paths["datasets"] / "ludb").exists()
    assert not list(paths["datasets"].glob(".migration-*"))


def test_apply_twice_is_a_no_op(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    first = _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    assert first["action"] == "apply"
    second = _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    assert second["action"] == "noop"
    assert "nothing to do" in second["text"].lower()
    assert (paths["datasets"] / "ludb" / "records" / "99" / "signal.npy").is_file()
    registry = json.loads((paths["uploaded"] / "patients.json").read_text(encoding="utf-8"))
    assert {item["id"] for item in registry["patients"]} == {"Test1", "Clinic", "live"}


def test_missing_signal_stays_in_place_and_in_the_map(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path, missing_signal=True)
    _call(paths, apply=False)
    report = _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    assert any(item["signal_id"] == "uploaded:ludb/7" for item in report["missing"])
    assert "uploaded:ludb/7" in json.loads(
        (paths["datasets"] / next(paths["datasets"].glob("migration-*.json")).name).read_text(encoding="utf-8")
    )["missing"]
    assert (paths["uploaded"] / "ludb" / "7" / "label.json").is_file()
    assert not (paths["uploaded"] / "ludb" / "7" / "signal.npy").exists()
    registry = json.loads((paths["uploaded"] / "patients.json").read_text(encoding="utf-8"))
    ludb = next(item for item in registry["patients"] if item["id"] == "ludb")
    assert ludb["signal_ids"] == ["uploaded:ludb/7"]
    assert not (paths["datasets"] / "ludb" / "records" / "7").exists()
    ludb_ids = [
        row["record_id"]
        for row in csv.DictReader((paths["datasets"] / "ludb" / "records.csv").open(encoding="utf-8"))
    ]
    assert "7" not in ludb_ids
    assert "99" in ludb_ids


def test_moved_record_hits_the_content_hash_cache_and_paid_cache_stays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = build_fixture(tmp_path)
    paid = tmp_path / "paid-cache" / "legacy.json"
    paid.parent.mkdir()
    paid.write_bytes(b'{"signal_id":"uploaded:ludb/99","legacy":true}\n')
    paid_bytes = paid.read_bytes()
    _call(paths, apply=False)
    _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    assert paid.read_bytes() == paid_bytes

    import symptom_detection.delineation_cache as delin_mod
    from ecgpipeline.content_hash import signal_content_hash
    from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
    from symptom_detection.delineation_cache import (
        CACHE,
        SignalDelineationCache,
        clear_cache,
        get_cache,
        save_cache,
    )

    monkeypatch.setattr(delin_mod, "CACHE_DIR", tmp_path / "delineation-cache")
    clear_cache()
    npy = paths["datasets"] / "ludb" / "records" / "99" / "signal.npy"
    digest = signal_content_hash(npy)
    mtime = npy.stat().st_mtime
    strategy = "NeurokitDwt"
    computes = {"n": 0}

    def delineate(signal_id: str) -> SignalDelineationCache:
        entry = get_cache(signal_id, strategy, mtime, N_SAMPLES, content_hash=digest)
        if entry.beats:
            return entry
        computes["n"] += 1
        fresh = SignalDelineationCache(
            covered_ranges=[(0, N_SAMPLES)],
            beats=[HeartbeatRecord(beat_id=0, boundary=BeatBoundary(1, 4), leads={"II": {"R_peaks": 2}})],
            source_mtime=mtime,
            n_samples=N_SAMPLES,
        )
        save_cache(signal_id, strategy, fresh, content_hash=digest)
        return fresh

    first = delineate("dataset:ludb/99")
    assert first.beats
    assert computes["n"] == 1
    CACHE.clear()
    second = delineate("dataset:ludb/99")
    assert second.beats
    assert computes["n"] == 1
    CACHE.clear()
    # STA-422: the key also carries the label.json loading digest. The moved
    # record's old uploaded id has no label.json any more, so it reads as
    # ``ld1:none`` and keys apart from the migrated record: a miss, not a hit.
    third = delineate("uploaded:ludb/99")
    assert third.window_r_peaks(0, N_SAMPLES) == [2]
    assert computes["n"] == 2
    assert paid.read_bytes() == paid_bytes
    assert list(paid.parent.iterdir()) == [paid]
    for signal_id in ("dataset:ludb/99", "uploaded:ludb/99"):
        delin_mod.delete_delineation_files(signal_id)
    CACHE.clear()


def test_delete_failure_leaves_the_map_and_a_second_apply_finishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    from evaluation import dataset_migration as mod

    real_rmtree = mod.shutil.rmtree

    def fail_once(path, *args, **kwargs):
        if not fail_once.done and "uploaded" in Path(path).parts:
            fail_once.done = True
            raise OSError("sharing violation")
        return real_rmtree(path, *args, **kwargs)

    fail_once.done = False
    monkeypatch.setattr(mod.shutil, "rmtree", fail_once)
    with pytest.raises(MigrationRefused) as raised:
        _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    message = str(raised.value)
    assert "Stop the app" in message
    assert "ecgpipeline datasets migrate --dry-run" in message
    assert "still on disk:" in message
    assert "map:" in message
    maps = list(paths["datasets"].glob("migration-*.json"))
    assert len(maps) == 1
    assert (paths["datasets"] / "ludb" / "records" / "99" / "signal.npy").is_file()
    assert (paths["uploaded"] / "ludb" / "99").is_dir()
    monkeypatch.undo()
    commands = _printed_commands(message)
    assert commands == [
        "ecgpipeline datasets migrate --dry-run",
        "ecgpipeline datasets migrate --apply",
    ]
    _run_printed(paths, commands, monkeypatch)
    assert not (paths["uploaded"] / "ludb").exists()
    assert not (paths["uploaded"] / "ptb_xl").exists()
    assert not (paths["uploaded"] / "staff_iii").exists()
    assert (paths["datasets"] / "ludb" / "records" / "99" / "signal.npy").is_file()
    staff_header = (paths["datasets"] / "staff_iii" / "records.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "npy" not in staff_header.split(",")
    latest = json.loads(sorted(paths["datasets"].glob("migration-*.json"))[-1].read_text(encoding="utf-8"))
    assert latest["signal_ids"]["uploaded:staff_iii/039c"] == "dataset:demo/039c"
    assert latest["patients"]["Demo_patient_A"] == "demo:Demo_patient_A"


def test_post_migration_dry_run_skips_settled_mismatches_and_a_fixed_record_migrates(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path, bad_label=True)
    source = paths["uploaded"] / "ludb" / "1"
    signal_before = (source / "signal.npy").read_bytes()
    _call(paths, apply=False)
    _call(paths, apply=True, accept_mismatch=[
        "ludb:invalid:1",
        "staff_iii:missing_folder:039a",
    ])
    quiet = _call(paths, apply=False)
    assert "ludb: folders 1, index rows 2, moved 0, rows without a folder 0," in quiet["text"]
    assert "missing_folder" not in quiet["text"]
    assert "--accept-mismatch" not in quiet["text"]
    assert "still quarantined: ludb:1:" in quiet["text"]
    assert (source / "signal.npy").read_bytes() == signal_before
    assert not (paths["datasets"] / "ludb" / "records" / "1").exists()

    label_path = source / "label.json"
    raw = json.loads(label_path.read_text(encoding="utf-8"))
    raw.pop("ground_truth", None)
    label_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    planned = _call(paths, apply=False)
    assert "--accept-mismatch" not in planned["text"]
    assert "still quarantined" not in planned["text"]
    assert not (paths["uploaded"] / "ludb" / "99").exists()
    applied = _call(paths, apply=True, accept_mismatch=[])
    assert applied["action"] == "apply"
    assert not source.exists()
    copied = paths["datasets"] / "ludb" / "records" / "1" / "signal.npy"
    assert copied.read_bytes() == signal_before
    errors, _warnings = validate_dataset_dir(paths["datasets"] / "ludb")
    assert errors == []
    latest = sorted(paths["datasets"].glob("migration-*.json"))[-1]
    payload = json.loads(latest.read_text(encoding="utf-8"))
    assert payload["signal_ids"]["uploaded:ludb/99"] == "dataset:ludb/99"
    assert payload["signal_ids"]["uploaded:ludb/1"] == "dataset:ludb/1"
    assert not any(item.get("record_id") == "1" and item.get("kind") == "invalid" for item in payload["invalid"])
    ludb_ids = [
        row["record_id"]
        for row in csv.DictReader((paths["datasets"] / "ludb" / "records.csv").open(encoding="utf-8"))
    ]
    assert ludb_ids == ["99", "1"]
    ludb_header = (paths["datasets"] / "ludb" / "records.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "npy" not in ludb_header.split(",")


def test_migrated_ludb_record_loads_through_ground_truth_and_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    import ecgpipeline.paths as pathmod
    from delineation.delineation_models.GroundTruthLudb import resolve_ludb_record
    from symptom_detection.signal_catalog import list_signal_tree

    monkeypatch.setattr(pathmod, "DATASETS_ROOT", paths["datasets"])
    monkeypatch.setattr(pathmod, "UPLOADED_ROOT", paths["uploaded"])
    tree = list_signal_tree(paths["root"], paths["uploaded"], datasets_root=paths["datasets"])
    ids = {item["signal_id"] for item in tree["signals"]}
    assert "dataset:ludb/99" in ids
    assert "uploaded:ludb/99" not in ids
    listed = next(item for item in tree["signals"] if item["signal_id"] == "dataset:ludb/99")
    assert listed["relative_path"] == "datasets/ludb/records/99"
    assert tree["default_signal_id"] == "dataset:ptb_xl/00400_hr"
    matrix = np.load(paths["datasets"] / "ludb" / "records" / "99" / "signal.npy")
    signal = {
        "channels": {"I": matrix[0], "II": matrix[1]},
        "metadata": {"dataset": "ludb", "record_id": "99", "window_start_sample": 0},
    }
    ref, label, start = resolve_ludb_record(signal)
    assert start == 0
    assert ref.record_id == "99"
    assert ref.folder == paths["datasets"] / "ludb" / "records" / "99"
    assert label["record_id"] == "99"


def test_cli_wires_dry_run_and_refuses_apply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    paths = build_fixture(tmp_path)
    from evaluation import dataset_migration as mod
    from ecgpipeline.cli import main

    monkeypatch.setattr(mod, "UPLOADED_ROOT", paths["uploaded"])
    monkeypatch.setattr(mod, "PROCESSED_ROOT", paths["processed"])
    monkeypatch.setattr(mod, "DATASETS_ROOT", paths["datasets"])
    monkeypatch.setattr(mod, "DATA_ROOT", paths["root"])
    assert main([
        "datasets", "migrate", "--apply",
        "--accept-mismatch", "staff_iii:missing_folder:039a",
    ]) == 2
    assert main(["datasets", "migrate", "--dry-run"]) == 0
    assert "--accept-mismatch staff_iii:missing_folder:039a" in capsys.readouterr().out
    assert main([
        "datasets", "migrate", "--apply",
        "--accept-mismatch", "staff_iii:missing_folder:039a",
    ]) == 0
    errors, _warnings = validate_dataset_dir(paths["datasets"] / "demo")
    assert errors == []


def _interrupt_on_locked_ludb_record(paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> str:
    """Delete the first file of ludb/99, then raise a Windows file-lock error."""
    from evaluation import dataset_migration as mod

    real_rmtree = mod.shutil.rmtree

    def fail_locked(path, *args, **kwargs):
        folder = Path(path)
        if not fail_locked.done and folder.name == "99" and "uploaded" in folder.parts:
            fail_locked.done = True
            first = sorted(item for item in folder.iterdir() if item.is_file())[0]
            first.unlink()
            raise PermissionError(
                13,
                "The process cannot access the file because it is being used by another process",
                str(first),
            )
        return real_rmtree(path, *args, **kwargs)

    fail_locked.done = False
    monkeypatch.setattr(mod.shutil, "rmtree", fail_locked)
    with pytest.raises(MigrationRefused) as raised:
        _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    monkeypatch.undo()
    return str(raised.value)


def test_locked_partial_source_is_finished_by_the_printed_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    source = paths["uploaded"] / "ludb" / "99"
    published = paths["datasets"] / "ludb" / "records" / "99" / "signal.npy"
    message = _interrupt_on_locked_ludb_record(paths, monkeypatch)
    assert source.is_dir()
    assert not (source / "context.txt").is_file()
    assert (source / "signal.npy").is_file()
    assert published.is_file()
    before = published.read_bytes()
    commands = _printed_commands(message)
    assert commands[-1] == "ecgpipeline datasets migrate --apply"
    _run_printed(paths, commands, monkeypatch)
    assert not source.exists()
    assert published.read_bytes() == before
    assert not (paths["uploaded"] / "ludb").exists()


def test_changed_partial_source_names_the_manual_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    message = _interrupt_on_locked_ludb_record(paths, monkeypatch)
    source = paths["uploaded"] / "ludb" / "99"
    label = source / "label.json"
    label.write_bytes(label.read_bytes().replace(b"99", b"98", 1))
    from ecgpipeline.cli import main

    commands = _printed_commands(message)
    monkeypatch.setattr("evaluation.dataset_migration.UPLOADED_ROOT", paths["uploaded"])
    monkeypatch.setattr("evaluation.dataset_migration.PROCESSED_ROOT", paths["processed"])
    monkeypatch.setattr("evaluation.dataset_migration.DATASETS_ROOT", paths["datasets"])
    monkeypatch.setattr("evaluation.dataset_migration.DATA_ROOT", paths["root"])
    assert main(shlex.split(commands[0])[1:]) == 0
    assert main(shlex.split(commands[1])[1:]) == 2
    error = capsys.readouterr().err
    assert "label.json" in error
    assert "source differs" in error
    assert "Do not delete data/datasets" in error
    assert "backup tar" in error
    assert "Restore the source folder" in error
    latest = json.loads(sorted(paths["datasets"].glob("migration-*.json"))[-1].read_text(encoding="utf-8"))
    assert latest["backup"] in error
    assert source.is_dir()
    assert (paths["datasets"] / "ludb" / "records" / "99" / "signal.npy").is_file()


def _lock_ludb_99_after(
    paths: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    delete_names: list[str],
) -> MigrationRefused:
    """Delete named files in uploaded/ludb/99, then raise PermissionError winerror 32 on signal.npy."""
    from evaluation import dataset_migration as mod

    real_rmtree = mod.shutil.rmtree

    def fail_locked(path, *args, **kwargs):
        folder = Path(path)
        if not fail_locked.done and folder.name == "99" and "uploaded" in folder.parts:
            fail_locked.done = True
            for name in delete_names:
                target = folder / name
                if target.is_file():
                    target.unlink()
            locked = folder / "signal.npy"
            locked_error = PermissionError(
                13,
                "The process cannot access the file because it is being used by another process",
                str(locked),
            )
            locked_error.winerror = 32
            raise locked_error
        return real_rmtree(path, *args, **kwargs)

    fail_locked.done = False
    monkeypatch.setattr(mod.shutil, "rmtree", fail_locked)
    try:
        with pytest.raises(MigrationRefused) as raised:
            _call(paths, apply=True, accept_mismatch=list(FIXTURE_ACCEPT))
    finally:
        monkeypatch.undo()
    cause = raised.value.__cause__
    assert isinstance(cause, PermissionError)
    assert getattr(cause, "winerror", None) == 32
    return raised.value


def _finish_locked_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delete_names: list[str],
) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    source = paths["uploaded"] / "ludb" / "99"
    published = paths["datasets"] / "ludb" / "records" / "99" / "signal.npy"
    refused = _lock_ludb_99_after(paths, monkeypatch, delete_names)
    assert source.is_dir()
    assert (source / "signal.npy").is_file()
    for name in delete_names:
        assert not (source / name).exists()
    before = (source / "signal.npy").read_bytes()
    commands = _printed_commands(str(refused))
    assert commands[-1] == "ecgpipeline datasets migrate --apply"
    _run_printed(paths, commands, monkeypatch)
    assert not source.exists()
    assert not (paths["uploaded"] / "ludb").exists()
    assert published.is_file()
    assert published.read_bytes() == before


def test_label_json_removed_first_winerror_32_finishes_published_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    _finish_locked_partial(tmp_path, monkeypatch, ["label.json"])
    out = capsys.readouterr().out
    leftover = [line for line in out.splitlines() if line.startswith("leftover:")]
    removed = [line for line in out.splitlines() if line.startswith("removed:")]
    assert any("uploaded:ludb/99" in line for line in leftover)
    assert any(line.rstrip().endswith("/99") for line in removed)


def test_context_and_label_removed_winerror_32_finishes_published_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _finish_locked_partial(tmp_path, monkeypatch, ["context.txt", "label.json"])


def test_leftover_signal_differs_from_published_copy_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    source = paths["uploaded"] / "ludb" / "99"
    published = paths["datasets"] / "ludb" / "records" / "99" / "signal.npy"
    refused = _lock_ludb_99_after(paths, monkeypatch, ["context.txt", "label.json"])
    original = published.read_bytes()
    assert (source / "signal.npy").read_bytes() == original
    signal = source / "signal.npy"
    flipped = bytearray(signal.read_bytes())
    flipped[-1] = (flipped[-1] + 1) % 256
    signal.write_bytes(bytes(flipped))
    from ecgpipeline.cli import main

    commands = _printed_commands(str(refused))
    monkeypatch.setattr("evaluation.dataset_migration.UPLOADED_ROOT", paths["uploaded"])
    monkeypatch.setattr("evaluation.dataset_migration.PROCESSED_ROOT", paths["processed"])
    monkeypatch.setattr("evaluation.dataset_migration.DATASETS_ROOT", paths["datasets"])
    monkeypatch.setattr("evaluation.dataset_migration.DATA_ROOT", paths["root"])
    assert main(shlex.split(commands[0])[1:]) == 0
    assert main(shlex.split(commands[1])[1:]) == 2
    captured = capsys.readouterr()
    error = captured.err
    assert "leftover:" in captured.out
    assert "signal.npy" in captured.out
    assert "source differs" in error
    assert "published differs" not in error
    assert "signal.npy" in error
    assert "Restore the source folder" in error
    latest = json.loads(sorted(paths["datasets"].glob("migration-*.json"))[-1].read_text(encoding="utf-8"))
    assert latest["backup"] in error
    assert source.is_dir()
    assert (source / "signal.npy").read_bytes() != original
    assert published.read_bytes() == original


def test_stray_thumbs_db_is_named_on_the_source_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    source = paths["uploaded"] / "ludb" / "99"
    refused = _lock_ludb_99_after(paths, monkeypatch, ["context.txt"])
    (source / "Thumbs.db").write_bytes(b"stray")
    from ecgpipeline.cli import main

    commands = _printed_commands(str(refused))
    monkeypatch.setattr("evaluation.dataset_migration.UPLOADED_ROOT", paths["uploaded"])
    monkeypatch.setattr("evaluation.dataset_migration.PROCESSED_ROOT", paths["processed"])
    monkeypatch.setattr("evaluation.dataset_migration.DATASETS_ROOT", paths["datasets"])
    monkeypatch.setattr("evaluation.dataset_migration.DATA_ROOT", paths["root"])
    assert main(shlex.split(commands[0])[1:]) == 0
    assert main(shlex.split(commands[1])[1:]) == 2
    error = capsys.readouterr().err
    assert "Thumbs.db" in error
    assert "source differs" in error
    assert "published differs" not in error
    assert source.is_dir()
    assert (source / "Thumbs.db").is_file()


def test_published_copy_differs_from_map_names_published_side(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    source = paths["uploaded"] / "ludb" / "99"
    published = paths["datasets"] / "ludb" / "records" / "99" / "signal.npy"
    refused = _lock_ludb_99_after(paths, monkeypatch, ["label.json"])
    original = published.read_bytes()
    assert (source / "signal.npy").read_bytes() == original
    flipped = bytearray(original)
    flipped[-1] = (flipped[-1] + 1) % 256
    published.write_bytes(bytes(flipped))
    from ecgpipeline.cli import main

    commands = _printed_commands(str(refused))
    monkeypatch.setattr("evaluation.dataset_migration.UPLOADED_ROOT", paths["uploaded"])
    monkeypatch.setattr("evaluation.dataset_migration.PROCESSED_ROOT", paths["processed"])
    monkeypatch.setattr("evaluation.dataset_migration.DATASETS_ROOT", paths["datasets"])
    monkeypatch.setattr("evaluation.dataset_migration.DATA_ROOT", paths["root"])
    assert main(shlex.split(commands[0])[1:]) == 0
    assert main(shlex.split(commands[1])[1:]) == 2
    error = capsys.readouterr().err
    assert "published differs" in error
    assert "source differs" not in error
    assert "signal.npy" in error
    assert "Restore the published file signal.npy" in error
    assert "not the source folder" in error
    assert "Restore the source folder" not in error
    latest = json.loads(sorted(paths["datasets"].glob("migration-*.json"))[-1].read_text(encoding="utf-8"))
    assert latest["backup"] in error
    assert source.is_dir()
    assert (source / "signal.npy").read_bytes() == original
    assert published.read_bytes() != original


def test_extra_published_file_tells_you_to_remove_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    paths = build_fixture(tmp_path)
    _call(paths, apply=False)
    source = paths["uploaded"] / "ludb" / "99"
    published_dir = paths["datasets"] / "ludb" / "records" / "99"
    refused = _lock_ludb_99_after(paths, monkeypatch, ["label.json"])
    extra = published_dir / "stray.txt"
    extra.write_text("extra\n", encoding="utf-8")
    from ecgpipeline.cli import main

    commands = _printed_commands(str(refused))
    monkeypatch.setattr("evaluation.dataset_migration.UPLOADED_ROOT", paths["uploaded"])
    monkeypatch.setattr("evaluation.dataset_migration.PROCESSED_ROOT", paths["processed"])
    monkeypatch.setattr("evaluation.dataset_migration.DATASETS_ROOT", paths["datasets"])
    monkeypatch.setattr("evaluation.dataset_migration.DATA_ROOT", paths["root"])
    assert main(shlex.split(commands[0])[1:]) == 0
    assert main(shlex.split(commands[1])[1:]) == 2
    error = capsys.readouterr().err
    assert "Remove the extra published file stray.txt" in error
    assert "data/datasets/ludb/records/99/" in error
    assert "Do not delete data/datasets" in error
    assert "Restore the published file stray.txt" not in error
    assert extra.is_file()
    assert source.is_dir()


def test_appending_a_staff_record_does_not_keep_the_path_column(tmp_path: Path) -> None:
    paths = build_fixture(tmp_path)
    label_path = paths["uploaded"] / "staff_iii" / "001a" / "label.json"
    raw = json.loads(label_path.read_text(encoding="utf-8"))
    raw["ground_truth"] = {"events": [{"id": "late", "label": "late", "sample": N_SAMPLES}]}
    label_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    _call(paths, apply=False)
    _call(paths, apply=True, accept_mismatch=[
        "staff_iii:invalid:001a",
        "staff_iii:missing_folder:039a",
    ])
    assert not (paths["datasets"] / "staff_iii" / "records" / "001a").exists()
    raw.pop("ground_truth")
    label_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    _call(paths, apply=False)
    applied = _call(paths, apply=True, accept_mismatch=[])
    assert applied["action"] == "apply"
    header = (paths["datasets"] / "staff_iii" / "records.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "npy" not in header.split(",")
    ids = [
        row["record_id"]
        for row in csv.DictReader((paths["datasets"] / "staff_iii" / "records.csv").open(encoding="utf-8"))
    ]
    assert "001a" in ids
    errors, _warnings = validate_dataset_dir(paths["datasets"] / "staff_iii")
    assert errors == []


def test_run_one_raises_when_the_ludb_record_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import ecgpipeline.paths as pathmod
    import evaluation.delineation_experiments as experiments

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(pathmod, "DATASETS_ROOT", empty)
    monkeypatch.setattr(pathmod, "UPLOADED_ROOT", empty)
    monkeypatch.setattr(experiments, "DATASETS_ROOT", empty)
    with pytest.raises(FileNotFoundError, match="25"):
        experiments.run_one(
            "25",
            experiments.Condition(name="gt", delineator="GroundTruthLudb", offset_ms=0, seed=None),
            detector=None,
            graph_run_path=tmp_path / "Graph.graphml",
            delineator=None,
        )


def test_run_one_keeps_loaded_labels_when_evaluate_recording_raises_file_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ecgpipeline.paths as pathmod
    import evaluation.delineation_experiments as experiments
    import symptom_detection.evaluate_recording as recording

    datasets = tmp_path / "datasets"
    folder = datasets / "ludb" / "records" / "25"
    folder.mkdir(parents=True)
    diagnoses = [{"id": "sinus_rhythm", "label": "Sinus rhythm", "group": "Rhythm"}]
    label = {
        "dataset": "ludb",
        "record_id": "25",
        "fs": 500,
        "n_samples": 8,
        "channels": ["I", "II"],
        "diagnoses": diagnoses,
    }
    (folder / "label.json").write_text(json.dumps(label), encoding="utf-8")
    np.save(folder / "signal.npy", np.zeros((2, 8)))
    uploaded = tmp_path / "empty-uploaded"
    uploaded.mkdir()
    monkeypatch.setattr(pathmod, "DATASETS_ROOT", datasets)
    monkeypatch.setattr(pathmod, "UPLOADED_ROOT", uploaded)
    monkeypatch.setattr(experiments, "DATASETS_ROOT", datasets)

    def boom(*_args, **_kwargs):
        raise FileNotFoundError("locked inside evaluate_recording")

    monkeypatch.setattr(recording, "evaluate_recording", boom)

    def forbid_legacy(*_args, **_kwargs):
        raise AssertionError("legacy load_processed_record must not replace loaded labels")

    monkeypatch.setattr("evaluation.common.load_processed_record", forbid_legacy)
    row = experiments.run_one(
        "25",
        experiments.Condition(name="gt", delineator="GroundTruthLudb", offset_ms=0, seed=None),
        detector=None,
        graph_run_path=tmp_path / "Graph.graphml",
        delineator=None,
    )
    assert str(row["error"]).startswith("FileNotFoundError:")
    assert row["ludb_diagnoses"] == diagnoses
