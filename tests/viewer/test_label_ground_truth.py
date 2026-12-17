"""Ground truth stays in label.json. Reasoning sees context.txt only."""

from __future__ import annotations

import json
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from symptom_detection.delineation_cache import (
    SignalDelineationCache,
    cache_key,
    clear_cache,
)
from symptom_detection.delineation_cache import CACHE as DELINEATION_MEM
from app.patient_assignment_cache import save_assignment_cache
from app.patients import write_recording_label_and_context
from app.reasoning_cache import clear_reasoning_cache
from symptom_detection.rule_cache import (
    clear_rule_cache,
    get_rule_cache,
    patient_values_key,
    run_key_from_graph_path,
    save_rule_cache,
)
from evaluation.common import (
    UPLOADED_CONTEXT_FILENAME,
    UPLOADED_CONTEXT_ORIGINAL_FILENAME,
    UPLOADED_LABEL_FILENAME,
    convert_ptbxl_record,
    convert_staff_record,
    migrate_dataset_label_layout,
    save_processed_recording,
)
from evaluation.ptbxl_eval import (
    _ecg_id_from_labels,
    _is_norm,
    attach_stadium2,
    present_scp,
    stadiums,
)
from evaluation.viewer_labels import (
    viewer_ludb_payload,
    viewer_ptbxl_payload,
    viewer_staff_payload,
)
from kb.qualifier_context import GROUND_TRUTH_KEYS
from symptom_detection.beat_ir import BeatBoundary, HeartbeatRecord
from symptom_detection.delineation_runtime import resolve_strategy_name

LEADS = ["V1", "V2", "V3", "V4", "V5", "V6", "I", "II", "III", "aVR", "aVL", "aVF"]

# Long annotation strings match anywhere in the reasoning input. A short string
# or a number matches only as a field: the label key together with its value.
# A bare number is not a hit (window bounds and beat indexes collide with it).
_LONG = 8

_AGE_991_TOKEN = re.compile(r"(?<![0-9A-Za-z_.])991(?![0-9A-Za-z_.])")


def _assert_context_has_no_ground_truth(text: str, secrets: list[str]) -> None:
    for line in text.splitlines():
        key, sep, _value = line.partition(":")
        if sep:
            assert key.strip().lower() not in {item.lower() for item in GROUND_TRUTH_KEYS}
            assert key.strip().lower() != "documents"
    for secret in secrets:
        assert secret not in text


def _read_pair(folder: Path) -> tuple[dict, str]:
    label = json.loads((folder / UPLOADED_LABEL_FILENAME).read_text(encoding="utf-8"))
    context = (folder / UPLOADED_CONTEXT_FILENAME).read_text(encoding="utf-8")
    return label, context


def test_writers_keep_ground_truth_out_of_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.record_storage.DATASETS_ROOT", datasets)

    def _record_folder(dataset: str, record_id: str) -> Path:
        return datasets / dataset / "records" / record_id
    signal = np.zeros((12, 8), dtype=np.float64)
    secrets = [
        "cardiologist-report-secret-xyz",
        "left axis deviation",
        "acute (stadium I)",
        "evolving (stadium II)",
        "ludb-report-secret",
        "nurse-secret-id",
        "staff-report-secret",
        "balloon-secret-event",
        "uploaded-report-secret",
        "axis-upload-secret",
    ]

    ptb = viewer_ptbxl_payload(
        record_id="ptb1",
        fs=100,
        n_samples=8,
        channels=LEADS,
        age=64,
        sex=1,
        sex_label="female",
        report="cardiologist-report-secret-xyz",
        heart_axis="LAD",
        infarction_stadium1="Stadium I",
        infarction_stadium2="Stadium II",
        validated_by_human=True,
        strat_fold=9,
        scp_codes={"AMI": 100},
    )
    assert "subject" not in ptb
    assert ptb["ground_truth"]["report"] == "cardiologist-report-secret-xyz"
    assert ptb["ground_truth"]["heart_axis"] == "left axis deviation"
    assert ptb["ground_truth"]["human_validated"] == "yes"
    assert ptb["ground_truth"]["strat_fold"] == 9
    assert ptb["diagnoses"]
    save_processed_recording(tmp_path / "processed" / "ptb_xl", "ptb1", signal, ptb)
    label, context = _read_pair(_record_folder("ptb_xl", "ptb1"))
    assert "subject" not in label
    assert label["ground_truth"]["report"] == "cardiologist-report-secret-xyz"
    assert label["ground_truth"]["strat_fold"] == 9
    assert label["diagnoses"][0]["id"] == "AMI"
    assert "age: 64" in context
    assert "sex: female" in context
    _assert_context_has_no_ground_truth(context, secrets)

    ludb = viewer_ludb_payload(
        record_id="ludb1",
        fs=100,
        n_samples=8,
        channels=LEADS,
        age=51,
        sex="male",
        diagnoses=[{"label": "ludb-dx-secret"}],
        delineation={"II": {"R_peaks": [424242]}},
        extra_subject={"height": "180", "report": "ludb-report-secret", "nurse": "nurse-secret-id"},
    )
    save_processed_recording(tmp_path / "processed" / "ludb", "ludb1", signal, ludb)
    label, context = _read_pair(_record_folder("ludb", "ludb1"))
    assert "subject" not in label
    assert label["delineation"]["II"]["R_peaks"] == [424242]
    assert "delineation" not in label.get("ground_truth", {})
    assert label["ground_truth"]["report"] == "ludb-report-secret"
    assert label["ground_truth"]["nurse"] == "nurse-secret-id"
    assert label["diagnoses"][0]["label"] == "ludb-dx-secret"
    assert "age: 51" in context
    assert "height: 180" in context
    _assert_context_has_no_ground_truth(context, secrets)
    assert "424242" not in context

    staff = viewer_staff_payload(
        record_id="staff1",
        fs=100,
        n_samples=8,
        channels=LEADS,
        age=70,
        sex="male",
        events=[{"id": "e1", "label": "balloon-secret-event", "sample": 3}],
        header_comments=["# report: staff-report-secret", "# height: 171"],
    )
    save_processed_recording(tmp_path / "processed" / "staff_iii", "staff1", signal, staff)
    label, context = _read_pair(_record_folder("staff_iii", "staff1"))
    assert "subject" not in label
    assert "events" not in label
    assert label["ground_truth"]["events"][0]["label"] == "balloon-secret-event"
    assert label["ground_truth"]["report"] == "staff-report-secret"
    assert "age: 70" in context
    assert "height: 171" in context
    _assert_context_has_no_ground_truth(context, secrets)

    manual = tmp_path / "manual"
    write_recording_label_and_context(
        manual / UPLOADED_LABEL_FILENAME,
        manual / UPLOADED_CONTEXT_FILENAME,
        manual / UPLOADED_CONTEXT_ORIGINAL_FILENAME,
        {
            "fs": 100,
            "channels": ["II"],
            "patient_id": "upload-patient-secret",
            "is_norm": False,
            "phase": "upload-phase-secret",
            "subject": {
                "age": "70",
                "sex": "female",
                "report": "uploaded-report-secret",
                "human_validated": "validated-upload-secret",
                "patient_id": "upload-subject-patient-secret",
                "is_norm": True,
                "phase": "upload-subject-phase-secret",
            },
        },
        context_filename="note.txt",
        context_bytes=(
            b"age 70\nheart_axis: axis-upload-secret\n"
            b"patient_id: upload-context-patient-secret\n"
            b"is_norm: upload-context-norm-secret\n"
            b"phase: upload-context-phase-secret\n"
        ),
    )
    label, context = _read_pair(manual)
    assert "age 70" in context
    assert "age: 70" in context
    assert "sex: female" in context
    assert "heart_axis: axis-upload-secret" in context
    assert "patient_id: upload-context-patient-secret" in context
    assert "is_norm: upload-context-norm-secret" in context
    assert "phase: upload-context-phase-secret" in context
    assert label["ground_truth"]["report"] == "uploaded-report-secret"
    assert label["ground_truth"]["patient_id"] == "upload-patient-secret"
    assert label["ground_truth"]["is_norm"] is False
    assert label["ground_truth"]["phase"] == "upload-phase-secret"
    assert "patient_id" not in label
    assert "is_norm" not in label
    assert "phase" not in label
    assert "subject" not in label
    for secret in (
        "uploaded-report-secret",
        "upload-patient-secret",
        "upload-phase-secret",
        "upload-subject-patient-secret",
        "upload-subject-phase-secret",
        "validated-upload-secret",
    ):
        assert secret not in context


def _old_layout_recording(folder: Path) -> None:
    folder.mkdir(parents=True)
    payload = {
        "fs": 100,
        "channels": ["II"],
        "record_id": folder.name,
        "subject": {
            "age": 43,
            "sex": "male",
            "report": "migrate-report-secret",
            "heart_axis": "migrate-axis-secret",
            "human_validated": "migrate-validated-secret",
            "infarct_stage": "migrate-stage-secret",
            "strat_fold": "migrate-fold-secret",
            "nurse": "migrate-nurse-secret",
            "is_norm": False,
            "phase": "migrate-phase-secret",
        },
        "events": [{"label": "migrate-event-secret", "sample": 4}],
        "regions": [{"label": "migrate-region-secret", "start_sample": 0, "end_sample": 8}],
        "territories": [{"artery": "MIGRATEARTERY", "start_sample": 0, "end_sample": 8}],
        "patient_id": "migrate-patient-secret",
        "is_norm": False,
        "diagnoses": [{"id": "AMI", "label": "migrate-dx-secret"}],
        "delineation": {"II": {"R_peaks": [424242]}},
    }
    (folder / UPLOADED_LABEL_FILENAME).write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    leaked = (
        "age: 43\n"
        "heart_axis: leaked-axis-secret\n"
        "patient_id: leaked-patient-secret\n"
        "is_norm: leaked-is-norm-secret\n"
        "phase: leaked-phase-secret\n"
        "chest pain on exertion\n"
    )
    (folder / UPLOADED_CONTEXT_FILENAME).write_text(leaked, encoding="utf-8")
    (folder / UPLOADED_CONTEXT_ORIGINAL_FILENAME).write_text(leaked, encoding="utf-8")


def _assert_migrated(folder: Path) -> None:
    label, context = _read_pair(folder)
    original = (folder / UPLOADED_CONTEXT_ORIGINAL_FILENAME).read_text(encoding="utf-8")
    assert "subject" not in label
    assert "events" not in label
    assert "regions" not in label
    assert "territories" not in label
    truth = label["ground_truth"]
    assert truth["report"] == "migrate-report-secret"
    assert truth["heart_axis"] == "migrate-axis-secret"
    assert truth["human_validated"] == "migrate-validated-secret"
    assert truth["infarct_stage"] == "migrate-stage-secret"
    assert truth["strat_fold"] == "migrate-fold-secret"
    assert truth["nurse"] == "migrate-nurse-secret"
    assert truth["events"][0]["label"] == "migrate-event-secret"
    assert truth["regions"][0]["label"] == "migrate-region-secret"
    assert truth["territories"][0]["artery"] == "MIGRATEARTERY"
    assert truth["patient_id"] == "migrate-patient-secret"
    assert truth["is_norm"] is False
    assert truth["phase"] == "migrate-phase-secret"
    assert "patient_id" not in label
    assert "is_norm" not in label
    assert "phase" not in label
    assert "subject" not in label
    assert label["diagnoses"][0]["label"] == "migrate-dx-secret"
    assert label["delineation"]["II"]["R_peaks"] == [424242]
    assert "age: 43" in context
    assert "sex: male" in context
    assert "chest pain on exertion" not in context
    assert truth["notes"] == ["chest pain on exertion"]
    assert "leaked-axis-secret" not in context
    assert "migrate-report-secret" not in context
    assert "heart_axis" not in context
    _assert_context_has_no_ground_truth(
        context,
        [
            "migrate-report-secret",
            "migrate-axis-secret",
            "migrate-validated-secret",
            "migrate-stage-secret",
            "migrate-fold-secret",
            "migrate-nurse-secret",
            "migrate-event-secret",
            "migrate-region-secret",
            "MIGRATEARTERY",
            "migrate-dx-secret",
            "migrate-patient-secret",
            "migrate-phase-secret",
            "leaked-axis-secret",
            "leaked-patient-secret",
            "leaked-is-norm-secret",
            "leaked-phase-secret",
        ],
    )
    assert "leaked-axis-secret" not in original
    assert "leaked-patient-secret" not in original
    assert "leaked-is-norm-secret" not in original
    assert "leaked-phase-secret" not in original
    assert "patient_id" not in original
    assert "is_norm" not in original
    assert "phase" not in original
    assert "chest pain on exertion" not in original
    assert "sex: male" in original


def test_migrate_dataset_label_layout_on_tmp(tmp_path: Path) -> None:
    dataset = tmp_path / "oldset"
    folder = dataset / "rec1"
    _old_layout_recording(folder)
    first = migrate_dataset_label_layout(dataset)
    assert first["migrated"] == 1
    assert first["recordings"] == ["rec1"]
    _assert_migrated(folder)
    label_bytes = (folder / UPLOADED_LABEL_FILENAME).read_bytes()
    context_bytes = (folder / UPLOADED_CONTEXT_FILENAME).read_bytes()
    original_bytes = (folder / UPLOADED_CONTEXT_ORIGINAL_FILENAME).read_bytes()
    second = migrate_dataset_label_layout(dataset)
    assert second["migrated"] == 0
    assert (folder / UPLOADED_LABEL_FILENAME).read_bytes() == label_bytes
    assert (folder / UPLOADED_CONTEXT_FILENAME).read_bytes() == context_bytes
    assert (folder / UPLOADED_CONTEXT_ORIGINAL_FILENAME).read_bytes() == original_bytes


def test_migrate_labels_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from ecgpipeline import cli

    dataset = tmp_path / "cliset"
    _old_layout_recording(dataset / "rec2")
    code = cli.main(["signals", "migrate-labels", "--folder", str(dataset), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["migrated"] == 1
    _assert_migrated(dataset / "rec2")


def _assert_metadata_absent_from_context(folder: Path) -> None:
    for name in (UPLOADED_CONTEXT_FILENAME, UPLOADED_CONTEXT_ORIGINAL_FILENAME):
        path = folder / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            key, sep, _value = line.partition(":")
            if sep:
                assert key.strip().lower() not in {"patient_id", "is_norm", "phase"}


def test_converters_store_ids_phase_and_norm_in_ground_truth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STAFF III and PTB-XL conversion write the metadata under ground_truth only."""
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.record_storage.DATASETS_ROOT", datasets)

    def _record_folder(dataset: str, record_id: str) -> Path:
        return datasets / dataset / "records" / record_id

    class _Record:
        p_signal = np.zeros((8, 12), dtype=np.float64)
        sig_name = list(LEADS)
        fs = 100
        sig_len = 8
        comments = [
            "# patient_id: header-patient-secret",
            "# phase: header-phase-secret",
        ]

    monkeypatch.setattr("evaluation.common.wfdb.rdrecord", lambda _path: _Record())

    annotations = pd.DataFrame(
        [
            {
                "record_id": "staff1",
                "patient_id": 42,
                "age": 70,
                "sex": "M",
                "phase": "inflation",
                "phase_slot": "BI1",
                "occluded_artery": "RCA",
                "occluded_artery_raw": "RCA",
                "d0_s": None,
                "d1_s": None,
                "d2_s": None,
                "injection_times_s": [],
            }
        ]
    )
    staff_row = convert_staff_record(
        tmp_path / "staff1",
        tmp_path / "processed" / "staff_iii",
        "staff1",
        annotations,
    )
    staff_folder = _record_folder("staff_iii", "staff1")
    staff_label, staff_context = _read_pair(staff_folder)
    assert staff_label["ground_truth"]["patient_id"] == 42
    assert staff_label["ground_truth"]["phase"] == "inflation"
    assert "is_norm" not in staff_label["ground_truth"]
    assert staff_row["patient_id"] == 42
    assert staff_row["phase"] == "inflation"
    for key in ("patient_id", "is_norm", "phase"):
        assert key not in staff_label
    assert "subject" not in staff_label
    assert staff_label["ground_truth"]["phase_slot"] == "BI1"
    assert staff_label["ground_truth"]["duration_s"] == round(8 / 100, 6)
    assert staff_label["ground_truth"]["inflations"][0]["phase_slot"] == "BI1"
    assert "phase_slot" not in staff_label
    assert "duration_s" not in staff_label
    assert "age: 70" in staff_context
    assert "duration_s" not in staff_context
    assert "phase_slot" not in staff_context
    assert "header-patient-secret" not in staff_context
    assert "header-phase-secret" not in staff_context
    assert "header-patient-secret" not in json.dumps(staff_label)
    assert "header-phase-secret" not in json.dumps(staff_label)
    _assert_metadata_absent_from_context(staff_folder)

    statements = pd.DataFrame(
        [
            {
                "diagnostic": 1.0,
                "diagnostic_class": "NORM",
                "diagnostic_subclass": "NORM",
                "form": 0.0,
                "rhythm": 0.0,
            },
            {
                "diagnostic": 1.0,
                "diagnostic_class": "MI",
                "diagnostic_subclass": "AMI",
                "form": 0.0,
                "rhythm": 0.0,
            },
        ],
        index=["NORM", "AMI"],
    )

    def ptb_row(patient_id: int, code: str, ecg_id: int) -> pd.Series:
        return pd.Series(
            {
                "scp_codes": {code: 100.0},
                "sex": 1,
                "age": 64,
                "report": "sinus rhythm",
                "heart_axis": "MID",
                "infarction_stadium1": None,
                "infarction_stadium2": None,
                "validated_by_human": True,
                "strat_fold": 3,
                "ecg_id": ecg_id,
                "patient_id": patient_id,
            }
        )

    ptb_dir = tmp_path / "processed" / "ptb_xl"
    norm_row = convert_ptbxl_record(
        tmp_path / "norm",
        ptb_dir,
        "norm1",
        ptb_row(99, "NORM", 12),
        statements,
    )
    norm_folder = _record_folder("ptb_xl", "norm1")
    norm_label, norm_context = _read_pair(norm_folder)
    assert norm_label["ground_truth"]["patient_id"] == 99
    assert "subject" not in norm_label
    assert norm_label["ground_truth"]["is_norm"] is True
    assert norm_row["patient_id"] == 99
    assert norm_row["is_norm"] is True
    assert "ecg_id" not in norm_label
    assert norm_label["ground_truth"]["ecg_id"] == 12
    assert "phase" not in norm_label["ground_truth"]
    for key in ("patient_id", "is_norm", "phase"):
        assert key not in norm_label
    assert "sex: female" in norm_context
    _assert_metadata_absent_from_context(norm_folder)

    abn_row = convert_ptbxl_record(
        tmp_path / "abn",
        ptb_dir,
        "abn1",
        ptb_row(77, "AMI", 15),
        statements,
    )
    abn_folder = _record_folder("ptb_xl", "abn1")
    abn_label, abn_context = _read_pair(abn_folder)
    assert abn_label["ground_truth"]["patient_id"] == 77
    assert "subject" not in abn_label
    assert abn_label["ground_truth"]["is_norm"] is False
    assert abn_row["patient_id"] == 77
    assert abn_row["is_norm"] is False
    assert "is_norm" not in abn_context
    assert "patient_id" not in abn_context
    _assert_metadata_absent_from_context(abn_folder)


def test_stadiums_read_ground_truth_and_attach_writes_there() -> None:
    assert stadiums({"subject": {"infarct_stage": "acute (stadium I)"}}) == (None, None)
    assert stadiums({"infarction_stadium1": "Stadium I"}) == (None, None)
    both = stadiums(
        {
            "ground_truth": {"infarct_stage": "old (stadium III)"},
            "subject": {"infarct_stage": "acute (stadium I)"},
            "infarction_stadium1": "Stadium I",
        }
    )
    assert both[0] == "old (stadium III)"
    assert stadiums({"ground_truth": {"infarction_stadium1": "acute (stadium I)"}})[0] == "acute (stadium I)"
    catalog = pd.DataFrame([{"ecg_id": 12, "infarction_stadium2": "Stadium III"}])
    filled = attach_stadium2({"record_id": "12", "subject": {"age": 40}}, catalog)
    assert filled["ground_truth"]["infarct_stage_2"] == "old (stadium III)"
    assert "infarct_stage_2" not in filled["subject"]


def test_present_scp_ignores_top_level_scp_codes() -> None:
    assert present_scp({"scp_codes": {"AMI": 100, "NORM": 50}}) == set()
    assert present_scp(
        {
            "scp_codes": {"AMI": 100},
            "diagnoses": [{"id": "NORM", "likelihood": 80}, {"id": "MI", "group": "superclass"}],
        }
    ) == {"NORM"}


def test_ecg_id_from_labels_ignores_top_level_ecg_id() -> None:
    assert _ecg_id_from_labels({"ecg_id": 99, "record_id": "HR00012"}) == 12
    assert _ecg_id_from_labels(
        {"ecg_id": 99, "ground_truth": {"ecg_id": 7}, "record_id": "HR00012"}
    ) == 7
    assert _ecg_id_from_labels({"ecg_id": 99, "record_id": "none"}) is None


def test_is_norm_ignores_old_is_norm_keys() -> None:
    assert _is_norm({"is_norm": True, "subject": {"is_norm": True}}) is False
    assert _is_norm(
        {
            "is_norm": False,
            "subject": {"is_norm": False},
            "diagnoses": [{"id": "NORM", "group": "NORM"}],
        }
    ) is True
    assert _is_norm(
        {
            "is_norm": True,
            "subject": {"is_norm": True},
            "diagnoses": [{"id": "AMI", "group": "MI"}, {"id": "NORM", "group": "NORM"}],
        }
    ) is False


def _scalars(value: object, found: list[object], key: str | None = None) -> None:
    """Collect scalars as ``(key, value)`` pairs. The key is the JSON field name."""
    if isinstance(value, dict):
        for child_key, child in value.items():
            name = str(child_key).strip()
            _scalars(child, found, name or None)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _scalars(item, found, key)
        return
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float, str)):
        if key:
            found.append((key, value))
        else:
            found.append(value)


def _scalar_value(item: object) -> object:
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
        return item[1]
    return item


def _delineation_positions(label: dict) -> set[str]:
    """Sample indexes stored under delineation. Excluded only for GroundTruthLudb."""
    found: list[object] = []
    _scalars(label.get("delineation"), found)
    positions: set[str] = set()
    for item in found:
        value = _scalar_value(item)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            positions.add(str(value))
    return positions


def _reasoning_blob_from_case(case: dict, labels_arg: dict | None) -> tuple[str, list[object]]:
    payload = {"case": case, "labels_arg": labels_arg}
    fields: list[object] = []
    _scalars(payload, fields)
    return json.dumps(payload, default=str), fields


def _reasoning_blob(session: object, labels_arg: dict | None) -> tuple[str, list[object]]:
    payload = {
        "patient": getattr(session, "patient", None),
        "patient_context": getattr(session, "patient_context", None),
        "documents": getattr(session, "documents", None),
        "case_pack": getattr(session, "case_pack", None),
        "visualization": getattr(session, "visualization", None),
        "auto_ranking": getattr(session, "auto_ranking", None),
        "beats": getattr(session, "beats", None),
        "labels_arg": labels_arg,
    }
    fields: list[object] = []
    _scalars(payload, fields)
    blob = json.dumps(payload, default=str)
    return blob, fields


def _annotation_values(label: dict) -> list[tuple[str, object]]:
    """``(key, scalar)`` pairs from annotations, not metadata such as fs or record_id."""
    found: list[object] = []
    for key in (
        "subject",
        "diagnoses",
        "ground_truth",
        "events",
        "regions",
        "territories",
        "delineation",
        "documents",
        "report",
        "human_validated",
        "heart_axis",
        "infarct_stage",
        "infarct_stage_2",
    ):
        if key in label:
            _scalars(label[key], found, key)
    pairs: list[tuple[str, object]] = []
    for item in found:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            pairs.append((item[0], item[1]))
    return pairs


def _worth_matching(secret: object) -> bool:
    """Skip booleans and empty text.

    Small numbers are included. A heart axis in degrees or an integer infarct
    stage is a label. Callers match those as a field, never as a bare number.
    """
    if isinstance(secret, bool) or secret is None:
        return False
    if isinstance(secret, (int, float)):
        return True
    text = str(secret).strip()
    return bool(text)


def _keyed(secret: object) -> tuple[str, object]:
    if isinstance(secret, tuple) and len(secret) == 2 and isinstance(secret[0], str):
        return secret[0], secret[1]
    return "", secret


def _match_anywhere(value: object) -> bool:
    """Long non-numeric strings match as a substring. Numbers never do."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
        return False
    text = str(value).strip()
    if not text or text.isdigit():
        return False
    return len(text) >= _LONG


def _values_equal(secret: object, other: object) -> bool:
    if isinstance(secret, bool) or isinstance(other, bool):
        return False
    if isinstance(secret, (int, float)) and isinstance(other, (int, float)):
        return float(secret) == float(other)
    secret_text = str(secret).strip()
    other_text = str(other).strip()
    if isinstance(secret, (int, float)) and not isinstance(secret, bool):
        number = float(secret)
        if number == number and number not in (float("inf"), float("-inf")) and number == int(number):
            token = str(int(number))
            return other_text == token or other_text == f"{token}.0"
    return other_text == secret_text


def _value_pattern(value: object) -> str:
    """Quoted or bare value. A longer token (``60`` inside ``600``) does not match."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        integral = (
            number == number
            and number not in (float("inf"), float("-inf"))
            and abs(number) < 10**15
            and number == int(number)
        )
        if integral:
            body = rf"{re.escape(str(int(number)))}(?:\.0+)?"
            bare_tail = r"(?![\d.A-Za-z_])"
        else:
            body = re.escape(str(value).strip())
            bare_tail = r"(?![A-Za-z0-9_])"
    else:
        body = re.escape(str(value).strip())
        bare_tail = r"(?![A-Za-z0-9_])"
    return rf"(?:\"{body}\"|'{body}'|{body}{bare_tail})"


def _field_in_blob(key: str, value: object, blob: str) -> bool:
    """``key: value``, ``\"key\": value``, or ``key=value`` (any case on the key)."""
    name = str(key).strip()
    if not name:
        return False
    pattern = (
        rf"(?<![A-Za-z0-9_])['\"]?(?i:{re.escape(name)})['\"]?(?![A-Za-z0-9_])"
        rf"\s*[:=]\s*{_value_pattern(value)}"
    )
    return re.search(pattern, blob) is not None


def _field_in_objects(key: str, value: object, fields: list[object]) -> bool:
    """True when a walked JSON object has this key and this value."""
    wanted = str(key).strip().lower()
    if not wanted:
        return False
    for item in fields:
        if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str):
            continue
        if item[0].strip().lower() != wanted:
            continue
        if _values_equal(value, item[1]):
            return True
    return False


def _secret_leaks(secret: object, fields: list[object], blob: str) -> bool:
    """Long strings match anywhere. Short and numeric values match as a field.

    A field is the label key together with its value. The key is
    case-insensitive and may be quoted, and the separator is ``:`` or ``=``
    with optional spaces: ``heart_axis: 60``, ``"heart_axis": 60``,
    ``heart_axis=60``. A JSON object in the reasoning input with that key and
    that value is the same kind of hit. A bare number is not a hit.
    """
    key, value = _keyed(secret)
    if not _worth_matching(value):
        return False
    if _match_anywhere(value):
        return str(value).strip() in blob
    return _field_in_blob(key, value, blob) or _field_in_objects(key, value, fields)


def _seed_reasoning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    for module_name, cache_name in (
        ("symptom_detection.delineation_cache", "delineation"),
        ("symptom_detection.rule_cache", "rules"),
        ("app.reasoning_cache", "reasoning"),
        ("app.patient_assignment_cache", "assignment"),
    ):
        monkeypatch.setattr(f"{module_name}.CACHE_DIR", tmp_path / "generated" / cache_name)
    from app.config import settings

    uploaded = tmp_path / "uploaded"
    graph_root = tmp_path / "graphs"
    signal_root = tmp_path / "signals"
    monkeypatch.setattr(settings, "uploaded_signal_root", uploaded)
    monkeypatch.setattr(settings, "signal_root", signal_root)
    monkeypatch.setattr(settings, "graph_root", graph_root)

    class _SeedConn:
        base_url = "http://127.0.0.1:9/v1"
        api_key = "not-used"
        model = "fake"

    monkeypatch.setattr(
        "ecgpipeline.llm_settings.connection_for",
        lambda *_args, **_kwargs: _SeedConn(),
    )
    clear_cache()
    clear_rule_cache()
    clear_reasoning_cache()
    datasets = tmp_path / "datasets"
    for path in (uploaded, graph_root, signal_root, datasets):
        path.mkdir()
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("app.signal_sources.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.datasets.DATASETS_ROOT", datasets)
    folder = datasets / "leakset" / "records" / "rec1"
    folder.mkdir(parents=True)
    (datasets / "leakset" / "dataset.json").write_text(
        json.dumps({"schema": 1, "name": "leakset", "title": "Leak fixture"}),
        encoding="utf-8",
    )
    # rhythm is not on the agent allow-list. A column leak puts this secret in the case.
    (datasets / "leakset" / "records.csv").write_text(
        "record_id,rhythm\nrec1,SecretDxLabel-uniq\n",
        encoding="utf-8",
    )
    label = {
        "fs": 100,
        "channels": LEADS,
        "record_id": "rec1",
        "patient_id": "secret-patient-id-token",
        "is_norm": True,
        "phase": "secret-phase-token-xyz",
        "subject": {
            "id": "subject-only-id-secret",
            "age": 991,
            "sex": "label-sex-secret",
            "report": "cardiologist-report-secret-xyz",
            "heart_axis": "axis-secret-horizontal",
            "human_validated": "validated-secret-token",
            "infarct_stage": "stadium-secret-one",
            "infarct_stage_2": "stadium-secret-two",
            "strat_fold": "fold-secret-7",
            "nurse": "nurse-secret-id",
            "patient_id": "subject-patient-id-token",
            "is_norm": False,
            "phase": "subject-phase-token-xyz",
            "documents": [{"name": "doc-secret-filename.pdf", "link": "/tmp/doc-secret-filename.pdf"}],
        },
        "documents": [{
            "name": "top-level-doc-secret.pdf",
            "link": "/tmp/top-level-doc-secret.pdf",
            "text": "top-level-document-body-secret",
        }],
        "diagnoses": [{"id": "AMI", "label": "SecretDxLabel-uniq"}],
        "delineation": {"II": {"R_peaks": [424242]}},
        "events": [{"label": "balloon-secret-event", "sample": 4}],
        "regions": [{"label": "region-secret-label", "start_sample": 0, "end_sample": 20}],
        "territories": [{"artery": "ARTERYSECRET", "start_sample": 0, "end_sample": 20}],
        "ground_truth": {
            "report": "ground-truth-report-secret",
            "occlusion": "occlusion-secret-token",
            "heart_axis": 60,
            "infarct_stage": 1,
            "patient_id": "ground-patient-id-token",
            "is_norm": False,
            "phase": "ground-phase-token-xyz",
        },
    }
    label["ground_truth"]["notes"] = [
        "axis-from-context-secret",
        "context-patient-id-token",
        "context-is-norm-token",
        "context-phase-token-xyz",
        "chest pain on exertion",
    ]
    (folder / UPLOADED_LABEL_FILENAME).write_text(json.dumps(label, indent=2) + "\n", encoding="utf-8")
    (folder / "context.txt").write_text(
        "age: 43\n"
        "sex: male\n"
        "height: 180\n"
        "weight: 80\n",
        encoding="utf-8",
    )
    np.save(folder / "signal.npy", np.zeros((12, 200), dtype=np.float64))
    graph = nx.DiGraph()
    graph.add_node("DxNode", type="Diagnosis")
    graph_path = graph_root / "leak.graphml"
    nx.write_graphml(graph, graph_path)

    signal_id = "dataset:leakset/rec1"
    (uploaded / "patients.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "patients": [{
                    "id": "leakset",
                    "name": "leakset",
                    "kind": "user",
                    "signal_ids": [signal_id],
                    "documents": [],
                }],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    graph_rel = "leak.graphml"
    rows = [
        {
            "node_name": "smoker",
            "subject_key": "smoker",
            "value": "smoker-override-secret",
            "datatype": "string",
        },
        {
            "node_name": "report",
            "subject_key": "report",
            "value": "override-report-secret",
            "datatype": "string",
        },
    ]
    save_assignment_cache(graph_rel, "leakset", signal_id, rows)
    from symptom_detection.signal_eval import rule_patient, scripts_hash_for_graph

    owner_id, subject = rule_patient(signal_id, graph_rel, signal_root, uploaded)
    scripts_hash = scripts_hash_for_graph(graph_path)
    values_key = patient_values_key(subject)
    mtime = float((folder / "signal.npy").stat().st_mtime)
    graph_mtime = float(graph_path.stat().st_mtime)
    n_samples = 200
    beat = HeartbeatRecord(
        beat_id=0,
        boundary=BeatBoundary(0, 120),
        leads={"II": {"R_peaks": 50}},
    )
    default_strategy = resolve_strategy_name(None)
    gt_strategy = "GroundTruthLudb"
    from symptom_detection.delineation_cache import get_cache
    from symptom_detection.signal_eval import append_only_cache_kwargs

    stamp = append_only_cache_kwargs(folder / "signal.npy", 100)
    for strategy in (default_strategy, gt_strategy):
        delin = get_cache(
            signal_id,
            strategy,
            source_mtime=mtime,
            n_samples=n_samples,
            **stamp,
        )
        delin.covered_ranges = [(0, n_samples)]
        delin.beats = [beat]
        delin.source_mtime = mtime
        delin.n_samples = n_samples
        visualization = [
            {
                "rule_name": "plain_rule",
                "satisfied": True,
                "resulting_diagnoses": ["DxNode"],
                "value": [True],
                "beat_ids": [0],
                "triggered_symptoms": [],
            }
        ]
        if strategy == gt_strategy:
            # Stand-in for a feature computed from the stored delineation.
            visualization[0]["feature_sample"] = 424242
        entry = get_rule_cache(
            signal_id,
            graph_rel,
            graph_mtime,
            delin,
            strategy,
            scripts_hash=scripts_hash,
            patient_id=owner_id,
            patient_values_key=values_key,
        )
        entry.store.store(0, {"visualization": visualization}, 0, n_samples, [50])
        save_rule_cache(signal_id, run_key_from_graph_path(graph_rel), entry)
    return {
        "label": label,
        "signal_id": signal_id,
        "graph_rel": graph_rel,
        "graph_root": graph_root,
        "signal_root": signal_root,
        "uploaded": uploaded,
        "context": folder / "context.txt",
        "default_strategy": default_strategy,
        "gt_strategy": gt_strategy,
    }


def test_small_numeric_labels_match_as_fields_not_bare_numbers() -> None:
    """A heart axis of 60 is a field. The digit 60 on its own is not a leak."""
    secret = ("heart_axis", 60)
    assert _secret_leaks(secret, [], "heart_axis: 60")
    assert _secret_leaks(secret, [], '"heart_axis": 60')
    assert _secret_leaks(secret, [], "heart_axis=60")
    assert _secret_leaks(secret, [], json.dumps({"outer": {"heart_axis": 60}}))
    assert _secret_leaks(secret, [("heart_axis", 60)], "the digits 60 appear with no key")
    bare = "window bound 60 and beat index 60"
    assert not _secret_leaks(secret, [], bare)
    assert not _secret_leaks(secret, [("window_end", 60), ("beat_index", 60)], bare)
    assert not _secret_leaks(secret, [], json.dumps({"window_end": 60, "beat_index": 60}))
    stage = ("infarct_stage", 1)
    assert _secret_leaks(stage, [], json.dumps({"infarct_stage": 1}))
    assert not _secret_leaks(stage, [("beat_id", 1)], "only the bare stage digit 1")


def test_label_age_matches_as_field_not_hex_substring() -> None:
    """Subject age 991: field matcher plus hex-safe token scan."""
    secret = ("age", 991)
    assert _secret_leaks(secret, [], "age: 991")
    assert _secret_leaks(secret, [], "age=991")
    assert _secret_leaks(secret, [], '"age": 991')
    assert _secret_leaks(secret, [], json.dumps({"subject": {"age": 991}}))
    assert _secret_leaks(secret, [("age", 991)], "no key beside the value")
    assert not _secret_leaks(secret, [], '"weight": 991')
    assert _AGE_991_TOKEN.search("Age (years): 991")
    assert _AGE_991_TOKEN.search("patient_age: 991")
    assert _AGE_991_TOKEN.search("Wiek: 991 lat")
    hex_blob = json.dumps({"case_id": "9cf238eab991", "graph": {"path": "/tmp/leak.graphml"}})
    assert not _secret_leaks(secret, [], hex_blob)
    assert not _secret_leaks(secret, [], "trace run deadbeef991cafe00 finished")
    assert not _AGE_991_TOKEN.search(hex_blob)
    assert not _AGE_991_TOKEN.search("deadbeef991cafe00")
    assert not _AGE_991_TOKEN.search("0.991")
    assert not _AGE_991_TOKEN.search("9910")


def test_reasoning_paths_do_not_receive_label_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reasoning runtime seeds a case without label secrets.

    Delineation sample positions are excluded from the leak check only when
    the delineator is the ground-truth one (module ``GroundTruthLudb``).
    That path may pass computed feature values. It must not pass raw label
    fields. The other path must not contain those sample positions at all.
    """
    from app.evaluation_service import run_reasoning
    from reasoning.harness import ScriptedChatModel, zero_beat_idle_script
    import reasoning.case_builder as case_builder

    seeded = _seed_reasoning(tmp_path, monkeypatch)
    runs = tmp_path / "reasoning_runs"
    monkeypatch.setattr("reasoning.paths.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr("app.reasoning_service.REASONING_RUNS_ROOT", runs)
    monkeypatch.setattr(
        "app.reasoning_service.LLM_FACTORY",
        lambda: ScriptedChatModel(responses=list(zero_beat_idle_script())),
    )
    captured: list[dict] = []
    visualizations: list[object] = []
    real_pack = case_builder.build_case_pack
    import reasoning.seed as seed_mod

    real_store = seed_mod.build_case_store

    def wrapped_pack(*args: object, **kwargs: object) -> dict:
        captured.append({"labels": kwargs.get("labels"), "documents": kwargs.get("documents")})
        return real_pack(*args, **kwargs)

    def wrapped_store(*args: object, **kwargs: object) -> dict:
        visualizations.append(kwargs.get("visualization"))
        return real_store(*args, **kwargs)

    class _Delineator:
        def delineate(self, _payload):
            raise AssertionError("delineation is already cached")

    monkeypatch.setattr(case_builder, "build_case_pack", wrapped_pack)
    monkeypatch.setattr(seed_mod, "build_case_store", wrapped_store)
    monkeypatch.setattr(
        "symptom_detection.signal_eval.get_delineator",
        lambda strategy=None: (_Delineator(), resolve_strategy_name(strategy)),
    )

    calls = [
        ("ground_truth", seeded["gt_strategy"]),
        ("default", None),
    ]
    for name, strategy in calls:
        captured.clear()
        result = run_reasoning(
            graph_relative_path=seeded["graph_rel"],
            signal_id=seeded["signal_id"],
            graph_root=seeded["graph_root"],
            signal_root=seeded["signal_root"],
            uploaded_root=seeded["uploaded"],
            agent_name="V10",
            origin="app",
            delineation_strategy=strategy,
            slot_range="all",
            run_dir=runs / name,
        )
        assert captured, name
        record = captured[-1]
        record["visualization"] = visualizations[-1] if visualizations else None
        labels_arg = record["labels"]
        assert isinstance(labels_arg, dict)
        assert set(labels_arg) <= {
            "patient_values",
            "fs",
            "n_samples",
            "channels",
        }
        assert "diagnoses" not in labels_arg
        assert "ground_truth" not in labels_arg
        assert "subject" not in labels_arg
        assert "documents" not in labels_arg
        assert "context_fields" not in labels_arg
        patient_values = labels_arg["patient_values"]
        assert patient_values.get("smoker") == "smoker-override-secret"
        assert patient_values.get("report") == "override-report-secret"
        assert "age" not in patient_values
        case = result["case"]
        blob, fields = _reasoning_blob_from_case(
            {"case": case, "visualization": record.get("visualization")},
            labels_arg,
        )
        drop_positions = strategy == seeded["gt_strategy"]
        if drop_positions:
            assert "424242" in blob
        else:
            assert "424242" not in blob
        secrets = _annotation_values(seeded["label"])
        if drop_positions:
            positions = _delineation_positions(seeded["label"])
            secrets = [item for item in secrets if str(_scalar_value(item)) not in positions]
        for secret in secrets:
            assert not _secret_leaks(secret, fields, blob), (name, secret)
        assert "axis-from-context-secret" not in blob
        assert "label-sex-secret" not in blob
        assert not _secret_leaks(("age", 991), fields, blob), (name, "age")
        assert _AGE_991_TOKEN.search(blob) is None, (name, "age_token")
        assert "override-report-secret" in blob
        assert "smoker-override-secret" in blob
        from app.patients import normalize_context_text

        context_file = Path(seeded["context"]).read_text(encoding="utf-8")
        context_docs = [
            item
            for item in (record["documents"] or [])
            if isinstance(item, dict) and item.get("name") == "context"
        ]
        assert len(context_docs) == 1
        assert context_docs[0]["text"] == normalize_context_text(context_file)
        doc_text = json.dumps(record["documents"], default=str)
        case_docs = json.dumps(case.get("documents"), default=str)
        for token in (
            "secret-patient-id-token",
            "subject-patient-id-token",
            "ground-patient-id-token",
            "context-patient-id-token",
            "secret-phase-token-xyz",
            "subject-phase-token-xyz",
            "ground-phase-token-xyz",
            "context-phase-token-xyz",
            "context-is-norm-token",
        ):
            assert token not in doc_text, (name, token)
            assert token not in case_docs, (name, token)
            assert token not in blob, (name, token)
        for metadata_key in ("patient_id", "is_norm", "phase"):
            assert metadata_key not in labels_arg
            assert metadata_key not in patient_values
            assert not re.search(
                rf"(?i)(?<![A-Za-z0-9_]){metadata_key}(?![A-Za-z0-9_])",
                doc_text,
            ), (name, metadata_key)
        assert "age: 43" in context_file
        assert result["status"] in {"completed", "stopped", "failed"}


def test_migration_moves_context_only_ground_truth_into_label(tmp_path: Path) -> None:
    from evaluation.common import migrate_recording_dir

    folder = tmp_path / "039b"
    folder.mkdir()
    (folder / "label.json").write_text(json.dumps({"dataset": "staff_iii", "subject": {}}), encoding="utf-8")
    text = "patient_id: 39\nphase: baseline_cathlab\nis_norm: false\nage: 48\n"
    (folder / "context.txt").write_text(text, encoding="utf-8")
    (folder / "context.txt.original").write_text(text, encoding="utf-8")

    assert migrate_recording_dir(folder)

    label = json.loads((folder / "label.json").read_text(encoding="utf-8"))
    assert label["ground_truth"] == {"patient_id": 39, "phase": "baseline_cathlab", "is_norm": False}
    for name in ("context.txt", "context.txt.original"):
        written = (folder / name).read_text(encoding="utf-8")
        assert "age: 48" in written
        for key in ("patient_id", "phase", "is_norm"):
            assert key not in written
    assert not migrate_recording_dir(folder)
