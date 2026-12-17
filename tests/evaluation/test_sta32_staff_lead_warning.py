"""STA-32: STAFF III patients 1, 4, 5, 6, 89 are flagged, never dropped."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation import common as C
from evaluation import staff_eval as E

LEADS = ["V1", "V2", "V3", "V4", "V5", "V6", "I", "II", "III", "aVR", "aVL", "aVF"]
FLAGGED = [1, 4, 5, 6, 89]
CLEAN = [2, 7, 42]


class _Record:
    p_signal = np.zeros((8, 12), dtype=np.float64)
    sig_name = list(LEADS)
    fs = 100
    sig_len = 8
    comments: list[str] = []


def _row(record_id: str, patient_id: int) -> dict:
    return {
        "record_id": record_id,
        "patient_id": patient_id,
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


@pytest.fixture
def converted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[int, str]]:
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    monkeypatch.setattr("ecgpipeline.paths.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.record_storage.DATASETS_ROOT", datasets)
    monkeypatch.setattr("evaluation.common.wfdb.rdrecord", lambda _path: _Record())
    monkeypatch.setattr("evaluation.common.load_staff_events", lambda _stem: [])
    proc = tmp_path / "processed" / "staff_iii"
    ids = {pid: f"{pid:03d}c" for pid in FLAGGED + CLEAN}
    annotations = pd.DataFrame([_row(rid, pid) for pid, rid in ids.items()])
    rows = [
        C.convert_staff_record(tmp_path / rid, proc, rid, annotations) for rid in ids.values()
    ]
    C.write_index(proc, rows)
    return proc, ids


def _label(proc: Path, record_id: str) -> dict:
    return json.loads(
        (C.committed_recording_dir(proc, record_id) / C.UPLOADED_LABEL_FILENAME).read_text(encoding="utf-8")
    )


def test_flagged_patients_get_warning_and_others_do_not(converted) -> None:
    proc, ids = converted
    for pid in FLAGGED:
        truth = _label(proc, ids[pid])["ground_truth"]
        assert truth["patient_id"] == pid
        assert truth[C.STAFF_LEAD_WARNING_KEY]["issue"] == "leads_may_be_reversed_or_sign_flipped"
        assert truth[C.STAFF_LEAD_WARNING_KEY]["leads"] is None
    for pid in CLEAN:
        assert C.STAFF_LEAD_WARNING_KEY not in _label(proc, ids[pid])["ground_truth"]


def test_warning_stays_out_of_context_txt(converted) -> None:
    proc, ids = converted
    context = (C.committed_recording_dir(proc, ids[1]) / C.UPLOADED_CONTEXT_FILENAME).read_text(encoding="utf-8")
    assert "lead" not in context.lower()


def test_converter_keeps_every_flagged_patient(converted) -> None:
    proc, ids = converted
    listed = set(E.list_processed_records(proc)["record_id"])
    assert listed == set(ids.values())
    for rid in ids.values():
        assert (C.committed_recording_dir(proc, rid) / C.UPLOADED_SIGNAL_FILENAME).is_file()


def test_listing_default_includes_flagged(converted) -> None:
    proc, ids = converted
    default = set(E.list_processed_records(proc)["record_id"])
    assert {ids[p] for p in FLAGGED} <= default
    assert default == set(E.list_processed_records(proc, exclude_flagged=False)["record_id"])


def test_filter_on_excludes_only_flagged(converted) -> None:
    proc, ids = converted
    kept = set(E.list_processed_records(proc, exclude_flagged=True)["record_id"])
    assert kept == {ids[p] for p in CLEAN}


def test_filter_default_is_off() -> None:
    import inspect

    default = inspect.signature(E.list_processed_records).parameters["exclude_flagged"].default
    assert default is False


def test_filter_falls_back_to_patient_id_for_unflagged_label(converted) -> None:
    """A label converted before STA-32 has no warning; patient_id still flags it."""
    proc, ids = converted
    path = C.committed_recording_dir(proc, ids[89]) / C.UPLOADED_LABEL_FILENAME
    label = json.loads(path.read_text(encoding="utf-8"))
    del label["ground_truth"][C.STAFF_LEAD_WARNING_KEY]
    path.write_text(json.dumps(label), encoding="utf-8")
    assert E.is_flagged_record(ids[89], proc)
