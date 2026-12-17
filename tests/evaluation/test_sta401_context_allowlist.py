"""Published records.csv columns must not carry labels into the session."""

from __future__ import annotations

import csv

import app.signal_service  # noqa: F401  binds session_documents
import pytest

from ecgpipeline.paths import DATASETS_ROOT, UPLOADED_ROOT
from ecgpipeline.signal_ids import parse_signal_id
from evaluation.datasets import SESSION_CONTEXT_COLUMNS, DatasetSignalSource
from symptom_detection.signal_eval import session_documents

# Independent of SESSION_CONTEXT_COLUMNS. Adding a diagnosis column to the
# production allow-list must fail these tests, not shrink the forbidden set.
_PATIENT_COLUMNS = frozenset({"age", "sex", "height", "weight"})

# record, patient-context lines that must survive, answer text that must not.
_CASES = (
    ("ludb", "99", ("age: 28", "sex: M"), ("Sinus arrhythmia", "Rhythm:")),
    (
        "ptb_xl",
        "00400_hr",
        ("age: 38", "sex: female"),
        ("NDT:100.0", "Scp codes:", "STTC"),
    ),
    (
        "staff_iii",
        "039c",
        ("age: 48", "sex: M"),
        ("Occluded artery: LAD", "LAD", "Age: unknown", "Sex: unknown"),
    ),
    (
        "demo",
        "039c",
        ("age: 48", "sex: M"),
        ("Occluded artery: LAD", "LAD", "Age: unknown", "Sex: unknown"),
    ),
)


def _metadata_line(key: str, value: str) -> str:
    label = key.replace("_", " ")
    if label:
        label = label[0].upper() + label[1:]
    rendered = "unknown" if not str(value).strip() else str(value).strip()
    return f"{label}: {rendered}"


def _csv_row(dataset: str, record: str) -> dict[str, str]:
    path = DATASETS_ROOT / dataset / "records.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("record_id") == record:
                return row
    raise AssertionError(f"{dataset} records.csv has no {record}")


@pytest.mark.parametrize(
    ("dataset", "record", "present", "absent"),
    _CASES,
    ids=[case[0] for case in _CASES],
)
def test_session_keeps_patient_context_and_drops_answer_columns(
    dataset: str,
    record: str,
    present: tuple[str, ...],
    absent: tuple[str, ...],
) -> None:
    signal_id = f"dataset:{dataset}/{record}"
    source = DatasetSignalSource()
    sid = parse_signal_id(signal_id)
    ctx = source.context(sid)
    docs = session_documents(signal_id, UPLOADED_ROOT, UPLOADED_ROOT)
    text = "\n".join(str(item.get("text") or "") for item in docs)
    for needle in present:
        assert needle in text, needle
    for needle in absent:
        assert needle not in text, needle
    for key, value in _csv_row(dataset, record).items():
        if not key or key == "record_id" or key.strip().lower() in _PATIENT_COLUMNS:
            continue
        line = _metadata_line(key, value or "")
        assert line not in text, line
    # The index metadata is not part of the context the agent receives.
    assert {str(key).strip().lower() for key in source.dataset_index_metadata(sid)} <= _PATIENT_COLUMNS
    assert not hasattr(ctx, "metadata")
    assert SESSION_CONTEXT_COLUMNS <= _PATIENT_COLUMNS
