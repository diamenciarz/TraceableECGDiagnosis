"""Patient registry, per-signal context, and three-file recordings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import HTTPException

from app.patients import (
    add_patient_documents,
    add_signal_context,
    create_patient,
    delete_patient,
    delete_patient_signal,
    delete_signal_context,
    documents_for_signal,
    list_patients,
    read_signal_context,
    remove_patient_document,
    rename_patient,
    rename_patient_document,
    rename_patient_signal,
    require_upload_patient,
    reset_patient_document_text,
    reset_signal_context_text,
    update_patient_document_text,
    update_signal_context_text,
)
from symptom_detection.signal_catalog import (
    CONTEXT_FILENAME,
    CONTEXT_ORIGINAL_FILENAME,
    LABEL_FILENAME,
    SIGNAL_FILENAME,
)
from symptom_detection.signal_eval import session_documents


def _recording(
    root: Path,
    dataset: str,
    name: str,
    *,
    subject: dict | None = None,
    context: str | None = None,
) -> None:
    folder = root / dataset / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SIGNAL_FILENAME).write_bytes(b"npy")
    payload = {"fs": 500, "channels": ["I"], "subject": subject or {}}
    (folder / LABEL_FILENAME).write_text(json.dumps(payload), encoding="utf-8")
    if context:
        (folder / CONTEXT_FILENAME).write_text(context, encoding="utf-8")
        (folder / CONTEXT_ORIGINAL_FILENAME).write_text(context, encoding="utf-8")


def test_user_patients_own_uploaded_recordings(tmp_path: Path):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    _recording(uploaded, "ward", "ecg1")
    create_patient(builtin, uploaded, "Zoe")
    patients = list_patients(builtin, uploaded)["patients"]
    assert all(item["kind"] == "user" for item in patients)
    assert all(item["id"] != "evaluation" for item in patients)
    ward = next(item for item in patients if item["id"] == "ward")
    assert ward["signal_ids"] == ["uploaded:ward/ecg1"]
    assert ward["datasets"][0]["records"][0]["has_context"] is False
    assert any(item["name"] == "Zoe" for item in patients)


def test_signal_context_is_per_recording_not_on_the_patient(tmp_path: Path):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    _recording(uploaded, "ward", "ecg1", context="age: 70\nsex: F\n")
    _recording(uploaded, "ward", "ecg2")
    listed = list_patients(builtin, uploaded)
    ward = next(item for item in listed["patients"] if item["id"] == "ward")
    assert ward["documents"] == []
    by_name = {item["name"]: item for item in ward["datasets"][0]["records"]}
    assert by_name["ecg1"]["has_context"] is True
    assert by_name["ecg2"]["has_context"] is False
    loaded = documents_for_signal("uploaded:ward/ecg1", builtin, uploaded)
    assert [item["name"] for item in loaded] == ["context"]
    assert "age: 70" in loaded[0]["text"]
    assert documents_for_signal("uploaded:ward/ecg2", builtin, uploaded) == []


def test_pdf_extract_is_what_reasoning_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.signal_documents.extract_pdf_text", lambda data: "troponin rose")
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    created = create_patient(builtin, uploaded, "Ward")
    added = add_patient_documents(builtin, uploaded, created["id"], [("note.pdf", b"%PDF-1.4 fake")])
    pdf = next(item for item in added["documents"] if item["media"] == "pdf")
    assert pdf["source"] == "patient"
    assert pdf["text_link"].endswith(".extract.txt")
    assert (uploaded / "documents" / "note.pdf").is_file()
    assert (uploaded / "documents" / "note.extract.txt").read_text(encoding="utf-8") == "troponin rose"

    _recording(uploaded, created["id"], "ecg1")
    from app.patients import assign_signal

    assign_signal(builtin, uploaded, created["id"], f"uploaded:{created['id']}/ecg1")
    session = session_documents(
        f"uploaded:{created['id']}/ecg1",
        builtin,
        uploaded,
    )
    assert session[0]["text"] == "troponin rose"
    assert session[0]["link"].endswith("note.pdf")

    edited = update_patient_document_text(builtin, uploaded, created["id"], pdf["link"], "typed over")
    assert edited["text"] == "typed over"
    assert (uploaded / "documents" / "note.pdf").read_bytes() == b"%PDF-1.4 fake"
    assert session_documents(f"uploaded:{created['id']}/ecg1", builtin, uploaded)[0]["text"] == "typed over"
    restored = reset_patient_document_text(builtin, uploaded, created["id"], pdf["link"])
    assert restored["text"] == "troponin rose"
    assert (uploaded / "documents" / "note.pdf").read_bytes() == b"%PDF-1.4 fake"


def test_unknown_patient_rejects_upload(tmp_path: Path):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    _recording(uploaded, "ward", "ecg1")
    with pytest.raises(HTTPException) as upload_error:
        require_upload_patient(builtin, uploaded, "evaluation")
    assert upload_error.value.status_code == 404

    with pytest.raises(HTTPException) as delete_user:
        delete_patient(builtin, uploaded, "ward")
    assert delete_user.value.status_code == 409

    renamed = rename_patient(builtin, uploaded, "ward", "West ward")
    assert renamed["id"] == "ward"
    patients = list_patients(builtin, uploaded)["patients"]
    ward = next(item for item in patients if item["id"] == "ward")
    assert ward["name"] == "West ward"
    assert ward["signal_ids"] == ["uploaded:ward/ecg1"]


def test_edit_restores_the_upload_and_delete_removes_the_snapshot(tmp_path: Path):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    ward = create_patient(builtin, uploaded, "Ward")
    other = create_patient(builtin, uploaded, "Other")
    _recording(uploaded, ward["id"], "ecg1")
    from app.patients import assign_signal

    assign_signal(builtin, uploaded, ward["id"], f"uploaded:{ward['id']}/ecg1")

    added = add_patient_documents(builtin, uploaded, ward["id"], [("note.txt", b"original note")])
    note = next(item for item in added["documents"] if item["source"] == "patient")
    same = add_patient_documents(builtin, uploaded, other["id"], [("note.txt", b"original note")])
    assert next(item["link"] for item in same["documents"] if item["source"] == "patient") == note["link"]

    with pytest.raises(HTTPException) as missing:
        update_patient_document_text(builtin, uploaded, ward["id"], "documents/missing.txt", "x")
    assert missing.value.status_code == 404

    saved = update_patient_document_text(builtin, uploaded, ward["id"], note["link"], "edited note")
    assert saved["text"] == "edited note"
    assert (uploaded / "documents" / "note.txt").read_text(encoding="utf-8") == "edited note"
    assert (uploaded / "documents" / "note.txt.original").read_bytes() == b"original note"
    restored = reset_patient_document_text(builtin, uploaded, other["id"], note["link"])
    assert restored["text"] == "original note"

    remove_patient_document(builtin, uploaded, ward["id"], note["link"])
    assert (uploaded / "documents" / "note.txt").is_file()
    assert (uploaded / "documents" / "note.txt.original").is_file()
    remove_patient_document(builtin, uploaded, other["id"], note["link"])
    assert not (uploaded / "documents" / "note.txt").exists()
    assert not (uploaded / "documents" / "note.txt.original").exists()


def test_user_items_can_be_renamed_and_uploaded_signals_removed(tmp_path: Path):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    ward = create_patient(builtin, uploaded, "Ward")
    _recording(uploaded, ward["id"], "ecg1", context="age: 40\n")
    from app.patients import assign_signal

    assign_signal(builtin, uploaded, ward["id"], f"uploaded:{ward['id']}/ecg1")
    added = add_patient_documents(builtin, uploaded, ward["id"], [("note.txt", b"ward note")])
    note = next(item for item in added["documents"] if item["source"] == "patient")

    renamed_note = rename_patient_document(builtin, uploaded, ward["id"], note["link"], "Admission note")
    assert renamed_note["name"] == "Admission note"
    listed = list_patients(builtin, uploaded)
    stored = next(item for item in listed["patients"] if item["id"] == ward["id"])
    assert stored["documents"][0]["name"] == "Admission note"
    assert stored["documents"][0]["link"] == note["link"]

    renamed_signal = rename_patient_signal(
        builtin,
        uploaded,
        ward["id"],
        f"uploaded:{ward['id']}/ecg1",
        "resting",
    )
    assert renamed_signal["signal_id"] == f"uploaded:{ward['id']}/resting"
    folder = uploaded / ward["id"] / "resting"
    assert (folder / SIGNAL_FILENAME).is_file()
    assert (folder / LABEL_FILENAME).is_file()
    assert (folder / CONTEXT_FILENAME).is_file()
    assert not (uploaded / ward["id"] / "ecg1").exists()
    listed = list_patients(builtin, uploaded)
    stored = next(item for item in listed["patients"] if item["id"] == ward["id"])
    assert stored["signal_ids"] == [f"uploaded:{ward['id']}/resting"]

    deleted = delete_patient_signal(builtin, uploaded, ward["id"], f"uploaded:{ward['id']}/resting")
    assert deleted["deleted"] == f"uploaded:{ward['id']}/resting"
    assert not (uploaded / ward["id"] / "resting").exists()
    listed = list_patients(builtin, uploaded)
    stored = next(item for item in listed["patients"] if item["id"] == ward["id"])
    assert stored["signal_ids"] == []


def test_signal_context_upload_edit_revert_delete(tmp_path: Path):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    ward = create_patient(builtin, uploaded, "Ward")
    _recording(uploaded, ward["id"], "ecg1")
    from app.patients import assign_signal

    signal_id = f"uploaded:{ward['id']}/ecg1"
    assign_signal(builtin, uploaded, ward["id"], signal_id)
    added = add_signal_context(builtin, uploaded, ward["id"], signal_id, "note.txt", b"age: 62\n")
    assert added["has_context"] is True
    assert "age: 62" in added["text"]
    folder = uploaded / ward["id"] / "ecg1"
    assert (folder / CONTEXT_FILENAME).read_text(encoding="utf-8") == "age: 62\n"
    saved = update_signal_context_text(builtin, uploaded, ward["id"], signal_id, "age: 70\n")
    assert saved["text"] == "age: 70\n"
    restored = reset_signal_context_text(builtin, uploaded, ward["id"], signal_id)
    assert restored["text"] == "age: 62\n"
    loaded = read_signal_context(builtin, uploaded, ward["id"], signal_id)
    assert loaded["has_original"] is True
    session = documents_for_signal(signal_id, builtin, uploaded)
    assert session[0]["name"] == "context"
    delete_signal_context(builtin, uploaded, ward["id"], signal_id)
    assert not (folder / CONTEXT_FILENAME).exists()
    assert not (folder / CONTEXT_ORIGINAL_FILENAME).exists()
    with pytest.raises(HTTPException) as missing:
        read_signal_context(builtin, uploaded, ward["id"], signal_id)
    assert missing.value.status_code == 404


def test_patient_and_signal_context_report_original_format(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.signal_documents.extract_pdf_text", lambda data: "lab line")
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    ward = create_patient(builtin, uploaded, "Ward")
    added = add_patient_documents(
        builtin,
        uploaded,
        ward["id"],
        [
            ("facts.md", b"# Title\n\n- one\n"),
            ("note.txt", b"plain note"),
            ("scan.pdf", b"%PDF-1.4 fake"),
        ],
    )
    by_link = {item["link"]: item for item in added["documents"]}
    assert by_link["documents/facts.md"]["original_format"] == "markdown"
    assert by_link["documents/facts.md"]["media"] == "text"
    assert by_link["documents/note.txt"]["original_format"] == "text"
    assert by_link["documents/note.txt"]["media"] == "text"
    assert by_link["documents/scan.pdf"]["original_format"] == "pdf"
    assert by_link["documents/scan.pdf"]["media"] == "pdf"

    _recording(uploaded, ward["id"], "ecg1")
    from app.patients import assign_signal, write_recording_label_and_context

    signal_id = f"uploaded:{ward['id']}/ecg1"
    assign_signal(builtin, uploaded, ward["id"], signal_id)
    markdown = add_signal_context(builtin, uploaded, ward["id"], signal_id, "facts.md", b"# Limits\n")
    assert markdown["original_format"] == "markdown"
    folder = uploaded / ward["id"] / "ecg1"
    assert (folder / "context.format").read_text(encoding="utf-8") == "markdown"
    assert read_signal_context(builtin, uploaded, ward["id"], signal_id)["original_format"] == "markdown"

    plain = add_signal_context(builtin, uploaded, ward["id"], signal_id, "note.txt", b"age: 62\n")
    assert plain["original_format"] == "text"
    assert (folder / "context.format").read_text(encoding="utf-8") == "text"
    delete_signal_context(builtin, uploaded, ward["id"], signal_id)
    assert not (folder / "context.format").exists()
    assert not (folder / CONTEXT_FILENAME).exists()

    legacy = uploaded / ward["id"] / "ecg2"
    _recording(uploaded, ward["id"], "ecg2", context="age: 70\n")
    assign_signal(builtin, uploaded, ward["id"], f"uploaded:{ward['id']}/ecg2")
    loaded = read_signal_context(builtin, uploaded, ward["id"], f"uploaded:{ward['id']}/ecg2")
    assert loaded["original_format"] == "text"
    assert not (legacy / "context.format").exists()

    label = tmp_path / "recording" / "label.json"
    context = tmp_path / "recording" / "context.txt"
    original = tmp_path / "recording" / "context.txt.original"
    write_recording_label_and_context(
        label,
        context,
        original,
        {"fs": 500, "channels": ["I"]},
        context_filename="note.md",
        context_bytes=b"# Note\n",
    )
    assert (tmp_path / "recording" / "context.format").read_text(encoding="utf-8") == "markdown"
    assert "# Note" in context.read_text(encoding="utf-8")


def test_duplicate_and_empty_names_are_rejected(tmp_path: Path):
    builtin = tmp_path / "builtin"
    uploaded = tmp_path / "uploaded"
    builtin.mkdir()
    create_patient(builtin, uploaded, "Ward")
    with pytest.raises(HTTPException) as duplicate:
        create_patient(builtin, uploaded, " ward ")
    assert duplicate.value.status_code == 400
