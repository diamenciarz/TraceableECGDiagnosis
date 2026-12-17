import pytest

from app.signal_documents import (
    merge_subject_documents,
    reset_document_text,
    save_document_text,
    store_document,
)
from ecgpipeline.signal_labels import parse_signal_labels


def test_store_document_reuses_identical_bytes(tmp_path):
    first = store_document(tmp_path, "note.txt", b"troponin rose")
    second = store_document(tmp_path, "note.txt", b"troponin rose")
    third = store_document(tmp_path, "note.txt", b"different")
    assert first["link"] == second["link"]
    assert first["text_link"] == first["link"]
    assert third["link"] != first["link"]
    assert (tmp_path / "documents" / "note.txt").read_bytes() == b"troponin rose"
    assert (tmp_path / "documents" / "note.txt.original").read_bytes() == b"troponin rose"
    assert (tmp_path / "documents" / "note_2.txt.original").read_bytes() == b"different"


def test_store_pdf_writes_extract(tmp_path, monkeypatch):
    monkeypatch.setattr("app.signal_documents.extract_pdf_text", lambda data: "troponin rose")
    stored = store_document(tmp_path, "note.pdf", b"%PDF-1.4 fake")
    assert stored["link"] == "documents/note.pdf"
    assert stored["text_link"] == "documents/note.extract.txt"
    assert (tmp_path / "documents" / "note.pdf").read_bytes() == b"%PDF-1.4 fake"
    assert (tmp_path / "documents" / "note.extract.txt").read_text(encoding="utf-8") == "troponin rose"
    assert not (tmp_path / "documents" / "note.pdf.original").exists()


def test_parse_drops_subject():
    labels = parse_signal_labels(
        {
            "fs": 500,
            "channels": ["I"],
            "subject": {
                "id": "64",
                "age": "64",
                "documents": [{"name": "nested", "link": "documents/nested.txt"}],
            },
            "documents": [{"name": "note", "link": "documents/note.txt"}],
        }
    )
    assert "subject" not in labels
    assert labels["documents"][0]["link"] == "documents/note.txt"


def test_save_keeps_upload_snapshot_and_reset_restores_it(tmp_path):
    stored = store_document(tmp_path, "note.txt", b"troponin rose")
    assert save_document_text(tmp_path, stored["link"], "") == ""
    assert (tmp_path / "documents" / "note.txt").read_text(encoding="utf-8") == ""
    assert (tmp_path / "documents" / "note.txt.original").read_bytes() == b"troponin rose"
    assert reset_document_text(tmp_path, stored["link"]) == "troponin rose"
    assert (tmp_path / "documents" / "note.txt").read_bytes() == b"troponin rose"


def test_first_save_snapshots_a_legacy_file(tmp_path):
    root = tmp_path / "documents"
    root.mkdir()
    (root / "note.txt").write_bytes("legacy note".encode("utf-8"))
    assert save_document_text(tmp_path, "documents/note.txt", "edited") == "edited"
    assert (root / "note.txt.original").read_bytes() == b"legacy note"
    assert (root / "note.txt").read_text(encoding="utf-8") == "edited"
    assert reset_document_text(tmp_path, "documents/note.txt") == "legacy note"


def test_reset_without_snapshot_keeps_the_current_text(tmp_path):
    root = tmp_path / "documents"
    root.mkdir()
    (root / "note.md").write_text("current", encoding="utf-8")
    assert reset_document_text(tmp_path, "documents/note.md") == "current"
    assert not (root / "note.md.original").exists()
    assert (root / "note.md").read_text(encoding="utf-8") == "current"


def test_pdf_save_edits_the_extract_and_reset_rereads_the_pdf(tmp_path, monkeypatch):
    calls = {"n": 0}

    def fake_extract(_data: bytes) -> str:
        calls["n"] += 1
        return "troponin rose" if calls["n"] == 1 else "reextracted"

    monkeypatch.setattr("app.signal_documents.extract_pdf_text", fake_extract)
    stored = store_document(tmp_path, "note.pdf", b"%PDF-1.4 fake")
    assert save_document_text(tmp_path, stored["link"], "typed over") == "typed over"
    assert (tmp_path / "documents" / "note.pdf").read_bytes() == b"%PDF-1.4 fake"
    assert (tmp_path / "documents" / "note.extract.txt").read_text(encoding="utf-8") == "typed over"
    assert not (tmp_path / "documents" / "note.pdf.original").exists()
    assert reset_document_text(tmp_path, stored["link"]) == "reextracted"
    assert (tmp_path / "documents" / "note.pdf").read_bytes() == b"%PDF-1.4 fake"
    assert (tmp_path / "documents" / "note.extract.txt").read_text(encoding="utf-8") == "reextracted"


def test_save_rejects_a_non_document(tmp_path):
    root = tmp_path / "documents"
    root.mkdir()
    (root / "note.bin").write_bytes(b"x")
    with pytest.raises(ValueError):
        save_document_text(tmp_path, "documents/note.bin", "no")


def test_merge_subject_documents_preserves_fields():
    merged = merge_subject_documents(
        {
            "fs": 500,
            "subject": {
                "id": "64",
                "documents": [{"name": "old", "link": "documents/old.txt"}],
            },
        },
        [{"name": "note", "link": "documents/note.txt"}],
    )
    assert merged["fs"] == 500
    assert "subject" not in merged
    assert [item["link"] for item in merged["documents"]] == [
        "documents/old.txt",
        "documents/note.txt",
    ]
