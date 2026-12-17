"""original_format on source and extractor document payloads."""

import json
from pathlib import Path

import pytest

from app.extractor_service import get_package_documents
from app.source_service import get_sources_payload


def _write_section(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "page_content": text,
                "metadata": {
                    "index": 0,
                    "title": "Synthetic",
                    "heading_level": 1,
                    "heading_path": "Synthetic",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )


def test_sources_payload_original_format(tmp_path: Path):
    package = tmp_path / "Guide"
    _write_section(package / "generated_documents" / "V1" / "book_documents.jsonl", "hello")
    (package / "original.md").write_text("# hi\n", encoding="utf-8")

    payload = get_sources_payload(["Guide/V1/0", "Guide/V1/9", "-1"], tmp_path)
    assert payload.sources["Guide/V1/0"].original_format == "markdown"
    assert payload.sources["Guide/V1/0"].page_content == "hello"
    assert payload.sources["Guide/V1/9"].original_format == "text"
    assert payload.sources["-1"].original_format == "text"
    assert payload.sources["-1"].title == "Base Graph Nodes"

    (package / "original.md").unlink()
    (package / "original.pdf").write_bytes(b"%PDF-1.4")
    pdf = get_sources_payload(["Guide/V1/0"], tmp_path)
    assert pdf.sources["Guide/V1/0"].original_format == "pdf"

    (package / "original.pdf").unlink()
    (package / "original.txt").write_text("plain\n", encoding="utf-8")
    text = get_sources_payload(["Guide/V1/0"], tmp_path)
    assert text.sources["Guide/V1/0"].original_format == "text"


def test_package_documents_include_original_format(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.extractor_service.LITERATURE_ROOT", tmp_path)
    package = tmp_path / "Guide"
    _write_section(package / "generated_documents" / "V1" / "book_documents.jsonl", "synthetic section")
    (package / "original.md").write_text("# Synthetic\n", encoding="utf-8")

    documents = get_package_documents("Guide")["documents"]
    assert documents[0]["original_format"] == "markdown"
    assert documents[0]["file_name"] == "Guide"
    assert documents[0]["sections"][0]["page_content"] == "synthetic section"
