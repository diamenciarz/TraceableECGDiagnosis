import json
from pathlib import Path

from graph_building.source_selection import SOURCE_SELECTION_ENV
from graph_building.corpus import (
    CorpusFile,
    SourceCatalog,
    classify_file_status,
    extract_file_names,
    scan_corpus,
    snapshot_builder_selection,
)


def test_scan_ocr_emergency_book():
    catalog = scan_corpus()
    names = [item.name for item in catalog.files]
    assert "ECG_Emergency_Decision_Making" in names
    item = catalog.by_name("ECG_Emergency_Decision_Making")
    assert item is not None
    assert item.latest_version.startswith("V")
    assert item.virtual_path == "data/ECG_Emergency_Decision_Making"
    assert item.jsonl_path.name == "book_documents.jsonl"
    assert item.jsonl_path.is_file()


def test_classify_file_status_new_updated_existing(tmp_path: Path):
    catalog = SourceCatalog(
        documents_root=tmp_path,
        files=[
            CorpusFile("BookA", "V2", ("V1", "V2"), tmp_path / "a.jsonl"),
            CorpusFile("BookB", "V1", ("V1",), tmp_path / "b.jsonl"),
            CorpusFile("BookC", "V1", ("V1",), tmp_path / "c.jsonl"),
        ],
    )
    parent = {
        "files": [
            {"name": "BookA", "latest_version": "V1"},
            {"name": "BookC", "latest_version": "V1"},
        ]
    }
    statuses = classify_file_status(catalog, parent)
    assert statuses["BookA"]["status"] == "updated"
    assert statuses["BookA"]["parent_version"] == "V1"
    assert statuses["BookA"]["latest_version"] == "V2"
    assert statuses["BookB"]["status"] == "new"
    assert statuses["BookB"]["parent_version"] is None
    assert statuses["BookC"]["status"] == "existing"
    assert extract_file_names(statuses) == {"BookA", "BookB"}
    assert extract_file_names(None) is None


def _write_book(root: Path, name: str, version: str, title: str) -> None:
    path = root / name / "generated_documents" / version / "book_documents.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"page_content": title, "metadata": {"index": 0, "title": title}}) + "\n",
        encoding="utf-8",
    )


def test_scan_corpus_uses_preferred_version(tmp_path: Path, monkeypatch):
    root = tmp_path / "literature"
    _write_book(root, "BookA", "V1", "old")
    _write_book(root, "BookA", "V2", "new")
    monkeypatch.setattr(
        "graph_building.corpus.load_preferred_versions",
        lambda path=None: {"BookA": "V1"},
    )
    catalog = scan_corpus(root)
    item = catalog.by_name("BookA")
    assert item is not None
    assert item.latest_version == "V1"
    assert item.jsonl_path == root / "BookA" / "generated_documents" / "V1" / "book_documents.jsonl"


def test_scan_corpus_falls_back_when_preferred_is_gone(tmp_path: Path, monkeypatch):
    root = tmp_path / "literature"
    _write_book(root, "BookA", "V1", "old")
    _write_book(root, "BookA", "V2", "new")
    monkeypatch.setattr(
        "graph_building.corpus.load_preferred_versions",
        lambda path=None: {"BookA": "V9"},
    )
    catalog = scan_corpus(root)
    item = catalog.by_name("BookA")
    assert item is not None
    assert item.latest_version == "V2"


def test_scan_corpus_filters_by_source_selection_env(tmp_path: Path, monkeypatch):
    root = tmp_path / "literature"
    _write_book(root, "BookA", "V1", "a")
    _write_book(root, "BookB", "V2", "b")
    selection = tmp_path / "source_selection.json"
    selection.write_text(
        json.dumps({"files": [{"name": "BookA", "version": "V1", "sections": [0]}]}),
        encoding="utf-8",
    )
    monkeypatch.setenv(SOURCE_SELECTION_ENV, str(selection))
    monkeypatch.setattr("graph_building.corpus.load_preferred_versions", lambda path=None: {})
    catalog = scan_corpus(root)
    assert [item.name for item in catalog.files] == ["BookA"]
    assert catalog.by_name("BookA").latest_version == "V1"
    catalog_all = scan_corpus(root, apply_run_filter=False)
    assert {item.name for item in catalog_all.files} == {"BookA", "BookB"}


def test_snapshot_builder_selection_skips_disabled_sources(tmp_path: Path, monkeypatch):
    root = tmp_path / "literature"
    _write_book(root, "BookA", "V1", "a")
    _write_book(root, "BookA", "V2", "newer")
    _write_book(root, "BookB", "V1", "b")
    monkeypatch.setattr("graph_building.corpus.load_preferred_versions", lambda path=None: {"BookA": "V1"})
    monkeypatch.setattr("graph_building.corpus.load_builder_enabled_sources", lambda path=None: {"BookA"})
    rows = snapshot_builder_selection(root)
    assert rows == [{"name": "BookA", "version": "V1", "sections": [0]}]
