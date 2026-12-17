import json
from pathlib import Path

import pytest

from app.book_diff import compute_book_diff_cached, compute_section_diffs, split_diff_sides, tokenize
from app.book_references import build_reference_index, parse_cite_ids
from app.book_service import get_book_payload
from app.models import BookSection, BookSectionMetadata


@pytest.fixture(autouse=True)
def _isolate_preferred_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.literature.load_preferred_versions", lambda path=None: {})


def test_parse_cite_ids_splits_comma_lists():
    assert parse_cite_ids("2,3") == ["2", "3"]
    assert parse_cite_ids(" 2, 3 ") == ["2", "3"]


def test_reference_index_maps_cites_to_articles():
    intro = BookSection(
        metadata=BookSectionMetadata(
            index=0,
            title="Introduction",
            heading_path="Introduction",
            file_name="BookA",
            version="V2",
            source_id="BookA/V2/0",
        ),
        page_content=r"Clinical descriptions. \cite{2,3}",
    )
    references = BookSection(
        metadata=BookSectionMetadata(
            index=1,
            title="References",
            heading_path="References",
            file_name="BookA",
            version="V2",
            source_id="BookA/V2/1",
        ),
        page_content="\\article{2} Herrick 1912.\n\\article{3} Friedberg 1939.",
    )
    index = build_reference_index([intro, references])
    assert index.articles["2"].section_id == "BookA/V2/1"
    assert [item.section_id for item in index.cited_from["2"]] == ["BookA/V2/0"]
    assert [item.title for item in index.cited_from["3"]] == ["Introduction"]


def test_split_diff_sides_matches_token_lcs():
    sides = split_diff_sides("old claim about STEMI", "new claim about STEMI")
    assert tokenize("old claim about STEMI")[0] == "old"
    removed = "".join(chunk["value"] for chunk in sides["left"] if chunk.get("removed"))
    added = "".join(chunk["value"] for chunk in sides["right"] if chunk.get("added"))
    assert "old" in removed
    assert "new" in added


def test_compute_section_diffs_keys_by_heading_path():
    left = [{"metadata": {"index": 0, "heading_path": "Introduction"}, "page_content": "old"}]
    right = [{"metadata": {"index": 0, "heading_path": "Introduction"}, "page_content": "new"}]
    diffs = compute_section_diffs(left, right)
    assert "Introduction" in diffs
    assert diffs["Introduction"]["added"] > 0
    assert diffs["Introduction"]["removed"] > 0


def test_compute_section_diffs_can_limit_to_requested_keys():
    left = [
        {"metadata": {"index": 0, "heading_path": "Introduction"}, "page_content": "old"},
        {"metadata": {"index": 1, "heading_path": "Methods"}, "page_content": "alpha"},
    ]
    right = [
        {"metadata": {"index": 0, "heading_path": "Introduction"}, "page_content": "new"},
        {"metadata": {"index": 1, "heading_path": "Methods"}, "page_content": "beta"},
    ]
    diffs = compute_section_diffs(left, right, ["Methods"])
    assert list(diffs) == ["Methods"]
    assert diffs["Methods"]["added"] > 0
    assert "Introduction" not in diffs


def test_compute_book_diff_cached_merges_requested_keys(tmp_path, monkeypatch):
    root = tmp_path / "ocr"
    for version, intro, methods in (
        ("V1", "old intro", "old methods"),
        ("V2", "new intro", "new methods"),
    ):
        jsonl = root / "BookA" / "generated_documents" / version / "book_documents.jsonl"
        jsonl.parent.mkdir(parents=True)
        jsonl.write_text(
            json.dumps({"page_content": intro, "metadata": {"index": 0, "heading_path": "Introduction"}})
            + "\n"
            + json.dumps({"page_content": methods, "metadata": {"index": 1, "heading_path": "Methods"}})
            + "\n",
            encoding="utf-8",
        )

    cache_file = tmp_path / "diff.json"
    monkeypatch.setattr("app.book_diff.document_diff_cache_path", lambda *_args, **_kwargs: cache_file)

    first = compute_book_diff_cached(root, "BookA", "V1", "V2", ["Introduction"])
    assert list(first["sections"]) == ["Introduction"]
    second = compute_book_diff_cached(root, "BookA", "V1", "V2", ["Methods"])
    assert set(second["sections"]) == {"Introduction", "Methods"}
    third = compute_book_diff_cached(root, "BookA", "V1", "V2", ["Introduction"])
    assert set(third["sections"]) == {"Introduction", "Methods"}
    cached_only = compute_book_diff_cached(root, "BookA", "V1", "V2", [])
    assert set(cached_only["sections"]) == {"Introduction", "Methods"}


def test_book_payload_includes_cached_references(tmp_path: Path):
    root = tmp_path / "ocr"
    jsonl = root / "BookA" / "generated_documents" / "V1" / "book_documents.jsonl"
    jsonl.parent.mkdir(parents=True)
    jsonl.write_text(
        '{"page_content": "See \\\\cite{2}", "metadata": {"index": 0, "title": "Intro", "heading_level": 1, "heading_path": "Intro"}}\n'
        '{"page_content": "\\\\article{2} Paper.", "metadata": {"index": 1, "title": "References", "heading_level": 1, "heading_path": "References"}}\n',
        encoding="utf-8",
    )
    payload = get_book_payload(root, "book_documents.jsonl", tmp_path, None)
    book = payload.documents[0]
    index = book.references_by_version["V1"]
    assert "2" in index.articles
    assert index.cited_from["2"][0].title == "Intro"
