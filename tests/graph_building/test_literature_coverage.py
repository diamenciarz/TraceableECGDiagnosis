"""literature_coverage counts uncovered content sections, once each."""

from pathlib import Path

from langchain_core.documents import Document

from ecgpipeline.paths import REPO_ROOT
from graph_building.diagnosis_concepts import format_coverage, load_ledger, mark_sections_reviewed
from graph_building.tools import concept_ledger_tools


def _doc(source_id: str, title: str, body: str = "Criteria are stated here.") -> Document:
    file_name, version, index = source_id.split("/")
    return Document(
        page_content=body,
        metadata={
            "source_id": source_id,
            "file_name": file_name,
            "title": title,
            "version": version,
            "index": int(index),
        },
    )


def _docs() -> list[Document]:
    return [
        _doc("Book/V1/0", "Introduction"),
        _doc("Book/V1/1", "Type 1"),
        _doc("Book/V1/2", "Heading only", body="  \n"),
        _doc("Notes/V2/0", "Abbreviations"),
    ]


def test_coverage_counts_each_content_section_once():
    docs = _docs()
    empty = {"concepts": [], "reviewed": []}
    assert format_coverage(empty, docs) == "Book: 2/2\nNotes: 1/1"
    assert format_coverage(empty, docs, file="Book") == "V1/0: Introduction\nV1/1: Type 1"
    assert "Book/" not in format_coverage(empty, docs, file="Book")

    cited = {"concepts": [{"source_ids": ["Book/V1/1"]}], "reviewed": []}
    assert format_coverage(cited, docs) == "Book: 1/2\nNotes: 1/1"

    both = {
        "concepts": [{"source_ids": ["Book/V1/1"]}],
        "reviewed": [{"source_id": "Book/V1/1", "note": "also marked"}],
    }
    assert format_coverage(both, docs) == "Book: 1/2\nNotes: 1/1"

    done = {
        "concepts": [{"source_ids": ["Book/V1/1", "Notes/V2/0"]}],
        "reviewed": [{"source_id": "Book/V1/0"}, {"source_id": "Book/V1/0"}],
    }
    assert format_coverage(done, docs) == "Book: 0/2\nNotes: 0/1"
    assert format_coverage(done, docs, file="Book") == "0 uncovered."
    assert format_coverage(done, docs, file=" Notes ") == "0 uncovered."

    marked_empty = {"concepts": [], "reviewed": [{"source_id": "Book/V1/2"}]}
    assert format_coverage(marked_empty, docs) == "Book: 2/2\nNotes: 1/1"

    unknown = {"concepts": [], "reviewed": [{"source_id": "Book/V1/99"}]}
    assert format_coverage(unknown, docs) == "Book: 2/2\nNotes: 1/1"

    other_edition = {"concepts": [{"source_ids": ["Book/V2/0", "Book/V2/1"]}], "reviewed": []}
    assert format_coverage(other_edition, docs) == "Book: 2/2\nNotes: 1/1"

    builtin = {"concepts": [{"source_ids": ["-1"]}], "reviewed": []}
    assert format_coverage(builtin, docs) == "Book: 2/2\nNotes: 1/1"

    short = {"concepts": [], "reviewed": [{"source_id": "V1/0"}]}
    assert format_coverage(short, docs) == "Book: 2/2\nNotes: 1/1"


def test_coverage_matches_equivalent_source_id_spellings():
    docs = _docs()
    payload = {
        "concepts": [{"source_ids": "Book/V1/1"}],
        "reviewed": [
            {"source_id": " Book/v1/00 "},
            {"source_id": "notes/V2/0"},
        ],
    }
    assert format_coverage(payload, docs) == "Book: 0/2\nNotes: 1/1"
    assert format_coverage(payload, docs, file="Book") == "0 uncovered."

    duplicate_rows = [
        _doc("Book/V1/0", "Introduction"),
        _doc("Book/V1/0", "Introduction again"),
    ]
    assert format_coverage({"concepts": [], "reviewed": []}, duplicate_rows) == "Book: 1/1"
    assert (
        format_coverage({"concepts": [{"source_ids": ["Book/v1/0"]}], "reviewed": []}, duplicate_rows)
        == "Book: 0/1"
    )


def test_coverage_file_status_selects_new_and_updated_editions():
    docs = _docs()
    empty = {"concepts": [], "reviewed": []}
    assert format_coverage(empty, docs, file_status={}) == "Book: 2/2\nNotes: 1/1"
    assert (
        format_coverage(empty, docs, file_status={"Book": {"status": "new"}})
        == "Book: 2/2"
    )
    assert (
        format_coverage(
            empty,
            docs,
            file_status={"Book": {"status": "existing"}, "Notes": {"status": "updated"}},
        )
        == "Notes: 1/1"
    )
    assert (
        format_coverage(empty, docs, file_status={"Book": {"status": "existing"}})
        == "No content-bearing sections in the selected editions."
    )


def test_mark_sections_reviewed_lowers_the_uncovered_count(tmp_path: Path):
    docs = [_doc("Book/V1/0", "Introduction"), _doc("Book/V1/1", "Type 1")]
    assert format_coverage({"concepts": [], "reviewed": []}, docs) == "Book: 2/2"
    message = mark_sections_reviewed(tmp_path, ["Book/v1/00"], note="No condition.")
    assert message == "Marked 1 section(s) reviewed."
    assert format_coverage(load_ledger(tmp_path), docs) == "Book: 1/2"
    assert format_coverage(load_ledger(tmp_path), docs, file="Book") == "V1/1: Type 1"
    again = mark_sections_reviewed(tmp_path, ["Book/V1/0"], note="Still none.")
    assert again == "Marked 1 section(s) reviewed."
    assert format_coverage(load_ledger(tmp_path), docs) == "Book: 1/2"


def test_coverage_text_says_zero_means_accounted():
    tools = concept_ledger_tools(Path("."), [], write=False)
    coverage = next(tool for tool in tools if tool.name == "literature_coverage")
    description = coverage.description or ""
    assert "uncovered/content" in description
    assert "40/150" in description
    assert "leave it at zero" in description
    assert "until you record" not in description
    for relative in (
        "data/graph_building/agents/V4/skills/pipeline.md",
        "data/graph_building/agents/V3/skills/pipeline.md",
        "data/graph_building/agents/V2/skills/pipeline.md",
        "thesis/KnowledgeBaseBuilder.md",
    ):
        text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        assert "until you record a concept or mark" not in text
        assert "until that edition's ledger changes" not in text
