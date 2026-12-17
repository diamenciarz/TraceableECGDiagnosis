"""Markdown → sections converter, tested on synthetic Markdown only."""

import json
from pathlib import Path

from graph_building.book_data import load_book_section_index, load_documents
from literature.markdown_split import (
    convert_markdown_source,
    markdown_to_lines,
    merge_content_lines,
    parse_heading,
)
from literature.packages import load_interface
from literature.pipeline import build_package

SAMPLE = """\
# Sample Guideline

Intro line one
continues here.

Second paragraph.

---

## Thresholds

Some lead-specific cut-offs:

| Group | Lead | Cut-off |
|---|---|---|
| A | X1 | 2 units |
| B | X2 | 1 unit |

### Recommendations

1. First rule for
   group A.
2. Second rule.

> Quoted note.

## Code

```
# not a heading
value = 1
```

## Empty heading
### Child
Child body. ##
"""

FILES = (
    "documents.jsonl",
    "book_documents.jsonl",
    "section_index.txt",
    "book_section_index.txt",
    "hierarchy.json",
    "interface.py",
    "source.md",
)


def test_heading_rules():
    assert parse_heading("## Thresholds") == (2, "Thresholds")
    assert parse_heading("### Title ###") == (3, "Title")
    assert parse_heading("#no-space") is None
    assert parse_heading("```\n# not a heading\n```") is None


def test_blocks_keep_tables_lists_and_fences():
    items = markdown_to_lines(SAMPLE)
    assert "Intro line one continues here." in items
    assert "---" not in items
    table = next(item for item in items if item.startswith("| Group"))
    assert table.count("\n") == 3
    lists = next(item for item in items if item.startswith("1."))
    assert lists == "1. First rule for group A.\n2. Second rule."
    fence = next(item for item in items if item.startswith("```"))
    assert "# not a heading" in fence


def test_merge_separates_blocks():
    assert merge_content_lines(["a b", "", "| x |\n| y |"]) == "a b\n\n| x |\n| y |"
    assert merge_content_lines([]) == ""


def test_convert_writes_builder_layout(tmp_path: Path):
    md = tmp_path / "in.md"
    md.write_text(SAMPLE, encoding="utf-8")
    package = tmp_path / "Sample_Guideline"
    result = convert_markdown_source(md, package)

    version = package / "generated_documents" / "V1"
    assert result.output_dir == version
    assert (package / "original.md").read_text(encoding="utf-8") == SAMPLE
    for name in FILES:
        assert (version / name).is_file(), name
    assert load_interface(version).BOOK_TITLE == "Sample Guideline"

    docs = load_documents(version / "book_documents.jsonl")
    titles = [doc.metadata["title"] for doc in docs]
    assert titles == [
        "Sample Guideline",
        "Thresholds",
        "Recommendations",
        "Code",
        "Empty heading",
        "Child",
    ]
    by_title = {doc.metadata["title"]: doc for doc in docs}
    thresholds = by_title["Thresholds"]
    assert thresholds.metadata["heading_path"] == "Sample Guideline > Thresholds"
    assert thresholds.metadata["heading_level"] == 2
    assert "| A | X1 | 2 units |\n| B | X2 | 1 unit |" in thresholds.page_content
    assert by_title["Recommendations"].metadata["heading_path"] == (
        "Sample Guideline > Thresholds > Recommendations"
    )
    assert "> Quoted note." in by_title["Recommendations"].page_content
    assert "# not a heading" in by_title["Code"].page_content
    assert by_title["Empty heading"].metadata["has_content"] is False

    # documents.jsonl drops empty sections; the book_ variant keeps them.
    content_docs = load_documents(version / "documents.jsonl")
    assert "Empty heading" not in [doc.metadata["title"] for doc in content_docs]
    assert load_book_section_index(version / "book_section_index.txt")[1] == "Thresholds 1"

    hierarchy = json.loads((version / "hierarchy.json").read_text(encoding="utf-8"))
    assert hierarchy["title"] == "Sample Guideline"
    assert hierarchy["children"][0]["children"][0]["index"] == 1


def test_convert_is_deterministic_and_rebuild_stays_in_place(tmp_path: Path):
    md = tmp_path / "in.md"
    md.write_text(SAMPLE, encoding="utf-8")
    first = convert_markdown_source(md, tmp_path / "A")
    second = convert_markdown_source(md, tmp_path / "B")
    for name in FILES[:5]:
        assert (first.output_dir / name).read_bytes() == (second.output_dir / name).read_bytes()

    rebuilt = build_package(tmp_path / "A")
    assert rebuilt.version == "V1"
