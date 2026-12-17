"""Section structure suffixes and related-section rules (STA-192).

Expected values come from the heading/table/box/neighbour rules in
``section_structure.py``, not from a recorded list_sections dump.
"""

from __future__ import annotations

from langchain_core.documents import Document

from graph_building.section_structure import (
    SectionStructure,
    build_section_structure_index_from_documents,
    build_section_structure_index_from_ledger,
    format_list_sections_structure_suffix,
    parent_heading,
    related_section_ids,
    section_structure_from_document,
    section_structure_from_section_id,
)


def _doc(
    section_id: str,
    *,
    heading: str = "",
    title: str = "",
    table: str = "",
    figure: str = "",
) -> Document:
    file_name, version, index = section_id.split("/")
    return Document(
        page_content="body",
        metadata={
            "file_name": file_name,
            "version": version,
            "index": int(index),
            "source_id": section_id,
            "heading_path": heading,
            "title": title,
            "table_number": table,
            "figure_number": figure,
        },
    )


def test_parent_heading_splits_on_arrow_separator():
    assert parent_heading("") == ""
    assert parent_heading("Chapter") == ""
    assert parent_heading("Chapter > Table 3") == "Chapter"
    assert parent_heading("A > B > C") == "A > B"


def test_suffix_order_is_heading_then_neighbours_then_table_figure_box():
    structure = SectionStructure(
        section_id="Book/V1/2",
        heading_path="Chapter > BOX 1 Criteria",
        prev_section_id="Book/V1/1",
        next_section_id="Book/V1/3",
        table_number="3",
        figure_number="2",
        is_box=True,
        file_name="Book",
        version="V1",
        index=2,
    )
    suffix = format_list_sections_structure_suffix(structure)
    assert suffix.startswith(" | ")
    parts = [part.strip() for part in suffix.split("|") if part.strip()]
    assert parts == [
        "heading_path: Chapter > BOX 1 Criteria",
        "prev: Book/V1/1",
        "next: Book/V1/3",
        "table: 3",
        "figure: 2",
        "box",
    ]
    empty = SectionStructure(
        section_id="Book/V1/0",
        heading_path="",
        prev_section_id="",
        next_section_id="",
        table_number="",
        figure_number="",
        is_box=False,
        file_name="Book",
        version="V1",
        index=0,
    )
    assert format_list_sections_structure_suffix(empty) == ""


def test_table_number_prefers_metadata_over_the_title_blob():
    structure = section_structure_from_document(
        _doc("Book/V1/1", heading="Intro", title="Preface without a table word", table="9"),
        [_doc("Book/V1/1", heading="Intro", title="Preface without a table word", table="9")],
        0,
    )
    assert structure is not None
    assert structure.table_number == "9"


def test_table_figure_and_box_come_from_title_blob_when_metadata_empty():
    documents = [
        _doc("Book/V1/0", heading="Intro", title="Preface"),
        _doc("Book/V1/1", heading="STEMI", title="Table 4-2 cut-offs and Figure 3.1"),
        _doc("Book/V1/2", heading="STEMI", title="BOX 2: exceptions"),
    ]
    middle = section_structure_from_document(documents[1], documents, 1)
    assert middle is not None
    assert middle.prev_section_id == "Book/V1/0"
    assert middle.next_section_id == "Book/V1/2"
    assert middle.table_number == "4-2"
    assert middle.figure_number == "3.1"
    assert middle.is_box is False
    box = section_structure_from_document(documents[2], documents, 2)
    assert box is not None
    assert box.is_box is True
    assert box.prev_section_id == "Book/V1/1"
    assert box.next_section_id == ""


def test_related_sections_include_self_neighbours_index_and_shared_table_or_parent():
    documents = [
        _doc("Book/V1/10", heading="Chapter > Table 3 Q waves", table="3"),
        _doc("Book/V1/11", heading="Chapter > Prior MI criteria"),
        _doc("Book/V1/12", heading="Chapter > Other", table="3"),
        _doc("Other/V1/0", heading="Unrelated"),
    ]
    index = build_section_structure_index_from_documents(documents)
    related = related_section_ids("Book/V1/10", index)
    assert "Book/V1/10" in related
    assert "Book/V1/11" in related  # next neighbour and index ± 1
    assert "Book/V1/12" in related  # same table number 3
    assert "Other/V1/0" not in related
    missing = related_section_ids("", index)
    assert missing == set()


def test_ledger_index_parses_section_ids_and_skips_empty_ledger():
    assert build_section_structure_index_from_ledger({}) == {}
    assert build_section_structure_index_from_ledger({"sections": "nope"}) == {}
    index = build_section_structure_index_from_ledger(
        {"sections": {"Book/V2/4": {"status": "done"}, "not-an-id": {"status": "pending"}}}
    )
    parsed = section_structure_from_section_id("Book/V2/4")
    assert parsed is not None
    assert parsed.file_name == "Book"
    assert parsed.version == "V2"
    assert parsed.index == 4
    assert index["Book/V2/4"].index == 4
    assert "not-an-id" in index
