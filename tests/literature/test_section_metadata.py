"""Source metadata, section join, and opt-in scanned-page ingest. No model calls."""

from __future__ import annotations

import json
from pathlib import Path

import pdfplumber
import pytest

from ecgpipeline.cli import main
from ecgpipeline.paths import LITERATURE_ROOT
from graph_building.corpus import format_section_header, load_jsonl_sections
from graph_building.runner import _sources_for_manifest
from literature.extractor.page_media import (
    FIGURE_OPEN,
    IMAGE_TABLE_HEADER,
    TABLE_HEADER,
    VISION_PROMPT,
)
from literature.packages import discover_packages
from literature.scanned import (
    NEAR_EMPTY_TEXT_CHARS,
    ScanIngestError,
    ingest_scanned_pages,
    is_near_empty_text,
    near_empty_page_numbers,
)
from literature.sections import (
    SCANNED_SECTION_INDEX_BASE,
    assign_page_ranges,
    load_sections,
    source_last_page,
    span_kinds_for_text,
)
from literature.source_metadata import (
    SourceMetadataError,
    load_source_metadata,
    validate_source_metadata,
)
from run_records import load_manifest, load_provenance, read_run_log, start_manifest

FOURTH = "Fourth_Definition_of_MI_2018"
WELLENS = "ECG_Emergency_Decision_Making"
AHA_2009 = "AHA_Ischemia_Infarction_2009_PartVI"
AHA_2007 = "AHA_Standard_Statements_2007_PartII"


def _valid(**overrides: object) -> dict:
    payload = {
        "source_id": "Example",
        "version": "2006",
        "title": "Example title",
        "authors": ["Ada Lovelace"],
        "year": 2006,
        "edition": None,
        "document_type": "textbook",
        "publisher": "Example Press",
    }
    payload.update(overrides)
    return payload


def _write_raw_source(path: Path, pages: int) -> None:
    from docx import Document

    document = Document()
    for page in range(1, pages + 1):
        document.add_paragraph(f"===== PAGE {page} =====")
        document.add_paragraph(f"Body of page {page}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(path))


def _write_pdf(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        blank = plt.figure(figsize=(6, 4))
        pdf.savefig(blank)
        plt.close(blank)
        text = plt.figure(figsize=(6, 4))
        text.text(0.05, 0.8, "Synthetic text layer with enough characters to stay above the cutoff.")
        pdf.savefig(text)
        plt.close(text)
        short = plt.figure(figsize=(6, 4))
        short.text(0.05, 0.8, "Hi")
        pdf.savefig(short)
        plt.close(short)


def _record(index: int, title: str, start: int, content: str, **meta: object) -> dict:
    metadata = {
        "index": index,
        "heading_level": 1,
        "title": title,
        "start_page": start,
        "heading_path": title,
        "chunk_type": "section",
        "has_content": bool(content.strip()),
    }
    metadata.update(meta)
    return {"metadata": metadata, "page_content": content}


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def _package(
    tmp_path: Path,
    name: str = "MetaBook",
    *,
    pdf: bool = False,
    source: bool = True,
    versions: dict[str, list[dict]] | None = None,
    source_overrides: dict | None = None,
) -> Path:
    package = tmp_path / name
    package.mkdir(parents=True, exist_ok=True)
    if source:
        payload = _valid(source_id=name, title=f"{name} title")
        if source_overrides:
            payload.update(source_overrides)
        (package / "source.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if versions is None:
        versions = {"V1": [_record(0, "Intro", 1, "Synthetic section body.")]}
    for version, records in versions.items():
        _write_jsonl(package / "generated_documents" / version / "book_documents.jsonl", records)
    if pdf:
        _write_pdf(package / "original.pdf")
    return package


class FakeLLM:
    def __init__(self, answer: str, *, cost: float = 0.5) -> None:
        self.answer = answer
        self.cost = cost
        self.calls: list = []
        self.model_name = "fake-vision"

    def invoke(self, messages):
        self.calls.append(messages)

        class Response:
            content = self.answer
            usage_metadata = {
                "input_tokens": 10,
                "output_tokens": 4,
                "cost": self.cost,
            }

        return Response()


def test_schema_accepts_null_descriptive_fields_and_rejects_bad_shapes():
    meta = validate_source_metadata(_valid(edition=None, authors=None, year=None, document_type=None))
    assert meta.edition is None and meta.authors is None and meta.year is None
    assert meta.document_type is None
    assert meta.as_dict()["authors"] is None

    missing = _valid()
    missing.pop("publisher")
    bad = [
        missing,
        _valid(source_id=""),
        _valid(document_type="press_release"),
        _valid(year="2018"),
        _valid(authors=["Ada", ""]),
        _valid(authors="Ada"),
        _valid(extra=True),
        _valid(version=""),
    ]
    for payload in bad:
        with pytest.raises(SourceMetadataError):
            validate_source_metadata(payload)


def test_every_package_source_file_matches_the_schema():
    packages = discover_packages(LITERATURE_ROOT)
    # STA-463 added the six Track A/B PDF packages next to the original four.
    names = {item.name for item in packages}
    assert {AHA_2009, AHA_2007, WELLENS, FOURTH} <= names
    assert names - {AHA_2009, AHA_2007, WELLENS, FOURTH} == {
        "ECG_Critical_Care_Do_Not_Miss_MI_2022",
        "JCS_JHRS_Arrhythmia_Diagnosis_Guideline_2022",
        "J_Wave_Syndromes_Expert_Consensus_2016",
        "SBC_Chest_Pain_Emergency_Guideline_2025",
        "SBC_ECG_Reporting_Guidelines_2022",
        "Updated_ECG_Classification_of_ACS_Nikus_2014",
    }
    for package in packages:
        loaded = load_source_metadata(package)
        assert loaded is not None
        assert loaded.source_id == package.name
        assert loaded.as_dict() == json.loads((package / "source.json").read_text(encoding="utf-8"))


def test_source_files_keep_only_values_stated_by_the_documents():
    fourth = load_source_metadata(LITERATURE_ROOT / FOURTH)
    assert fourth is not None
    assert fourth.title == "Fourth universal definition of myocardial infarction (2018)"
    assert fourth.year == 2018
    assert fourth.edition == "Fourth"
    assert fourth.version == "2018"
    assert fourth.document_type == "consensus_statement"
    assert fourth.publisher is not None
    assert "Oxford University Press" in fourth.publisher
    assert "World Heart Foundation" in fourth.publisher
    assert "World Heart Federation" not in fourth.publisher
    assert fourth.authors is not None
    assert len(fourth.authors) == 39
    assert fourth.authors[0] == "Kristian Thygesen"
    assert fourth.authors[-1] == "Keith A. A. Fox"
    assert "Patrick T. O\u2019Gara" in fourth.authors
    assert "David Hasdai" not in fourth.authors

    part_vi = load_source_metadata(LITERATURE_ROOT / AHA_2009)
    assert part_vi is not None
    assert part_vi.year == 2009 and part_vi.version == "2009"
    assert part_vi.edition is None
    assert part_vi.document_type == "scientific_statement"
    assert part_vi.authors is not None and part_vi.authors[0] == "Galen S. Wagner, MD"
    assert part_vi.publisher == (
        "American Heart Association; American College of Cardiology Foundation; Heart Rhythm Society"
    )

    part_ii = load_source_metadata(LITERATURE_ROOT / AHA_2007)
    assert part_ii is not None
    assert part_ii.year == 2007 and part_ii.version == "2007"
    assert part_ii.edition is None and part_ii.document_type == "scientific_statement"
    assert part_ii.authors == ("Jay W. Mason, MD", "E. William Hancock, MD", "Leonard S. Gettes, MD")

    wellens = load_source_metadata(LITERATURE_ROOT / WELLENS)
    assert wellens is not None
    assert wellens.title == "The ECG in Emergency Decision Making"
    assert wellens.year == 2006 and wellens.version == "2006"
    assert wellens.edition == "Second edition"
    assert wellens.document_type == "textbook"
    assert wellens.publisher == "Elsevier"
    assert wellens.authors == ("Hein J.J. Wellens", "Mary Conover")


def test_loader_joins_source_fields_without_writing_them_into_the_jsonl(tmp_path: Path):
    package = _package(
        tmp_path,
        versions={
            "V1": [
                _record(0, "Chapter / Section", 1, "Lead wording stays on the page."),
                _record(1, "Later", 4, ""),
            ],
            "V2": [_record(0, "Newer", 2, "Later edition body.")],
        },
    )
    jsonl = package / "generated_documents" / "V1" / "book_documents.jsonl"
    before = jsonl.read_text(encoding="utf-8")
    assert "year" not in before and "document_type" not in before

    views = load_sections(package, version="V1")
    assert jsonl.read_text(encoding="utf-8") == before
    assert [view.index for view in views] == [0, 1]
    assert views[0].source_id == "MetaBook"
    assert views[0].citation_id == "MetaBook/V1/0"
    assert views[0].source_version == "2006"
    assert views[0].year == 2006
    assert views[0].document_type == "textbook"
    assert views[0].heading_path == "Chapter / Section"
    assert (views[0].page_start, views[0].page_end) == (1, 4)
    assert (views[1].page_start, views[1].page_end) == (4, 4)
    assert views[0].span_kinds == ("verbatim",)
    assert views[1].span_kinds == ()
    assert "year" not in views[0].as_metadata()["source_id"]
    assert views[0].as_metadata()["source_id"] == "MetaBook/V1/0"
    assert views[0].as_metadata()["literature_source_id"] == "MetaBook"

    assert load_sections(package)[0].title == "Newer"
    assert load_sections(package)[0].extractor_version == "V2"


def test_page_range_stops_at_the_next_heading_and_keeps_an_explicit_end(tmp_path: Path):
    package = _package(
        tmp_path,
        versions={
            "V1": [
                _record(0, "A", 2, "alpha", end_page=7),
                _record(1, "B", 8, "beta"),
                _record(2, "C", 8, "gamma"),
                _record(3, "D", 11, "delta"),
            ]
        },
    )
    scanned = package / "generated_documents" / "V1" / "scanned_sections.jsonl"
    _write_jsonl(
        scanned,
        [
            _record(
                SCANNED_SECTION_INDEX_BASE + 4,
                "Page 4",
                4,
                FIGURE_OPEN + "a line]",
                end_page=4,
                scanned=True,
                chunk_type="scanned_page",
                heading_path="Page 4",
            )
        ],
    )
    views = load_sections(package, version="V1")
    plain = [view for view in views if not view.scanned]
    assert [(view.page_start, view.page_end) for view in plain] == [(2, 7), (8, 8), (8, 11), (11, 11)]
    assert views[-1].scanned is True
    assert (views[-1].page_start, views[-1].page_end) == (4, 4)
    assert views[-1].span_kinds == ("figure_description",)
    assert views[-1].year == 2006


def _plain_package(tmp_path: Path, name: str, records: list[dict]) -> Path:
    return _package(tmp_path, name=name, versions={"V1": records})


def _spans_for(version: Path, *sections: dict) -> list[tuple[int, int]]:
    from literature.build import _section_page_spans

    book = _book(*sections)
    last = source_last_page(version)
    return list(_section_page_spans(book, last_page=last).values())


def test_last_section_ends_on_the_page_objects_count(tmp_path: Path):
    package = _plain_package(
        tmp_path,
        "FromObjects",
        [
            _record(0, "Early", 2, "alpha"),
            _record(1, "Late", 4, "beta"),
        ],
    )
    version = package / "generated_documents" / "V1"
    (version / "page_objects.json").write_text(
        json.dumps(
            [
                {"page": 1, "tables": [], "figures": []},
                {"page": 4, "tables": [], "figures": []},
                {
                    "page": 9,
                    "tables": [{"origin": "layout", "number": "4"}],
                    "figures": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    _write_pdf(package / "original.pdf")
    _write_raw_source(version / "raw_source.docx", 20)
    scanned = version / "scanned_sections.jsonl"
    _write_jsonl(
        scanned,
        [
            _record(
                SCANNED_SECTION_INDEX_BASE + 3,
                "Page 3",
                3,
                "scan line",
                end_page=3,
                scanned=True,
                chunk_type="scanned_page",
                heading_path="Page 3",
            )
        ],
    )

    views = load_sections(package, version="V1")
    plain = [view for view in views if not view.scanned]
    assert [(view.page_start, view.page_end) for view in plain] == [(2, 4), (4, 9)]
    assert views[-1].scanned is True
    assert (views[-1].page_start, views[-1].page_end) == (3, 3)
    assert _spans_for(
        version,
        _heading("Early", 2, "alpha"),
        _heading("Late", 4, "beta"),
    ) == [(2, 4), (4, 9)]

    documents = load_jsonl_sections(
        version / "book_documents.jsonl",
        file_name=package.name,
        version="V1",
    )
    assert [(item.metadata["page_start"], item.metadata["page_end"]) for item in documents] == [
        (2, 4),
        (4, 9),
        (3, 3),
    ]

    from literature.build import build_document_records

    stamped = build_document_records(
        _book(_heading("Late", 4, "no image header")),
        include_empty=True,
        page_objects_path=version / "page_objects.json",
    )
    assert stamped[0]["metadata"]["table_number"] == "4"

    past_the_source = [{"start_page": 15}]
    assign_page_ranges(past_the_source, last_page=9)
    assert (past_the_source[0]["page_start"], past_the_source[0]["page_end"]) == (15, 15)
    explicit = [{"start_page": 4, "end_page": 6}]
    assign_page_ranges(explicit, last_page=9)
    assert explicit[0]["page_end"] == 6


def test_last_section_ends_on_the_raw_source_page_count(tmp_path: Path):
    package = _plain_package(
        tmp_path,
        "FromRaw",
        [
            _record(0, "Early", 3, "alpha"),
            _record(1, "Late", 5, "beta"),
        ],
    )
    version = package / "generated_documents" / "V1"
    _write_raw_source(version / "raw_source.docx", 8)
    assert source_last_page(version) == 8

    views = [view for view in load_sections(package, version="V1") if not view.scanned]
    assert [(view.page_start, view.page_end) for view in views] == [(3, 5), (5, 8)]
    assert _spans_for(
        version,
        _heading("Early", 3, "alpha"),
        _heading("Late", 5, "beta"),
    ) == [(3, 5), (5, 8)]

    documents = load_jsonl_sections(
        version / "book_documents.jsonl",
        file_name=package.name,
        version="V1",
    )
    assert documents[-1].metadata["page_end"] == 8


def test_last_section_ends_on_the_original_pdf_page_count(tmp_path: Path):
    package = _plain_package(
        tmp_path,
        "FromPdf",
        [
            _record(0, "Early", 1, "alpha"),
            _record(1, "Late", 2, "beta"),
        ],
    )
    _write_pdf(package / "original.pdf")
    version = package / "generated_documents" / "V1"
    _write_raw_source(version / "raw_source.docx", 8)
    assert source_last_page(version) == 3

    views = [view for view in load_sections(package, version="V1") if not view.scanned]
    assert [(view.page_start, view.page_end) for view in views] == [(1, 2), (2, 3)]

    pdf_only = _plain_package(
        tmp_path,
        "PdfOnly",
        [_record(0, "Only", 1, "alpha")],
    )
    _write_pdf(pdf_only / "original.pdf")
    only = load_sections(pdf_only, version="V1")
    assert (only[0].page_start, only[0].page_end) == (1, 3)


def test_last_section_stays_on_its_start_page_without_a_page_count(tmp_path: Path):
    package = _plain_package(
        tmp_path,
        "NoCount",
        [
            _record(0, "Early", 2, "alpha"),
            _record(1, "Late", 6, "beta"),
        ],
    )
    version = package / "generated_documents" / "V1"
    (version / "page_objects.json").write_text(
        json.dumps([{"tables": [], "figures": []}]),
        encoding="utf-8",
    )
    assert source_last_page(version) is None
    views = [view for view in load_sections(package, version="V1") if not view.scanned]
    assert [(view.page_start, view.page_end) for view in views] == [(2, 6), (6, 6)]
    assert _spans_for(
        version,
        _heading("Early", 2, "alpha"),
        _heading("Late", 6, "beta"),
    ) == [(2, 6), (6, 6)]

    scanned = [{"start_page": 3, "end_page": 5, "scanned": True}, {"start_page": 8, "scanned": True}]
    assign_page_ranges(scanned, last_page=20)
    assert [(row["page_start"], row["page_end"]) for row in scanned] == [(3, 5), (8, 8)]


def test_span_kinds_follow_vision_markers_and_leave_layout_tables_verbatim():
    prose = "Lead III is elevated.\n" + TABLE_HEADER + "\n- Alpha: Cut-off: 1\n"
    assert span_kinds_for_text(prose) == ("verbatim",)
    image_table = IMAGE_TABLE_HEADER + "\n- Alpha: Cut-off: 1\n"
    assert span_kinds_for_text(image_table) == ("table_transcription",)
    figure = FIGURE_OPEN + "a tracing]"
    assert span_kinds_for_text(figure) == ("figure_description",)
    mixed = "Body line\n" + image_table + figure
    assert span_kinds_for_text(mixed) == ("verbatim", "table_transcription", "figure_description")
    assert span_kinds_for_text("unmarked vision text", scanned=True) == ("page_transcription",)
    assert "verbatim" not in span_kinds_for_text("unmarked vision text", scanned=True)
    assert span_kinds_for_text(figure, scanned=True) == ("figure_description",)
    scanned_mixed = "page line\n" + image_table + figure
    assert span_kinds_for_text(scanned_mixed, scanned=True) == (
        "page_transcription",
        "table_transcription",
        "figure_description",
    )
    assert "verbatim" not in span_kinds_for_text(scanned_mixed, scanned=True)
    assert span_kinds_for_text("") == ()


def test_ingest_stamps_object_numbers_from_headers_not_prose():
    from literature.build import _to_record
    from literature.extractor.page_media import figure_line, image_table_header, object_numbers
    from literature.scanned import _section_record

    numbered = (
        "See Table 9 and Figure 8.\n"
        + image_table_header("2")
        + "\n- Row: n: 1\n"
        + figure_line("a box", "4")
    )
    record = _to_record(
        0,
        {"level": 1, "title": "Table 9 is mentioned", "start_page": 3, "content": numbered},
        ["Book", "Table 9 is mentioned"],
        True,
    )
    assert record["metadata"]["table_number"] == "2"
    assert record["metadata"]["figure_number"] == "4"
    assert "table_transcription" in record["metadata"]["span_kinds"]

    prose = _to_record(
        1,
        {
            "level": 1,
            "title": "Table 9",
            "start_page": 4,
            "content": "See Table 9 and Figure 8 in the caption.",
        },
        ["Book", "Table 9"],
        True,
    )
    assert prose["metadata"]["table_number"] is None
    assert prose["metadata"]["figure_number"] is None
    assert object_numbers(image_table_header("2") + "\n- a\n" + image_table_header("3") + "\n- b\n") == (
        None,
        None,
    )
    assert object_numbers(image_table_header("2") + "\n- a\n" + image_table_header() + "\n- b\n")[0] is None

    scanned = _section_record(4, "plain scan\n" + image_table_header("7") + "\n- Row: 1\n")
    assert scanned["metadata"]["table_number"] == "7"
    assert scanned["metadata"]["figure_number"] is None
    assert scanned["metadata"]["span_kinds"] == ["page_transcription", "table_transcription"]
    assert "verbatim" not in scanned["metadata"]["span_kinds"]

    package_view_text = "Caption says Table 2.\n" + image_table_header("5") + "\n- Row: n: 1\n"
    assert span_kinds_for_text(package_view_text) == ("verbatim", "table_transcription")


def _heading(title: str, start: int, content: str, *, children: list | None = None) -> dict:
    return {
        "level": 1,
        "title": title,
        "start_page": start,
        "content": content,
        "children": children or [],
    }


def _book(*sections: dict) -> dict:
    return {
        "title": "Book",
        "level": 0,
        "start_page": 1,
        "content": "",
        "children": list(sections),
    }


def test_layout_tables_on_the_sections_pages_join_image_headers(tmp_path: Path):
    from literature.build import build_document_records
    from literature.extractor.page_media import figure_line, image_table_header

    book = _book(
        _heading("Early", 2, "Caption says Table 9.\n" + image_table_header("4") + "\n- a: 1\n"),
        _heading("Gap", 5, ""),
        _heading("Next", 8, image_table_header("4") + "\n- b: 2\n" + figure_line("a box", "8")),
        _heading("Last", 11, "tail " + image_table_header("6") + "\n- c: 3\n"),
    )
    # Early runs 2-5, Gap 5-8, Next 8-11. Last runs 11-12, the highest
    # page listed in page_objects.json. Page 12's layout table is also "6".
    sidecar = tmp_path / "page_objects.json"
    sidecar.write_text(
        json.dumps(
            [
                {"page": 3, "tables": [{"origin": "layout", "number": "4"}], "figures": []},
                {"page": 5, "tables": [{"origin": "layout", "number": "4"}], "figures": []},
                {"page": 7, "tables": [{"origin": "layout", "number": "9"}], "figures": []},
                {"page": 9, "tables": [{"origin": "layout", "number": "1"}], "figures": []},
                {"page": 10, "tables": [{"origin": "layout", "number": None}], "figures": []},
                {"page": 11, "tables": [{"origin": "layout", "number": "6"}], "figures": []},
                {"page": 12, "tables": [{"origin": "layout", "number": "6"}], "figures": []},
            ]
        ),
        encoding="utf-8",
    )
    content_rows = build_document_records(book, include_empty=False, page_objects_path=sidecar)
    all_rows = build_document_records(book, include_empty=True, page_objects_path=sidecar)
    by_title = {row["metadata"]["title"]: row["metadata"] for row in all_rows}
    assert by_title["Early"]["table_number"] == "4"
    assert by_title["Early"]["figure_number"] is None
    assert by_title["Gap"]["table_number"] is None
    assert by_title["Next"]["table_number"] is None
    assert by_title["Next"]["figure_number"] == "8"
    assert by_title["Last"]["table_number"] == "6"
    assert [row["metadata"]["table_number"] for row in content_rows] == ["4", None, "6"]

    missing = tmp_path / "absent" / "page_objects.json"
    header_only = build_document_records(book, include_empty=False, page_objects_path=missing)
    assert [row["metadata"]["table_number"] for row in header_only] == ["4", "4", "6"]
    assert header_only[1]["metadata"]["figure_number"] == "8"

    no_path = build_document_records(book, include_empty=False)
    assert [row["metadata"]["table_number"] for row in no_path] == ["4", "4", "6"]


def test_scanned_page_includes_layout_tables_on_that_page(tmp_path: Path):
    from literature.extractor.page_media import figure_line, image_table_header
    from literature.scanned import _section_record

    sidecar = tmp_path / "page_objects.json"
    sidecar.write_text(
        json.dumps(
            [
                {"page": 4, "tables": [{"origin": "layout", "number": "7"}], "figures": []},
                {"page": 5, "tables": [{"origin": "layout", "number": "3"}], "figures": []},
            ]
        ),
        encoding="utf-8",
    )
    agreed = _section_record(
        4,
        "plain scan\n" + image_table_header("7") + "\n- Row: 1\n",
        page_objects_path=sidecar,
    )
    assert agreed["metadata"]["table_number"] == "7"
    other = tmp_path / "other.json"
    other.write_text(
        json.dumps([{"page": 4, "tables": [{"origin": "layout", "number": "8"}], "figures": []}]),
        encoding="utf-8",
    )
    vetoed = _section_record(
        4,
        image_table_header("7") + "\n- Row: 1\n" + figure_line("a trace", "2"),
        page_objects_path=other,
    )
    assert vetoed["metadata"]["table_number"] is None
    assert vetoed["metadata"]["figure_number"] == "2"
    layout_only = _section_record(5, "scan prose", page_objects_path=sidecar)
    assert layout_only["metadata"]["table_number"] == "3"
    untouched = _section_record(4, "plain scan\n" + image_table_header("7") + "\n- Row: 1\n")
    assert untouched["metadata"]["table_number"] == "7"


def test_scan_ingest_stamps_layout_tables_from_the_version_sidecar(tmp_path: Path):
    package = _package(tmp_path, pdf=True)
    version = package / "generated_documents" / "V1"
    (version / "page_objects.json").write_text(
        json.dumps(
            [
                {"page": 1, "tables": [{"origin": "layout", "number": "6"}], "figures": []},
                {"page": 3, "tables": [{"origin": "layout", "number": None}], "figures": []},
            ]
        ),
        encoding="utf-8",
    )
    from literature.extractor.page_media import image_table_header

    llm = FakeLLM(image_table_header("6") + "\n- Row: n: 1\n")
    result = ingest_scanned_pages(package, vision=True, llm=llm, run_dir=tmp_path / "scan-run")
    assert result.pages == [1, 3]
    rows = [
        json.loads(line)
        for line in (version / "scanned_sections.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["metadata"]["table_number"] == "6"
    assert rows[0]["metadata"]["figure_number"] is None
    assert rows[1]["metadata"]["table_number"] is None


def test_build_version_points_stamping_at_page_objects_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    version = tmp_path / "Pkg" / "generated_documents" / "V1"
    version.mkdir(parents=True)
    (version / "interface.py").write_text(
        "BOOK_TITLE = 'Synthetic'\n"
        "def load_lines(version_dir):\n"
        "    return []\n"
        "def is_page_break(line):\n"
        "    return False\n"
        "def parse_heading(line):\n"
        "    return None\n"
        "def merge_content_lines(lines):\n"
        "    return ''\n",
        encoding="utf-8",
    )
    seen: list[Path | None] = []
    seen_last: list[int | None] = []

    def spy(book, include_empty, page_objects_path=None, last_page=None):
        seen.append(page_objects_path)
        seen_last.append(last_page)
        return []

    monkeypatch.setattr("literature.pipeline.build_document_records", spy)
    from literature.pipeline import build_version

    build_version(version)
    assert seen == [version / "page_objects.json", version / "page_objects.json"]
    assert seen_last == [None, None]


def test_builder_sections_keep_the_citation_id_and_show_year_and_type(tmp_path: Path):
    package = _package(
        tmp_path,
        versions={
            "V1": [
                _record(0, "Chapter / Section", 1, "Lead wording stays on the page."),
                _record(1, "Later", 4, IMAGE_TABLE_HEADER + "\n- Row: n: 1\n"),
            ]
        },
    )
    jsonl = package / "generated_documents" / "V1" / "book_documents.jsonl"
    before = jsonl.read_bytes()
    documents = load_jsonl_sections(jsonl, file_name="MetaBook", version="V1")
    assert jsonl.read_bytes() == before
    assert documents[0].metadata["source_id"] == "MetaBook/V1/0"
    assert documents[0].metadata["literature_source_id"] == "MetaBook"
    assert documents[0].metadata["year"] == 2006
    assert documents[0].metadata["document_type"] == "textbook"
    assert documents[0].metadata["source_version"] == "2006"
    assert documents[0].metadata["span_kinds"] == ["verbatim"]
    assert documents[1].metadata["span_kinds"] == ["table_transcription"]
    header = format_section_header(documents[0])
    assert "source=MetaBook/V1/0" in header
    assert "Year: 2006 | document_type: textbook | source_version: 2006" in header
    assert "Pages: 1-4" in header
    assert "spans: verbatim" in header
    assert "Heading: Chapter / Section" in header

    loose = tmp_path / "loose" / "book_documents.jsonl"
    _write_jsonl(loose, [_record(0, "Loose", 3, "body")])
    loose_docs = load_jsonl_sections(loose, file_name="Loose", version="V9")
    assert loose_docs[0].metadata["year"] is None
    assert loose_docs[0].metadata["source_id"] == "Loose/V9/0"
    assert "Year: null | document_type: null | source_version: null" in format_section_header(loose_docs[0])

    other = jsonl.with_name("documents.jsonl")
    other.write_bytes(before)
    scanned = jsonl.with_name("scanned_sections.jsonl")
    _write_jsonl(
        scanned,
        [_record(SCANNED_SECTION_INDEX_BASE + 2, "Page 2", 2, "scan", scanned=True, end_page=2)],
    )
    assert any(item.metadata.get("scanned") for item in load_jsonl_sections(jsonl, file_name="MetaBook", version="V1"))
    assert all(
        not item.metadata.get("scanned")
        for item in load_jsonl_sections(other, file_name="MetaBook", version="V1")
    )


def test_missing_source_metadata_does_not_crash_and_a_broken_file_does(tmp_path: Path):
    package = _package(tmp_path, source=False)
    views = load_sections(package)
    assert views[0].year is None and views[0].document_type is None
    assert views[0].source_id == "MetaBook"
    jsonl = package / "generated_documents" / "V1" / "book_documents.jsonl"
    documents = load_jsonl_sections(jsonl, file_name="MetaBook", version="V1")
    assert documents[0].metadata["year"] is None

    (package / "source.json").write_text("{", encoding="utf-8")
    with pytest.raises(SourceMetadataError):
        load_sections(package)
    with pytest.raises(SourceMetadataError):
        load_jsonl_sections(jsonl, file_name="MetaBook", version="V1")


def test_manifest_records_bibliographic_version_and_extractor_folder(tmp_path: Path):
    package = _package(tmp_path, source_overrides={"version": "2018", "year": 2018})
    rows = _sources_for_manifest(
        {
            "documents_root": str(tmp_path),
            "files": [
                {"name": package.name, "latest_version": "V2"},
                {"name": "NoMeta", "latest_version": "V1"},
                {"name": ""},
            ],
        }
    )
    assert rows == [
        {"id": "MetaBook", "version": "2018", "extractor_version": "V2"},
        {"id": "NoMeta", "version": "V1"},
    ]

    null_version = _package(tmp_path, name="NullVersion", source_overrides={"version": None})
    null_rows = _sources_for_manifest(
        {"documents_root": str(tmp_path), "files": [{"name": null_version.name, "latest_version": "V3"}]}
    )
    assert null_rows == [{"id": "NullVersion", "version": "V3"}]

    run = tmp_path / "run"
    start_manifest(
        run,
        sources=[{"id": "MetaBook", "version": "2018", "extractor_version": "V2", "noise": 1}],
        reset=True,
        git={"commit": "abc", "dirty": False},
    )
    assert load_manifest(run)["sources"] == [
        {"id": "MetaBook", "version": "2018", "extractor_version": "V2"}
    ]

    (package / "source.json").write_text("{", encoding="utf-8")
    with pytest.raises(SourceMetadataError):
        _sources_for_manifest(
            {"documents_root": str(tmp_path), "files": [{"name": package.name, "latest_version": "V1"}]}
        )


def test_near_empty_detection_uses_non_whitespace_characters():
    assert NEAR_EMPTY_TEXT_CHARS == 40
    assert is_near_empty_text(None) is True
    assert is_near_empty_text(" \n\t") is True
    assert is_near_empty_text("a" * 39) is True
    assert is_near_empty_text("a" * 40) is False
    assert is_near_empty_text("a b", min_chars=3) is True
    assert is_near_empty_text("a b c", min_chars=3) is False
    with pytest.raises(ValueError):
        is_near_empty_text("a", min_chars=0)


def test_vision_flag_off_lists_pages_and_does_not_call_the_client(tmp_path: Path):
    package = _package(tmp_path, pdf=True)
    llm = FakeLLM("should not be used")
    result = ingest_scanned_pages(package, vision=False, llm=llm)
    assert result.pages == [1, 3]
    assert result.called == 0
    assert llm.calls == []
    assert result.sections_path is None
    assert not (package / "generated_documents" / "V1" / "scanned_sections.jsonl").exists()

    wider = ingest_scanned_pages(package, vision=False, min_chars=10_000)
    assert wider.pages == [1, 2, 3]
    strict = ingest_scanned_pages(package, vision=False, min_chars=1)
    assert strict.pages == [1]

    no_pdf = _package(tmp_path, name="MarkdownOnly")
    idle = FakeLLM("unused")
    skipped = ingest_scanned_pages(no_pdf, vision=True, llm=idle)
    assert skipped.pages == [] and skipped.called == 0 and idle.calls == []
    with pytest.raises(ScanIngestError):
        ingest_scanned_pages(package, vision=True, llm=None)


def test_vision_routing_writes_span_kinds_and_logs_tokens_without_page_text(tmp_path: Path):
    package = _package(tmp_path, pdf=True, source_overrides={"version": "2006", "document_type": "textbook"})
    token = "SCANBODY-7f3a9c-not-for-the-log"
    secret = "sk-test-secret-value"
    answer = (
        IMAGE_TABLE_HEADER
        + "\n- Row: n: 1\n"
        + FIGURE_OPEN
        + f"mark]\n{token} {secret}"
    )
    llm = FakeLLM(answer, cost=0.5)
    run = tmp_path / "scan-run"
    result = ingest_scanned_pages(package, vision=True, llm=llm, run_dir=run)
    assert result.pages == [1, 3]
    assert result.called == 2
    assert len(llm.calls) == 2
    assert result.section_indexes == [
        SCANNED_SECTION_INDEX_BASE + 1,
        SCANNED_SECTION_INDEX_BASE + 3,
    ]
    assert result.prompt_tokens == 20
    assert result.completion_tokens == 8
    assert result.cost_usd == 1.0

    sidecar = package / "generated_documents" / "V1" / "scanned_sections.jsonl"
    rows = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines()]
    assert [row["metadata"]["start_page"] for row in rows] == [1, 3]
    assert [row["metadata"]["end_page"] for row in rows] == [1, 3]
    assert rows[0]["metadata"]["scanned"] is True
    assert rows[0]["metadata"]["chunk_type"] == "scanned_page"
    assert token in rows[0]["page_content"]
    book = (package / "generated_documents" / "V1" / "book_documents.jsonl").read_text(encoding="utf-8")
    assert token not in book

    views = [view for view in load_sections(package, version="V1") if view.scanned]
    assert [view.page_start for view in views] == [1, 3]
    assert views[0].span_kinds == ("page_transcription", "table_transcription", "figure_description")
    assert "verbatim" not in views[0].span_kinds
    assert views[0].table_number is None
    assert views[0].figure_number is None
    assert rows[0]["metadata"]["span_kinds"] == [
        "page_transcription",
        "table_transcription",
        "figure_description",
    ]
    assert rows[0]["metadata"]["table_number"] is None
    assert rows[0]["metadata"]["figure_number"] is None
    assert views[0].year == 2006 and views[0].document_type == "textbook"
    assert views[0].citation_id == f"MetaBook/V1/{SCANNED_SECTION_INDEX_BASE + 1}"

    logged = "\n".join(path.read_text(encoding="utf-8") for path in run.rglob("*") if path.is_file())
    assert token not in logged
    assert secret not in logged
    assert "data:image" not in logged
    assert "base64" not in logged
    events = [event for event in read_run_log(run) if event["event"] == "tool_call"]
    assert [event["arguments"]["page"] for event in events] == [1, 3]
    assert events[0]["arguments"]["source_id"] == "MetaBook"
    assert events[0]["arguments"]["version"] == "2006"
    assert "image" not in events[0]["arguments"]
    assert events[0]["tokens"]["prompt"] == 10
    assert events[0]["cost_usd"] == 0.5
    assert "table_transcription" in events[0]["result_summary"]
    manifest = load_manifest(run)
    assert manifest["kind"] == "scan_ingest"
    assert manifest["status"] == "completed"
    assert manifest["roles"]["source_vision"]["model"] == "fake-vision"
    assert manifest["sources"] == [{"id": "MetaBook", "version": "2006"}]
    assert manifest["metadata"]["extractor_version"] == "V1"
    assert manifest["tokens"] == {"prompt": 20, "completion": 8, "total": 28}
    assert manifest["cost_usd"] == 1.0
    provenance = load_provenance(run)["sources"]["MetaBook"]
    assert provenance["pages"] == 2
    assert provenance["tokens"] == 28
    assert provenance["cost_usd"] == 1.0
    assert secret not in json.dumps(manifest)


def test_vision_failure_does_not_write_the_sidecar(tmp_path: Path):
    package = _package(tmp_path, pdf=True)
    token = "SCANBODY-failure-should-stay-out-of-the-log"

    class Boom:
        model_name = "fake-vision"

        def invoke(self, messages):
            raise RuntimeError(token)

    run = tmp_path / "failed-run"
    with pytest.raises(RuntimeError, match=token):
        ingest_scanned_pages(package, vision=True, llm=Boom(), run_dir=run)
    assert not (package / "generated_documents" / "V1" / "scanned_sections.jsonl").exists()
    assert load_manifest(run)["status"] == "failed"
    logged = "\n".join(path.read_text(encoding="utf-8") for path in run.rglob("*") if path.is_file())
    assert token not in logged


def test_vision_prompt_does_not_name_a_literature_package():
    for name in (FOURTH, WELLENS, AHA_2009, AHA_2007, "Wellens", "Thygesen", "Elsevier"):
        assert name not in VISION_PROMPT


def test_cli_dry_run_does_not_build_a_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    package = _package(tmp_path, pdf=True)
    monkeypatch.chdir(tmp_path)

    def forbidden():
        raise AssertionError("vision client constructed")

    monkeypatch.setattr("literature.extractor.page_media.vision_llm", forbidden)
    code = main(["documents", "ingest-scans", str(package), "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "2 pages would be sent" in out
    assert "1, 3" in out


def test_cli_ingest_passes_the_injected_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    package = tmp_path / "Pkg"
    package.mkdir()
    monkeypatch.chdir(tmp_path)
    sentinel = object()
    monkeypatch.setattr("literature.extractor.page_media.vision_llm", lambda: sentinel)
    captured: dict = {}

    def fake(package_dir, *, vision, llm, version, min_chars, run_dir):
        captured.update(
            vision=vision,
            llm=llm,
            version=version,
            min_chars=min_chars,
            run_dir=run_dir,
            package=package_dir,
        )
        from literature.scanned import ScanIngestResult

        return ScanIngestResult(
            package=package_dir.name,
            version=version or "V1",
            pages=[4],
            sections_path=None,
            called=1,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=None,
            run_dir=run_dir,
        )

    monkeypatch.setattr("literature.scanned.ingest_scanned_pages", fake)
    code = main(
        [
            "documents",
            "ingest-scans",
            str(package),
            "--version",
            "V2",
            "--min-chars",
            "15",
            "--run-dir",
            str(tmp_path / "run"),
        ]
    )
    assert code == 0
    assert captured["vision"] is True
    assert captured["llm"] is sentinel
    assert captured["version"] == "V2"
    assert captured["min_chars"] == 15
    assert captured["run_dir"] == tmp_path / "run"
    assert "sent 1 pages" in capsys.readouterr().out


def test_wellens_near_empty_pages_are_the_six_blank_leaves():
    pdf_path = LITERATURE_ROOT / WELLENS / "original.pdf"
    with pdfplumber.open(pdf_path) as pdf:
        assert near_empty_page_numbers(pdf) == [4, 6, 8, 18, 300, 302]
    fourth = LITERATURE_ROOT / FOURTH / "original.pdf"
    with pdfplumber.open(fourth) as pdf:
        assert near_empty_page_numbers(pdf) == []


def test_cli_dry_run_names_the_wellens_pages(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.chdir(LITERATURE_ROOT)

    def forbidden():
        raise AssertionError("vision client constructed")

    monkeypatch.setattr("literature.extractor.page_media.vision_llm", forbidden)
    code = main(["documents", "ingest-scans", WELLENS, "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "6 pages would be sent" in out
    assert "4, 6, 8, 18, 300, 302" in out
    assert not (LITERATURE_ROOT / WELLENS / "generated_documents" / "V1" / "scanned_sections.jsonl").exists()
