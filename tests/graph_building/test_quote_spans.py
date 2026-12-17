"""quote() is the only quote text, and writes keep a span only when it matches."""

from __future__ import annotations

import json
from pathlib import Path

from graph_building.GraphBuilder import GraphBuilder
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import (
    SectionRecord,
    find_quote_offsets,
    format_span_display,
    resolve_quote_offsets,
)
from graph_building.quote_spans import (
    make_quote_tool,
    run_quote,
    verify_quote_span,
)
from literature.extractor.page_media import FIGURE_OPEN, IMAGE_TABLE_HEADER, figure_line, image_table_header

SID = "Pkg/V1/0"
BODY = "alpha criterion is 1 mm in this synthetic section."
LONG = ("alpha " * 30) + "UNIQUE_TAIL_MARKER_ZZZ"


def _record(text=BODY, **kwargs) -> SectionRecord:
    fields = {
        "section_id": SID,
        "text": text,
        "source_id": "Guideline",
        "source_version": "1",
        "section": "Criteria",
        "page_start": 4,
    }
    fields.update(kwargs)
    return SectionRecord(**fields)


def _lookup(record: SectionRecord):
    def lookup(section_id: str):
        if section_id == record.section_id:
            return record
        return None

    return lookup


def _slice(text: str, needle: str) -> tuple[int, int]:
    start = text.find(needle)
    assert start >= 0, needle
    return start, start + len(needle)


def test_quote_text_offsets_match_exact_whitespace_and_hyphenation():
    body = "The zedq interval is prolonged here."
    assert find_quote_offsets(body, "zedq interval") == [(4, 17)]
    assert resolve_quote_offsets(body, "zedq interval") == (4, 17)

    broken = "The zedq\ninterval is prolonged here."
    start, end = resolve_quote_offsets(broken, "The zedq interval is prolonged here.")
    assert broken[start:end] == broken
    assert (start, end) == (0, len(broken))

    hyphen = "The zedq-\ninterval is prolonged here."
    start, end = resolve_quote_offsets(hyphen, "The zedqinterval is prolonged here.")
    assert hyphen[start:end] == hyphen
    assert resolve_quote_offsets(hyphen, "The zedq-\ninterval is prolonged here.") == (0, len(hyphen))


def test_quote_text_ignores_inline_reference_numbers_after_punctuation():
    body = "configured to determine 99th percentile URLs.120 The guidelines continue here."
    quote = "configured to determine 99th percentile URLs. The guidelines"
    start, end = resolve_quote_offsets(body, quote)
    assert isinstance(start, int)
    assert body[start:end] == (
        "configured to determine 99th percentile URLs.120 The guidelines continue here."[
            start:end
        ]
    )
    assert body[start:end].replace(".120", ".") == quote

    body2 = "Typical use.124,125 Thus the rule applies."
    assert resolve_quote_offsets(body2, "Typical use. Thus the rule applies.") == (
        body2.find("Typical"),
        body2.find("applies.") + len("applies."),
    )

    body3 = "Over years.101,125,126,127 However the value shifts."
    assert resolve_quote_offsets(body3, "Over years. However the value shifts.") == (
        body3.find("Over"),
        body3.find("shifts.") + len("shifts."),
    )

    body4 = "Effect varies 10-fold.31,119 Because timing matters."
    assert resolve_quote_offsets(body4, "Effect varies 10-fold. Because timing matters.") == (
        body4.find("Effect"),
        body4.find("matters.") + len("matters."),
    )

    body5 = "See note.31,118–120 Next sentence starts."
    assert resolve_quote_offsets(body5, "See note. Next sentence starts.") == (
        body5.find("See"),
        body5.find("starts.") + len("starts."),
    )

    assert resolve_quote_offsets("risk stays below <0.5% always.", "risk stays below <0.5% always.") == (
        0,
        len("risk stays below <0.5% always."),
    )
    band = "Observed change is 50–60% in controls."
    assert resolve_quote_offsets(band, band) == (0, len(band))


def test_quote_text_not_found_and_ambiguous_name_the_problem():
    body = "Note zedq mark here. Other zedq mark here."
    missing = resolve_quote_offsets(body, "this quote is not in the zedq section")
    assert isinstance(missing, str)
    assert "not found" in missing
    assert "longer quote" in missing
    ambiguous = resolve_quote_offsets(body, "zedq mark")
    assert isinstance(ambiguous, str)
    assert "more than one" in ambiguous
    assert "longer quote" in ambiguous
    empty = resolve_quote_offsets(body, "   \n")
    assert isinstance(empty, str)
    assert "empty" in empty


def test_quote_tool_returns_the_exact_span():
    start, end = _slice(BODY, "1 mm")
    tool = make_quote_tool(_lookup(_record()))
    raw = tool.invoke({"section_id": SID, "start": start, "end": end})
    assert not raw.startswith("Error"), raw
    span = json.loads(raw)
    assert span["text"] == "1 mm"
    assert span["section_id"] == SID
    assert span["source_version"] == "1"
    assert span["start"] == start
    assert span["end"] == end
    assert span["span_kind"] == "verbatim"
    assert span["page"] == 4
    assert set(tool.args) == {"section_id", "start", "end"}


def test_quote_tool_errors_are_actionable_and_short():
    lookup = _lookup(_record(LONG))
    unknown = run_quote(lookup, "Pkg/V9/9", 0, 1)
    assert unknown.startswith("Error:")
    assert "unknown section" in unknown
    assert "Pkg/V9/9" in unknown

    reversed_offsets = run_quote(lookup, SID, 10, 3)
    assert "reversed" in reversed_offsets
    assert "UNIQUE_TAIL_MARKER_ZZZ" not in reversed_offsets
    assert "Section text of" not in reversed_offsets

    empty = run_quote(lookup, SID, 4, 4)
    assert "empty span" in empty

    out_of_range = run_quote(lookup, SID, -1, 2)
    assert "out of range" in out_of_range
    assert "Section length is" in out_of_range
    assert "Nearby" in out_of_range
    assert "UNIQUE_TAIL_MARKER_ZZZ" not in out_of_range
    assert len(out_of_range) < len(LONG)

    boolean = run_quote(lookup, SID, True, 2)
    assert "integer" in boolean

    missing_version = run_quote(_lookup(_record(source_version="")), SID, 0, 4)
    assert "source_version" in missing_version
    assert LONG not in missing_version


def test_verifier_accepts_exact_text_and_rejects_altered_spans():
    record = _record()
    lookup = _lookup(record)
    start, end = _slice(BODY, "1 mm")
    span = json.loads(run_quote(lookup, SID, start, end))
    checked = verify_quote_span(lookup, span, node="dx_alpha", proposal="t1")
    assert isinstance(checked, dict)
    assert checked["text"] == "1 mm"

    altered = dict(span)
    altered["text"] = "2 mm"
    mismatch = verify_quote_span(lookup, altered, node="dx_alpha", proposal="t1")
    assert isinstance(mismatch, str)
    assert "node dx_alpha" in mismatch
    assert "proposal t1" in mismatch
    assert "does not equal" in mismatch
    assert "Allowed" in mismatch
    assert SID in mismatch

    bad_offsets = dict(span)
    bad_offsets["end"] = 1
    bad_offsets["start"] = 8
    reversed_span = verify_quote_span(lookup, bad_offsets, node="dx_alpha", proposal="t1")
    assert isinstance(reversed_span, str)
    assert "reversed" in reversed_span

    missing = verify_quote_span(lookup, {**span, "section_id": "Pkg/V9/9"}, node="dx_alpha")
    assert isinstance(missing, str)
    assert "unknown section" in missing


def test_span_kind_comes_from_section_metadata():
    plain = json.loads(run_quote(_lookup(_record()), SID, 0, 5))
    assert plain["span_kind"] == "verbatim"

    table = image_table_header("2") + "\n- row: 1 mm\nTable 9\n"
    start, end = _slice(table, "- row: 1 mm")
    table_span = json.loads(
        run_quote(
            _lookup(_record(table, page_start=7, table_number="9", section="Table 9")),
            SID,
            start,
            end,
        )
    )
    assert table_span["span_kind"] == "table_transcription"
    assert table_span["table_number"] == "2"
    assert "table_label" not in table_span

    unlabeled_body = IMAGE_TABLE_HEADER + "\n- row: 1 mm\nTable 9\n"
    unlabeled_start, unlabeled_end = _slice(unlabeled_body, "- row: 1 mm")
    unlabeled = json.loads(
        run_quote(
            _lookup(_record(unlabeled_body, page_start=7, table_number="2", section="Table 9")),
            SID,
            unlabeled_start,
            unlabeled_end,
        )
    )
    assert unlabeled["span_kind"] == "table_transcription"
    assert "table_number" not in unlabeled
    assert "figure_number" not in unlabeled
    assert format_span_display(unlabeled) == "transcribed from a table, p. 7"

    prose = json.loads(
        run_quote(
            _lookup(_record("Table 9 says 1 mm", section="Figure 4 notes", table_number="2", figure_number="3")),
            SID,
            0,
            7,
        )
    )
    assert prose["span_kind"] == "verbatim"
    assert "table_number" not in prose
    assert "figure_number" not in prose

    figure = figure_line("a line drawing of a waveform.", "3")
    figure_span = json.loads(
        run_quote(_lookup(_record(figure, page_start=8, figure_number="9")), SID, 0, len(figure))
    )
    assert figure_span["span_kind"] == "figure_description"
    assert figure_span["figure_number"] == "3"
    assert "figure_label" not in figure_span

    bare_figure = FIGURE_OPEN + "a line drawing of a waveform.]"
    bare = json.loads(
        run_quote(_lookup(_record(bare_figure, page_start=8, figure_number="3")), SID, 0, len(bare_figure))
    )
    assert bare["span_kind"] == "figure_description"
    assert "figure_number" not in bare

    scanned_body = "unmarked scan text"
    scanned_span = json.loads(
        run_quote(
            _lookup(_record(scanned_body, scanned=True, page_start=5, table_number="2", figure_number="3")),
            SID,
            0,
            len("unmarked"),
        )
    )
    assert scanned_span["span_kind"] == "page_transcription"
    assert "table_number" not in scanned_span
    assert "figure_number" not in scanned_span
    assert scanned_span["page"] == 5
    assert format_span_display(scanned_span) == "transcribed from p. 5"
    assert '"' not in format_span_display(scanned_span)
    checked_scan = verify_quote_span(_lookup(_record(scanned_body, scanned=True, page_start=5)), scanned_span)
    assert isinstance(checked_scan, dict)
    assert checked_scan["span_kind"] == "page_transcription"

    disagreed = dict(plain)
    disagreed["span_kind"] = "table_transcription"
    mismatch = verify_quote_span(_lookup(_record()), disagreed)
    assert isinstance(mismatch, str)
    assert "does not match" in mismatch

    forced = _record(span_kinds=("table_transcription",), table_number="2")
    every = json.loads(run_quote(_lookup(forced), SID, 0, 5))
    assert every["span_kind"] == "table_transcription"
    assert "table_number" not in every

    mixed = "before words " + FIGURE_OPEN + "a waveform.] after words"
    figure_at = mixed.find(FIGURE_OPEN)
    inside = json.loads(
        run_quote(_lookup(_record(mixed)), SID, figure_at, mixed.find("]") + 1)
    )
    assert inside["span_kind"] == "figure_description"
    outside_end = mixed.find(" ")
    outside = json.loads(run_quote(_lookup(_record(mixed)), SID, 0, outside_end))
    assert outside["span_kind"] == "verbatim"
    crossing = verify_quote_span(
        _lookup(_record(mixed)),
        {
            "section_id": SID,
            "text": mixed[outside_end:figure_at + 5],
            "start": outside_end,
            "end": figure_at + 5,
            "source_version": "1",
        },
    )
    assert isinstance(crossing, str)
    assert "crosses span kinds" in crossing


def test_quote_number_comes_from_the_region_that_contains_it():
    two_tables = image_table_header("2") + "\n- a: 1\n" + image_table_header("3") + "\n- b: 2\n"
    whole = json.loads(
        run_quote(_lookup(_record(two_tables, span_kinds=("table_transcription",), table_number="2")), SID, 0, len(two_tables))
    )
    assert whole["span_kind"] == "table_transcription"
    assert "table_number" not in whole

    second_start, second_end = _slice(two_tables, "- b: 2")
    second = json.loads(run_quote(_lookup(_record(two_tables, table_number="9")), SID, second_start, second_end))
    assert second["span_kind"] == "table_transcription"
    assert second["table_number"] == "3"
    checked = verify_quote_span(_lookup(_record(two_tables, table_number="9")), second)
    assert isinstance(checked, dict)
    assert checked["table_number"] == "3"

    mixed = "See the row.\n" + image_table_header("2") + "\n- row: 1 mm\n"
    prose_end = mixed.find("\n")
    prose = json.loads(
        run_quote(_lookup(_record(mixed, table_number="2", figure_number="4")), SID, 0, prose_end)
    )
    assert prose["span_kind"] == "verbatim"
    assert "table_number" not in prose
    row_start, row_end = _slice(mixed, "- row: 1 mm")
    row = json.loads(run_quote(_lookup(_record(mixed, table_number="9")), SID, row_start, row_end))
    assert row["table_number"] == "2"

    two_figures = figure_line("one box.", "1") + figure_line("two box.", "2")
    both = json.loads(
        run_quote(
            _lookup(_record(two_figures, span_kinds=("figure_description",), figure_number="1")),
            SID,
            0,
            len(two_figures),
        )
    )
    assert both["span_kind"] == "figure_description"
    assert "figure_number" not in both
    inner_start, inner_end = _slice(two_figures, "two box")
    inner = json.loads(run_quote(_lookup(_record(two_figures, figure_number="9")), SID, inner_start, inner_end))
    assert inner["figure_number"] == "2"
    assert "table_number" not in inner


def test_a_bad_span_writes_nothing_and_a_good_span_is_stored():
    gb = GraphBuilder()
    record = _record()
    gb.set_section_record_lookup(lambda source_id: record if source_id == SID else None)
    before = list(gb.G.nodes)
    start, end = _slice(BODY, "1 mm")
    good = json.loads(run_quote(gb.section_record, SID, start, end))
    bad = dict(good)
    bad["text"] = "invented"
    message = gb.define_diagnosis_node("dx_alpha", "criterion", [SID], quote=bad, Name="Alpha")
    assert message.startswith("Error")
    assert "invented" in message
    assert not gb.G.has_node("dx_alpha")
    assert list(gb.G.nodes) == before

    ok = gb.define_diagnosis_node("dx_alpha", "criterion", [SID], quote=good, Name="Alpha")
    assert ok.startswith("Diagnosis"), ok
    stored = gb.G.nodes["dx_alpha"]["quote"]
    assert stored[0]["text"] == "1 mm"
    assert stored[0]["span_kind"] == "verbatim"
    assert stored[0]["start"] == start
    assert stored[0]["end"] == end


def test_history_tool_rejects_an_excerpt_map_without_writing(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_section_text_lookup(lambda source_id: BODY if source_id == SID else None)
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    define = next(tool for tool in get_history_graph_tools(gb, history) if tool.name == "define_diagnosis_node")
    message = define.invoke(
        {
            "nodes": {
                "node_name": "dx_alpha",
                "Name": "Alpha",
                "description": "criterion",
                "thoughts": "Named it from the section.",
                "quote": {SID: "1 mm"},
                "sources": [SID],
            }
        }
    )
    assert message.startswith("Error") or "failed" in message
    assert "finding id" in message
    assert not gb.G.has_node("dx_alpha")
    assert history.events() == []


def test_source_version_is_required_from_the_literature_record():
    stored = {
        "section_id": SID,
        "text": BODY[:4],
        "start": 0,
        "end": 4,
        "source_version": "9",
        "span_kind": "verbatim",
    }
    missing = verify_quote_span(_lookup(_record(source_version="")), stored)
    assert isinstance(missing, str)
    assert "no source_version" in missing
    assert "literature source record" in missing

    mismatched = verify_quote_span(_lookup(_record(source_version="1")), stored)
    assert isinstance(mismatched, str)
    assert "9" in mismatched
    assert "1" in mismatched

    omitted = dict(stored)
    del omitted["source_version"]
    blank = verify_quote_span(_lookup(_record(source_version="1")), omitted)
    assert isinstance(blank, str)
    assert "source_version" in blank

    empty = verify_quote_span(
        _lookup(_record(source_version="1")),
        {**stored, "source_version": ""},
    )
    assert isinstance(empty, str)
    assert "does not match" in empty


def test_display_formatting_follows_span_kind():
    assert format_span_display({"span_kind": "verbatim", "text": "1 mm"}) == '"1 mm"'
    assert format_span_display(
        {"span_kind": "table_transcription", "table_number": "2", "page": 4}
    ) == "transcribed from Table 2, p. 4"
    assert format_span_display(
        {"span_kind": "figure_description", "figure_number": "3", "page": 9}
    ) == "described from Figure 3, p. 9"
    assert format_span_display({"span_kind": "page_transcription", "text": "scan line", "page": 5}) == (
        "transcribed from p. 5"
    )
    assert format_span_display({"span_kind": "page_transcription", "text": "scan line"}) == "transcribed from a page"
    assert format_span_display({"span_kind": "table_transcription", "page": 4}) == "transcribed from a table, p. 4"
    assert format_span_display({"span_kind": "figure_description", "figure_number": "3"}) == "described from Figure 3"
    assert format_span_display({"span_kind": "table_transcription"}) == "transcribed from a table"
    assert format_span_display({"span_kind": "figure_description"}) == "described from a figure"
