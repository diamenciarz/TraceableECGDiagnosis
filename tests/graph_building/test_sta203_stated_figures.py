"""STA-203: quote objects may carry stated_figures copied from the quote text."""

from __future__ import annotations

from pathlib import Path

from reasoning.pack import collect_excerpts, build_case_pack
from graph_building.GraphBuilder import GraphBuilder
from graph_building.history_changes import _normalize_quote
from graph_building.lead_worker import namespaced_finding_id, validate_finding
from graph_building.quote_spans import verify_quote_span
from graph_building.run_state import FINDINGS_STORE, store_payload
from graph_building.tool_schema import TOOL_SPECS, extract_examples
from reasoning.case_reads import case_reads
from tests.graph_building.test_sta149_certainty_quotes import (
    BODY,
    FIGURE_TEXT,
    NAME_ONLY,
    NODE,
    SID,
    VERSION,
    WORKER,
    _accepting_judge,
    _bound_graph,
    _case_from_graph,
    _lookup,
    _record,
    _section_record,
    _submit_via_ask,
    _tools,
    _write_diagnosis,
    format_worker_id,
    make_worker_tools,
)

FIGURES = [{"label": "sensitivity", "value": "83%"}]


def _figure_quote():
    return {"text": FIGURE_TEXT, "states_certainty": True, "stated_figures": FIGURES}


def test_stated_figures_on_quote_are_stored_on_the_span(tmp_path: Path):
    finding_id = _submit_via_ask(tmp_path, [_figure_quote()], claim=FIGURE_TEXT)
    stored = store_payload(tmp_path, FINDINGS_STORE)
    span = stored["findings"][finding_id]["spans"][0]
    assert span["stated_figures"] == FIGURES
    assert span["states_certainty"] is True
    assert span["text"] == FIGURE_TEXT


def test_stated_figures_value_missing_from_quote_is_an_error():
    result = validate_finding(
        FIGURE_TEXT,
        [
            {
                "text": FIGURE_TEXT,
                "states_certainty": True,
                "stated_figures": [{"label": "sensitivity", "value": "99%"}],
            }
        ],
        section_id=SID,
        lookup=_lookup({SID: _record()}),
    )
    assert isinstance(result, str)
    assert result.startswith("Error:")
    assert "stated_figures" in result


def test_quote_without_stated_figures_is_unchanged(tmp_path: Path):
    finding_id = _submit_via_ask(tmp_path, [NAME_ONLY], claim=NAME_ONLY)
    stored = store_payload(tmp_path, FINDINGS_STORE)
    span = stored["findings"][finding_id]["spans"][0]
    assert "stated_figures" not in span
    assert "states_certainty" not in span


def test_stated_figures_round_trip_normalize_excerpts_and_case_reads(tmp_path: Path):
    finding_id = _submit_via_ask(tmp_path, [_figure_quote()], claim=FIGURE_TEXT)
    graph, history, _tools_by_name = _bound_graph(tmp_path)
    message = _write_diagnosis(tmp_path, graph, finding_id)
    assert message.startswith("Wrote 1 node"), message
    node_quote = graph.G.nodes[NODE]["quote"][0]
    assert node_quote["stated_figures"] == FIGURES

    events = history.events_for_node(NODE)
    assert events[0]["quotes"][0]["stated_figures"] == FIGURES

    normalized = _normalize_quote(dict(node_quote))
    assert isinstance(normalized, dict)
    assert normalized["stated_figures"] == FIGURES

    path = tmp_path / "Graph.graphml"
    graph.save_graph(path)
    loaded = GraphBuilder()
    loaded.set_persist_quotes(True)
    loaded.load_graph(path)
    restored = loaded.G.nodes[NODE]["quote"][0]
    assert restored.get("stated_figures") == FIGURES

    history.snapshot_to(tmp_path / "history.json")
    pack = build_case_pack(
        loaded.G,
        visualization=[],
        node_history=tmp_path / "history.json",
    )
    excerpt_rows = pack["excerpts"][NODE]
    assert any(row.get("stated_figures") == FIGURES for row in excerpt_rows)

    collected = collect_excerpts(
        [{"node": NODE, "quotes": [restored]}],
        {NODE},
    )
    assert collected[NODE][0]["stated_figures"] == FIGURES

    case = _case_from_graph(loaded, node_history=tmp_path / "history.json")
    quotes = case_reads(case)["quotes"]
    marked = [
        row
        for row in quotes.values()
        if isinstance(row, dict) and row.get("node") == NODE and row.get("stated_figures")
    ]
    assert marked
    assert marked[0]["stated_figures"] == FIGURES


def test_verify_quote_span_keeps_stated_figures_and_omits_absent_field():
    record = _section_record()
    start = BODY.find(FIGURE_TEXT)
    end = start + len(FIGURE_TEXT)

    def lookup(section_id: str):
        return record if section_id == SID else None

    base = {
        "section_id": SID,
        "source_id": "book",
        "source_version": VERSION,
        "section": "Short heading",
        "start": start,
        "end": end,
        "span_kind": "verbatim",
        "text": BODY[start:end],
    }
    plain = verify_quote_span(lookup, base)
    assert isinstance(plain, dict)
    assert "stated_figures" not in plain

    flagged = verify_quote_span(lookup, {**base, "stated_figures": FIGURES})
    assert isinstance(flagged, dict)
    assert flagged["stated_figures"] == FIGURES


def test_submit_finding_schema_and_worker_prompt_name_stated_figures():
    prompt = WORKER.read_text(encoding="utf-8")
    assert "stated_figures" in prompt
    spec = TOOL_SPECS["submit_finding"]
    assert "stated_figures" in spec["description"]
    quotes_schema = spec["schema"]["properties"]["quotes"]
    object_schema = quotes_schema["items"]["anyOf"][1]
    assert "stated_figures" in object_schema["properties"]
    examples = extract_examples(spec["description"])
    assert examples


def test_plain_string_quotes_still_submit_without_stated_figures():
    holder: dict = {}
    tools = _tools(
        make_worker_tools(
            lookup=_lookup({SID: _record()}),
            section_ids={SID},
            questions=["What criterion does this section state?"],
            holder=holder,
            finding_judge=_accepting_judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    result = tools["submit_finding"].invoke({"claim": NAME_ONLY, "quotes": [NAME_ONLY]})
    finding_id = namespaced_finding_id(format_worker_id(1), "f1")
    assert result == f"Accepted {finding_id}."
    assert "stated_figures" not in holder["findings"][0]["spans"][0]
