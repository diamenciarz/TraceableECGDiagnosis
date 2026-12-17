"""STA-149: V5 workers mark a quote span that itself states a diagnosis's certainty."""

from __future__ import annotations

import json
from pathlib import Path

from reasoning.pack import build_case_pack
from graph_building.GraphBuilder import GraphBuilder
from graph_building.history_wrap import get_history_graph_tools
from graph_building.lead_worker import (
    ask_sections,
    expand_finding_ids,
    format_worker_id,
    make_worker_tools,
    namespaced_finding_id,
    validate_finding,
    wrap_graph_writes,
)
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import SectionRecord
from graph_building.quote_spans import verify_quote_span
from graph_building.run_state import FINDINGS_STORE, store_payload
from graph_building.tool_schema import TOOL_SPECS, apply_v5_tool_contracts, extract_examples
from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads, case_reads
from reasoning.report_widgets import fill_widgets_from_markdown

SID = "book/v9/1"
VERSION = "v9"
NODE = "zedq_pattern"
CERTAINTY = "A zedq-token match is diagnostic of the zedq pattern."
NAME_ONLY = "The section names a zedq token."
FIGURE_TEXT = "Synthetic sensitivity 83% for this pattern."
BODY = f"{CERTAINTY} {NAME_ONLY} {FIGURE_TEXT}"
WORKER = (Path(__file__).resolve().parents[2] / "data/graph_building/agents/V5/prompts/worker.txt")


def _record(section_id: str = SID, text: str = BODY) -> dict:
    return {
        "text": text,
        "source_version": VERSION,
        "source_id": section_id.split("/")[0],
        "section": "Short heading",
    }


def _lookup(records: dict[str, dict]):
    def lookup(section_id: str):
        return records.get(str(section_id))

    return lookup


def _accepting_judge(_claim: str, _quotes: list[str]) -> dict:
    return {"supported": True, "reason": "quotes support the claim"}


def _tools(tool_list) -> dict:
    return {item.name: item for item in tool_list}


def _accepted_id(result: str) -> str:
    assert str(result).startswith("Accepted "), result
    return str(result).split()[-1].rstrip(".")


def _section_record(text: str = BODY) -> SectionRecord:
    return SectionRecord(
        section_id=SID,
        text=text,
        source_id="book",
        source_version=VERSION,
        section="Short heading",
    )


def _section_lookup(text: str = BODY):
    record = _section_record(text)
    return lambda sid: record if sid == SID else None


def _flagged_quote() -> dict:
    return {"text": CERTAINTY, "states_certainty": True}


def _bound_graph(tmp_path: Path, *, persist_quotes: bool = True):
    graph = GraphBuilder()
    graph.set_persist_quotes(persist_quotes)
    graph.set_section_record_lookup(_section_lookup())
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    tools = wrap_graph_writes(
        get_history_graph_tools(graph, history, tmp_path, include_typed_writes=False),
        tmp_path,
        graph=graph,
        history=history,
    )
    apply_v5_tool_contracts(tools)
    return graph, history, {item.name: item for item in tools}


def _write_diagnosis(tmp_path: Path, graph: GraphBuilder, finding_id: str) -> str:
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    tools = wrap_graph_writes(
        get_history_graph_tools(graph, history, tmp_path, include_typed_writes=False),
        tmp_path,
        graph=graph,
        history=history,
    )
    apply_v5_tool_contracts(tools)
    by_name = {item.name: item for item in tools}
    return by_name["propose_tree"].invoke(
        {
            "nodes": {
                "action": "add",
                "type": "Diagnosis",
                "node_id": NODE,
                "Name": "Zedq Pattern",
                "description": "A zedq pattern named in the section.",
                "thoughts": "The worker finding states this criterion.",
                "findings": [finding_id],
            }
        }
    )


def _submit_via_ask(tmp_path: Path, quotes, *, claim: str) -> str:
    captured: dict[str, str] = {}

    def runner(**kwargs):
        tools = _tools(kwargs["tools"])
        finding_id = _accepted_id(
            tools["submit_finding"].invoke({"claim": claim, "quotes": quotes})
        )
        captured["finding_id"] = finding_id
        tools["finalize"].invoke(
            {
                "digest": "One criterion.",
                "answers": {kwargs["questions"][0]: [finding_id]},
            }
        )

    raw = ask_sections(
        tmp_path,
        [{"section_id": SID, "questions": ["What criterion does this section state?"]}],
        lookup=_lookup({SID: _record()}),
        worker_runner=runner,
        finding_judge=_accepting_judge,
    )
    payload = json.loads(raw)
    assert payload["results"][0]["ok"] is True
    return captured["finding_id"]


def _case_from_graph(graph, node_history=None):
    live = getattr(graph, "G", graph)
    live.nodes[NODE]["confidence_value"] = "is diagnostic of"
    case = build_case_store(
        live,
        visualization=[],
        beats=[],
        labels={},
        documents=[],
        node_history=node_history,
    )
    return attach_case_reads(
        case,
        live,
        visualization=[],
        beats=[],
        labels={},
        documents=[],
        node_history=node_history,
    )


def test_worker_prompt_and_submit_finding_describe_states_certainty():
    prompt = WORKER.read_text(encoding="utf-8")
    assert "states_certainty" in prompt
    assert "stated_figures" in prompt
    assert "only names the diagnosis" in prompt
    spec = TOOL_SPECS["submit_finding"]
    description = spec["description"]
    assert "states_certainty" in description
    assert "stated_figures" in description
    assert "only names the diagnosis" in description
    examples = extract_examples(description)
    assert len(examples) >= 2
    flagged = examples[1]
    assert flagged["quotes"][0]["states_certainty"] is True
    assert "diagnostic of" in flagged["quotes"][0]["text"]
    plain = examples[0]
    assert isinstance(plain["quotes"][0], str)
    quotes_schema = spec["schema"]["properties"]["quotes"]
    assert quotes_schema["items"]["anyOf"]


def test_flagged_span_round_trips_to_node_quote_case_reads_and_widget(tmp_path: Path):
    finding_id = _submit_via_ask(tmp_path, [_flagged_quote()], claim=CERTAINTY)
    stored = store_payload(tmp_path, FINDINGS_STORE)
    span = stored["findings"][finding_id]["spans"][0]
    assert span["states_certainty"] is True
    assert span["text"] == CERTAINTY
    expanded = expand_finding_ids(tmp_path, [finding_id])
    assert isinstance(expanded, list)
    assert expanded[0]["states_certainty"] is True

    graph, history, _tools_by_name = _bound_graph(tmp_path)
    message = _write_diagnosis(tmp_path, graph, finding_id)
    assert message.startswith("Wrote 1 node"), message
    node_quote = graph.G.nodes[NODE]["quote"]
    assert node_quote[0]["states_certainty"] is True
    events = history.events_for_node(NODE)
    assert events
    assert events[0]["quotes"][0]["states_certainty"] is True

    path = tmp_path / "Graph.graphml"
    graph.save_graph(path)
    loaded = GraphBuilder()
    loaded.set_persist_quotes(True)
    loaded.load_graph(path)
    restored = loaded.G.nodes[NODE]["quote"]
    assert restored[0].get("states_certainty") is True
    assert "states_certainty" not in str(restored[0]["text"])

    history.snapshot_to(tmp_path / "history.json")
    pack = build_case_pack(
        loaded.G,
        visualization=[],
        node_history=tmp_path / "history.json",
    )
    excerpt_rows = pack["excerpts"][NODE]
    assert any(row.get("states_certainty") is True for row in excerpt_rows)

    case = _case_from_graph(loaded, node_history=tmp_path / "history.json")
    quotes = case_reads(case)["quotes"]
    marked = [
        row
        for row in quotes.values()
        if isinstance(row, dict)
        and row.get("node") == NODE
        and row.get("states_certainty") is True
    ]
    assert len(marked) == 1
    widgets = fill_widgets_from_markdown(f"{{{{confidence node={NODE}}}}}", case)
    assert widgets[0]["block"]["source"] == marked[0]["id"]


def test_unflagged_span_and_old_graph_leave_states_certainty_false(tmp_path: Path):
    finding_id = _submit_via_ask(tmp_path, [NAME_ONLY], claim=NAME_ONLY)
    stored = store_payload(tmp_path, FINDINGS_STORE)
    span = stored["findings"][finding_id]["spans"][0]
    assert "states_certainty" not in span
    graph, _history, _tools_by_name = _bound_graph(tmp_path)
    message = _write_diagnosis(tmp_path, graph, finding_id)
    assert message.startswith("Wrote 1 node"), message
    assert "states_certainty" not in graph.G.nodes[NODE]["quote"][0]

    case = _case_from_graph(graph)
    quotes = case_reads(case)["quotes"]
    node_rows = [
        row
        for row in quotes.values()
        if isinstance(row, dict) and row.get("node") == NODE
    ]
    assert node_rows
    assert all(row.get("states_certainty") is False for row in node_rows)
    widgets = fill_widgets_from_markdown(f"{{{{confidence node={NODE}}}}}", case)
    assert widgets == []

    old = GraphBuilder()
    old.set_persist_quotes(True)
    old.G.add_node(
        NODE,
        type="Diagnosis",
        Name="Zedq Pattern",
        description="A zedq pattern named in the section.",
        confidence_value="is diagnostic of",
        quote=[
            {
                "section_id": SID,
                "source_id": "book",
                "source_version": VERSION,
                "section": "Short heading",
                "start": 0,
                "end": 10,
                "span_kind": "verbatim",
                "text": NAME_ONLY[:10],
            }
        ],
    )
    path = tmp_path / "old.graphml"
    old.save_graph(path)
    loaded = GraphBuilder()
    loaded.set_persist_quotes(True)
    loaded.load_graph(path)
    assert "states_certainty" not in loaded.G.nodes[NODE]["quote"][0]
    old_case = _case_from_graph(loaded)
    old_rows = [
        row
        for row in case_reads(old_case)["quotes"].values()
        if isinstance(row, dict) and row.get("node") == NODE
    ]
    assert old_rows
    assert all(row.get("states_certainty") is False for row in old_rows)
    old_widgets = fill_widgets_from_markdown(f"{{{{confidence node={NODE}}}}}", old_case)
    assert old_widgets == []


def test_flagged_span_fails_verbatim_the_same_way_as_any_bad_span():
    lookup = _lookup({SID: _record()})
    missing = validate_finding(
        "A criterion is stated.",
        ["this quote is not in the zedq section"],
        section_id=SID,
        lookup=lookup,
    )
    flagged_missing = validate_finding(
        "A criterion is stated.",
        [{"text": "this quote is not in the zedq section", "states_certainty": True}],
        section_id=SID,
        lookup=lookup,
    )
    assert isinstance(missing, str)
    assert isinstance(flagged_missing, str)
    assert missing.startswith("Error:")
    assert flagged_missing.startswith("Error:")
    assert "not found" in missing
    assert "not found" in flagged_missing
    assert "longer quote" in missing
    assert "longer quote" in flagged_missing

    holder: dict = {}
    tools = _tools(
        make_worker_tools(
            lookup=lookup,
            section_ids={SID},
            questions=["What criterion does this section state?"],
            holder=holder,
            finding_judge=_accepting_judge,
            worker_id=format_worker_id(1),
            section_id=SID,
        )
    )
    rejected = tools["submit_finding"].invoke(
        {
            "claim": "A criterion is stated.",
            "quotes": [{"text": "this quote is not in the zedq section", "states_certainty": True}],
        }
    )
    assert rejected.startswith("Error:")
    assert "not found" in rejected
    assert holder.get("findings") in (None, [])


def test_verify_quote_span_keeps_true_marker_and_omits_absent_field():
    record = _section_record()
    start = BODY.find(CERTAINTY)
    end = start + len(CERTAINTY)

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
    assert "states_certainty" not in plain

    flagged = verify_quote_span(lookup, {**base, "states_certainty": True})
    assert isinstance(flagged, dict)
    assert flagged["states_certainty"] is True

    false_flag = verify_quote_span(lookup, {**base, "states_certainty": False})
    assert isinstance(false_flag, dict)
    assert "states_certainty" not in false_flag

    altered = {**base, "text": "not the section slice", "states_certainty": True}
    mismatch = verify_quote_span(lookup, altered)
    assert isinstance(mismatch, str)
    assert mismatch.startswith("Error:")
    assert "does not equal" in mismatch


def test_plain_string_quotes_still_submit():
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
    assert "states_certainty" not in holder["findings"][0]["spans"][0]
