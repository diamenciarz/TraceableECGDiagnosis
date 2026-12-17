from pathlib import Path

import pytest

from graph_building.GraphBuilder import GraphBuilder
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from kb.quote_spans import SectionRecord
from graph_building.sources import coerce_sources

S1 = "ECG_Emergency_Decision_Making/V1/1"
BODY = "STEMI excerpt in this section. more ST elevation in lead III. excerpt a. excerpt b."


def _span(text, section_id=S1, body=BODY):
    start = body.find(text)
    assert start >= 0, text
    return {
        "section_id": section_id,
        "source_id": "Book",
        "source_version": "1",
        "section": "Criteria",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }


def _remember(gb, body=BODY):
    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=body, source_version="1")

    gb.set_section_record_lookup(lookup)


def _tool(tools, name):
    return next(item for item in tools if getattr(item, "name", None) == name)


def _invoke(tool, fields):
    if tool.name == "add_or_update_edge":
        return tool.invoke({"edges": fields})
    return tool.invoke({"nodes": fields})


def test_define_diagnosis_requires_thoughts_and_logs_history(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _remember(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    tools = get_history_graph_tools(gb, history)
    define = _tool(tools, "define_diagnosis_node")
    missing = _invoke(define, 
        {
            "node_name": "STEMI",
            "Name": "STEMI",
            "description": "stemi",
            "sources": [S1],
            "thoughts": "",
            "quote": _span("STEMI excerpt"),
        }
    )
    assert "thoughts" in missing.lower()
    ok = _invoke(define, 
        {
            "node_name": "STEMI",
            "Name": "STEMI",
            "description": "stemi",
            "sources": [S1],
            "thoughts": "Section names STEMI as the working diagnosis.",
            "quote": _span("STEMI excerpt"),
        }
    )
    assert "OK STEMI" in ok
    assert "quote" not in gb.G.nodes["STEMI"]
    events = history.events_for_node("STEMI")
    assert len(events) == 1
    assert events[0]["quotes"][0]["text"] == "STEMI excerpt"
    assert events[0]["quotes"][0]["span_kind"] == "verbatim"


def test_define_diagnosis_requires_quotes(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _remember(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    define = _tool(get_history_graph_tools(gb, history), "define_diagnosis_node")
    missing = _invoke(define, 
        {
            "node_name": "STEMI",
            "Name": "STEMI",
            "description": "stemi",
            "sources": [S1],
            "thoughts": "Named STEMI from this section.",
            "quote": {},
        }
    )
    assert "quote" in missing.lower()
    assert not gb.G.has_node("STEMI")
    bad = _invoke(define, 
        {
            "node_name": "STEMI",
            "Name": "STEMI",
            "description": "stemi",
            "sources": [S1],
            "thoughts": "Named STEMI from this section.",
            "quote": {**_span("STEMI excerpt in this section."), "text": "this sentence is not in the book"},
        }
    )
    assert "does not equal" in bad.lower()
    assert "Section text of" not in bad
    assert "this sentence is not in the book" in bad
    ok = _invoke(define, 
        {
            "node_name": "STEMI",
            "Name": "STEMI",
            "description": "stemi",
            "sources": [S1],
            "thoughts": "Named STEMI from this section.",
            "quote": _span("STEMI excerpt in this section."),
        }
    )
    assert "OK STEMI" in ok
    assert history.events_for_node("STEMI")[0]["quotes"][0]["text"] == "STEMI excerpt in this section."


def test_wrapped_define_ecg_accepts_and_keyword(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _remember(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V9")
    define = _tool(get_history_graph_tools(gb, history), "define_ecg_node")
    result = _invoke(define, 
        {
            "node_name": "iii_gt_ii_and_std_I",
            "Name": "STE III>II and STD I",
            "datatype": "bool",
            "formula": "(ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II) and (ST_deviation_J_point_lead_I < 0)",
            "description": "RCA pattern",
            "sources": [S1],
            "thoughts": "III>II with depression in I.",
            "quote": _span("more ST elevation in lead III"),
        }
    )
    assert "OK iii_gt_ii_and_std_I" in result
    assert gb.G.has_node("iii_gt_ii_and_std_I")


def test_wrapped_illegal_edge_is_rejected(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _remember(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    tools = get_history_graph_tools(gb, history)
    define = _tool(tools, "define_diagnosis_node")
    _invoke(define, 
        {
            "node_name": "dx_a",
            "Name": "Diagnosis A",
            "description": "a",
            "sources": [S1],
            "thoughts": "Named diagnosis A.",
            "quote": _span("excerpt a"),
        }
    )
    _invoke(define, 
        {
            "node_name": "dx_b",
            "Name": "Diagnosis B",
            "description": "b",
            "sources": [S1],
            "thoughts": "Named diagnosis B.",
            "quote": _span("excerpt b"),
        }
    )
    edge = _tool(tools, "add_or_update_edge")
    result = _invoke(edge, 
        {
            "from": "dx_a",
            "to": "dx_b",
            "relationship": "causes",
            "sources": [S1],
            "thoughts": "Tried an illegal edge type.",
            "quote": _span("excerpt a"),
        }
    )
    assert "0 updated, 1 failed." in result
    assert "Error dx_a:" in result
    assert not gb.G.has_edge("dx_a", "dx_b")


def test_wrapped_subtype_of_edge_is_recorded(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _remember(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    tools = get_history_graph_tools(gb, history)
    define = _tool(tools, "define_diagnosis_node")
    _invoke(define, 
        {
            "node_name": "dx_a",
            "Name": "Diagnosis A",
            "description": "a",
            "sources": [S1],
            "thoughts": "Named diagnosis A.",
            "quote": _span("excerpt a"),
        }
    )
    _invoke(define, 
        {
            "node_name": "dx_b",
            "Name": "Diagnosis B",
            "description": "b",
            "sources": [S1],
            "thoughts": "Named diagnosis B.",
            "quote": _span("excerpt b"),
        }
    )
    edge = _tool(tools, "add_or_update_edge")
    result = _invoke(edge, 
        {
            "from": "dx_a",
            "to": "dx_b",
            "relationship": "subtype_of",
            "sources": [S1],
            "thoughts": "The first diagnosis is a more specific form of the second.",
            "quote": _span("excerpt a"),
        }
    )
    assert "0 failed" in result
    stored = gb.G.get_edge_data("dx_a", "dx_b")
    assert stored["relationship"] == "subtype_of"
    assert stored["relation"] == "subtype_of"
    events = [event for event in history.events() if event.get("target") == "edge"]
    assert events[-1]["op"] == "created"
    assert events[-1]["edge"] == {"from": "dx_a", "to": "dx_b", "relationship": "subtype_of"}
    assert history.entries() == []


def test_wrapped_define_requires_display_name(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _remember(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V9")
    define = _tool(get_history_graph_tools(gb, history), "define_diagnosis_node")
    missing = _invoke(define, 
        {
            "node_name": "rca_occlusion",
            "Name": "  ",
            "description": "RCA",
            "sources": [S1],
            "thoughts": "Named RCA occlusion from this section.",
            "quote": _span("excerpt a"),
        }
    )
    assert "0 defined, 1 failed." in missing
    assert "Name" in missing
    assert not gb.G.has_node("rca_occlusion")
    ok = _invoke(define, 
        {
            "node_name": "rca_occlusion",
            "Name": "RCA Occlusion",
            "description": "RCA",
            "sources": [S1],
            "thoughts": "Named RCA occlusion from this section.",
            "quote": _span("excerpt a"),
        }
    )
    assert "OK rca_occlusion" in ok
    assert gb.G.nodes["rca_occlusion"]["Name"] == "RCA Occlusion"
    assert gb.G.nodes["rca_occlusion"]["label"] == "rca_occlusion"


def test_modify_ecg_node_updates_formula(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _remember(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    tools = get_history_graph_tools(gb, history)
    define = _tool(tools, "define_ecg_node")
    _invoke(define, 
        {
            "node_name": "pattern_a",
            "Name": "Pattern A",
            "datatype": "bool",
            "formula": "(ST_deviation_J_point_lead_III > 0)",
            "description": "a",
            "thoughts": "III elevation.",
            "quote": _span("more ST elevation in lead III"),
        }
    )
    _invoke(define, 
        {
            "node_name": "pattern_b",
            "Name": "Pattern B",
            "datatype": "bool",
            "formula": "(ST_deviation_J_point_lead_II > 0)",
            "description": "b",
            "thoughts": "II elevation.",
            "quote": _span("more ST elevation in lead III"),
        }
    )
    _invoke(define, 
        {
            "node_name": "ischemic_ecg_evidence",
            "Name": "Ischemic ECG Evidence",
            "datatype": "bool",
            "formula": "pattern_a",
            "description": "old",
            "thoughts": "Started with pattern A.",
            "quote": _span("more ST elevation in lead III"),
        }
    )
    modify = _tool(tools, "modify_ecg_node")
    result = _invoke(_tool(tools, "modify_qualifier_node"), 
        {
            "node_name": "ischemic_ecg_evidence",
            "thoughts": "Tried text on an ECG node.",
            "quote": _span("more ST elevation in lead III"),
            "text": "pattern_a or pattern_b",
        }
    )
    assert "0 modified, 1 failed." in result
    assert "modify_ecg_node" in result
    ok = _invoke(modify, 
        {
            "node_name": "ischemic_ecg_evidence",
            "thoughts": "Both patterns count as ischemic evidence.",
            "quote": _span("more ST elevation in lead III"),
            "formula": "pattern_a or pattern_b",
        }
    )
    assert "modified" in ok.lower()
    assert gb.G.nodes["ischemic_ecg_evidence"]["formula"] == "pattern_a or pattern_b"
    assert gb.G.has_edge("pattern_b", "ischemic_ecg_evidence")
    events = history.events_for_node("ischemic_ecg_evidence")
    assert events[-1]["tool"] == "modify_ecg_node"


def test_define_derives_sources_from_quote_keys(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _remember(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V8")
    define = _tool(get_history_graph_tools(gb, history), "define_diagnosis_node")
    ok = _invoke(define, 
        {
            "node_name": "STEMI",
            "Name": "STEMI",
            "description": "stemi",
            "thoughts": "Named STEMI from this section.",
            "quote": _span("STEMI excerpt in this section."),
        }
    )
    assert "OK STEMI" in ok
    assert S1 in coerce_sources(gb.G.nodes["STEMI"].get("sources"))
    assert history.events_for_node("STEMI")[0]["sources"] == [S1]


def test_node_history_append_does_not_reread_disk(tmp_path: Path, monkeypatch):
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    history.bind_sections(
        lambda section_id: SectionRecord(section_id=section_id, text=BODY, source_version="1")
        if section_id == S1
        else None
    )
    history.append(
        op="created",
        node="rca",
        thoughts="first",
        quotes=[_span("excerpt")],
        sources=[S1],
        tool="define_diagnosis_node",
    )

    def boom(*_args, **_kwargs):
        raise OSError("busy")

    monkeypatch.setattr(Path, "read_text", boom)
    monkeypatch.setattr(Path, "read_bytes", boom)
    history.append(
        op="created",
        node="lad",
        thoughts="second",
        quotes=[_span("excerpt")],
        sources=[S1],
        tool="define_diagnosis_node",
    )
    assert len(history.events()) == 2
    assert [event["node"] for event in history.events()] == ["rca", "lad"]
