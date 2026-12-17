import json
from pathlib import Path

from langchain_core.documents import Document

from graph_building.GraphBuilder import GraphBuilder
from graph_building.extraction import apply_findings, extract_file, extract_section, locate_quote
from kb.quote_spans import SectionRecord
from graph_building.node_history import NodeHistoryLog, flatten_section_use_history
from graph_building.tools import coverage_report_tool

S1 = "BookA/V1/1"
TEXT = "STE in lead III greater than lead II is typical of RCA occlusion."


class FakeLLM:
    def __init__(self, payload: dict | str):
        self.payload = payload
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        content = self.payload if isinstance(self.payload, str) else json.dumps(self.payload)

        class Response:
            pass

        response = Response()
        response.content = content
        return response


def _doc(source_id: str = S1, text: str = TEXT, title: str = "RCA") -> Document:
    file_name, version, index = source_id.split("/")
    return Document(
        page_content=text,
        metadata={
            "file_name": file_name,
            "version": version,
            "index": int(index),
            "title": title,
            "source_id": source_id,
        },
    )


def _span(text: str, section_id: str = S1, body: str = TEXT) -> dict:
    start = body.find(text)
    assert start >= 0, text
    return {
        "text": text,
        "source_id": "BookA",
        "source_version": "V1",
        "section_id": section_id,
        "section": "RCA",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
    }


def _builder() -> GraphBuilder:
    gb = GraphBuilder()
    gb.set_persist_quotes(False)

    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=TEXT, source_version="V1")

    gb.set_section_record_lookup(lookup)
    return gb


def test_locate_quote_exact_and_fuzzy():
    assert locate_quote(TEXT, "STE in lead III greater than lead II") == [
        "STE in lead III greater than lead II"
    ]
    spans = locate_quote(TEXT, "RCA occlusion pattern with STE III>II")
    assert spans
    assert all(span in TEXT for span in spans)


def test_extract_section_requires_thoughts_and_writes_history(tmp_path: Path):
    gb = _builder()
    history = NodeHistoryLog(tmp_path, agent_name="V7")
    llm = FakeLLM(
        {
            "findings": [
                {
                    "kind": "Diagnosis",
                    "name": "RCA_occlusion",
                    "thoughts": "This paragraph names RCA occlusion from STE III>II.",
                    "claim": "STE in lead III greater than lead II is typical of RCA occlusion.",
                    "source_ids": [S1],
                    "description": "RCA occlusion",
                    "quote": _span(TEXT),
                }
            ]
        }
    )
    result = extract_section(
        llm, S1, "diagnoses_rules", document=_doc(), history=history, kg=gb
    )
    assert llm.calls == 1
    assert "findings" not in result
    assert result["applied_ok"] == 1
    assert result["nodes"] == ["RCA_occlusion"]
    assert "quote" not in gb.G.nodes["RCA_occlusion"]
    events = history.events_for_node("RCA_occlusion")
    assert len(events) == 1
    assert events[0]["op"] == "created"
    assert events[0]["thoughts"].startswith("This paragraph")
    assert events[0]["quotes"][0]["section_id"] == S1
    assert events[0]["quotes"][0]["text"] in TEXT


def test_extract_section_parse_error_is_not_marked_extracted(tmp_path: Path):
    history = NodeHistoryLog(tmp_path, agent_name="V7")
    llm = FakeLLM("this is not json {")
    result = extract_section(llm, S1, "symptoms", document=_doc(), history=history)
    assert result["parse_error"] is True
    assert S1 not in history.extracted_ids("symptoms")


def test_apply_findings_rejects_missing_thoughts(tmp_path: Path):
    gb = _builder()
    history = NodeHistoryLog(tmp_path, agent_name="V7")
    rows = apply_findings(
        gb,
        [
            {
                "kind": "Diagnosis",
                "name": "STEMI",
                "claim": "STE in lead III greater than lead II",
                "source_ids": [S1],
            }
        ],
        history,
    )
    assert rows[0]["ok"] is False
    assert "thoughts" in rows[0]["error"]
    assert not gb.G.has_node("STEMI")


def test_extract_file_auto_applies_compact_summary(tmp_path: Path):
    gb = _builder()
    history = NodeHistoryLog(tmp_path, agent_name="V7")
    llm = FakeLLM(
        {
            "findings": [
                {
                    "kind": "Diagnosis",
                    "name": "RCA_occlusion",
                    "thoughts": "Section used to create RCA_occlusion.",
                    "claim": "typical of RCA occlusion",
                    "source_ids": [S1],
                    "description": "RCA",
                    "quote": _span("typical of RCA occlusion"),
                }
            ]
        }
    )
    result = extract_file(
        llm,
        [_doc(), _doc("BookA/V1/2", text="")],
        "BookA",
        "diagnoses_rules",
        history=history,
        kg=gb,
    )
    assert result["sections"] == 1
    assert result["applied_ok"] == 1
    assert "findings" not in result
    assert gb.G.has_node("RCA_occlusion")


def test_coverage_report_treats_empty_findings_as_extracted(tmp_path: Path):
    history = NodeHistoryLog(tmp_path, agent_name="V7")
    history.mark_extracted(S1, "symptoms")
    tool = coverage_report_tool([_doc()], history=history)
    report = tool.invoke({})
    assert "pending thoughts" not in report
    assert "thoughts without graph writes" not in report
    assert "graph_writes=1" in report


def test_flatten_section_use_history_reads_spans():
    events = [
        {
            "event_id": "e1",
            "op": "created",
            "node": "RCA_occlusion",
            "thoughts": "Created from this section.",
            "quotes": [_span("typical of RCA occlusion")],
            "sources": [S1],
            "at": "2026-09-13T00:00:00+00:00",
            "tool": "apply_findings",
        }
    ]
    messages = flatten_section_use_history(events)
    assert messages[0]["role"] == "created"
    assert messages[0]["content"] == ""
    assert messages[0]["details"]["node"] == "RCA_occlusion"
    assert messages[0]["details"]["quote_spans"] == ['"typical of RCA occlusion"']
    assert messages[0]["details"]["graph_writes"] == ["RCA_occlusion"]
