"""Batch reads and writes, section word counts, and retired builtin leaves."""

import json
from pathlib import Path

from langchain_core.documents import Document

from graph_building.GraphBuilder import MISSING_LEAD_SENTENCE, GraphBuilder
from kb.quote_spans import SectionRecord
from tests.graph_building.span_factory import quotes
from graph_building.corpus import (
    CorpusFile,
    SourceCatalog,
    compact_corpus_summary,
    load_jsonl_sections,
)
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from graph_building.section_selector import SELECTOR_ERROR, parse_section_selector
from graph_building.tools import (
    _FEATURE_GLOBAL_FAMILIES,
    _FEATURE_LEAD_FAMILIES,
    _FEATURE_LEAD_ORDER,
    describe_ecg_features_tool,
    get_book_tools,
    get_graph_analysis_tools,
    get_sections_tool,
    list_files_tool,
    list_sections_tool,
    list_versions_tool,
)

S1 = "Book/V2/0"
QUOTE = "ST elevation in lead III exceeds lead II."


def _span(text=QUOTE, body=QUOTE):
    start = body.find(text)
    assert start >= 0, text
    return {
        "section_id": S1,
        "source_id": "Book",
        "source_version": "2",
        "section": "Criteria",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }
RETIRED = ("HRV_SDNN", "HRV_RMSSD", "Smith_3var")


def _tool(tools, name):
    return next(item for item in tools if getattr(item, "name", None) == name)


def _bind(graph, body=QUOTE):
    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=body, source_version="2")

    graph.set_section_record_lookup(lookup)


def _write_jsonl(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, (title, content) in enumerate(rows):
        lines.append(
            json.dumps(
                {"page_content": content, "metadata": {"index": index, "title": title}},
                ensure_ascii=False,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _book(tmp_path: Path) -> tuple[SourceCatalog, list[Document]]:
    v1 = tmp_path / "Book" / "generated_documents" / "V1" / "book_documents.jsonl"
    v2 = tmp_path / "Book" / "generated_documents" / "V2" / "book_documents.jsonl"
    _write_jsonl(v1, [("Old", "alpha beta")])
    _write_jsonl(v2, [("New", "one two three"), ("Empty", "   ")])
    catalog = SourceCatalog(
        documents_root=tmp_path,
        files=[CorpusFile("Book", "V2", ("V1", "V2"), v2)],
    )
    documents = load_jsonl_sections(v2, file_name="Book", version="V2")
    return catalog, documents


def test_section_selector_accepts_one_shape():
    assert parse_section_selector("2") == 2
    assert parse_section_selector(2) == 2
    assert parse_section_selector("[2, 4, 6]") == [2, 4, 6]
    assert parse_section_selector([2, 4, 6]) == [2, 4, 6]
    assert parse_section_selector("(2, 19)") == (2, 19)
    assert parse_section_selector((2, 19)) == (2, 19)
    assert parse_section_selector("True") is True
    assert parse_section_selector(True) is True
    for raw in (
        False,
        "False",
        2.5,
        "Book/V2/2",
        "(19, 2)",
        "(2, 19, 3)",
        "{2: 4}",
        "[2, True]",
        "",
    ):
        assert parse_section_selector(raw) == SELECTOR_ERROR
    assert "(2, 19)" in SELECTOR_ERROR
    assert "True" in SELECTOR_ERROR


def test_word_counts_on_lists_and_summary(tmp_path: Path):
    catalog, documents = _book(tmp_path)
    files = json.loads(list_files_tool(catalog, None, documents).invoke({}))
    row = files["files"][0]
    assert row["words"] == 3
    assert row["content_sections"] == 1
    from_disk = json.loads(list_files_tool(catalog).invoke({}))
    assert from_disk["files"][0]["words"] == 3
    assert from_disk["files"][0]["content_sections"] == 1

    versions = json.loads(list_versions_tool(catalog).invoke({"file": "Book"}))
    by_version = {item["version"]: item["words"] for item in versions["versions"]}
    assert by_version == {"V1": 2, "V2": 3}

    listed = list_sections_tool(catalog, documents).invoke({"file": "Book"})
    assert "Book/V2/0: New (3 words)" in listed
    assert "Book/V2/1: Empty (title only)" in listed
    assert "(0 words)" not in listed
    assert "next: Book/V2/1" in listed
    assert "prev: Book/V2/0" in listed

    summary = compact_corpus_summary(catalog, documents)
    assert "words=3" in summary
    assert "with_content=1" in summary


def test_get_sections_shapes(tmp_path: Path):
    catalog, documents = _book(tmp_path)
    tool = get_sections_tool(documents, catalog)

    one = tool.invoke({"file": "Book", "sections": 0})
    assert one.startswith("Book/V2 — 1 sections, 3 words")
    assert "one two three" in one
    assert "Empty" not in one

    listed = tool.invoke({"file": "Book", "sections": "[1, 0, 0]"})
    assert listed.startswith("Book/V2 — 2 sections, 3 words")
    assert listed.find("Book/V2/0") < listed.find("Book/V2/1")

    span = tool.invoke({"file": "Book", "sections": "(0, 1)"})
    assert "one two three" in span
    assert "Book/V2/1" in span
    assert "Missing indexes" not in span

    whole = tool.invoke({"file": "Book", "sections": "True"})
    assert whole.startswith("Book/V2 — 2 sections, 3 words")
    assert "Book/V2/1" in whole

    mixed = tool.invoke({"file": "Book", "sections": "[0, 9]"})
    assert "one two three" in mixed
    assert "Missing indexes: 9" in mixed

    missing = tool.invoke({"file": "Book", "sections": 9})
    assert missing.startswith("Error:")
    assert "one two three" not in missing

    unknown = tool.invoke({"file": "Other", "sections": 0})
    assert "unknown file" in unknown.lower()

    rejected = tool.invoke({"file": "Book", "sections": "Book/V2/0"})
    assert rejected == SELECTOR_ERROR
    assert "one two three" not in rejected

    old = tool.invoke({"file": "Book", "sections": "0", "version": "V1"})
    assert "alpha beta" in old
    assert old.startswith("Book/V1 — 1 sections, 2 words")


def test_batch_define_ecg_continues_after_a_bad_quote(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _bind(gb)
    history = NodeHistoryLog(tmp_path, agent_name="V2")
    define = _tool(get_history_graph_tools(gb, history, tmp_path), "define_ecg_node")
    result = define.invoke(
        {
            "nodes": [
                {
                    "node_name": "inferior_st",
                    "Name": "Inferior ST",
                    "datatype": "bool",
                    "formula": "ST_deviation_J_point_lead_III > ST_deviation_J_point_lead_II",
                    "description": "III greater than II",
                    "thoughts": "The section compares III with II.",
                    "quote": _span(),
                },
                {
                    "node_name": "inferior_flag",
                    "Name": "Inferior Flag",
                    "datatype": "bool",
                    "formula": "inferior_st",
                    "description": "same comparison",
                    "thoughts": "Reuse the comparison defined above.",
                    "quote": _span(),
                },
                {
                    "node_name": "bad_node",
                    "Name": "Bad Node",
                    "datatype": "bool",
                    "formula": "heart_rate > 0",
                    "description": "bad quote",
                    "thoughts": "This quote is not in the section.",
                    "quote": {**_span(), "text": "not in the book"},
                },
            ]
        }
    )
    assert result.startswith("2 defined, 1 failed.")
    assert "OK inferior_st" in result
    assert "OK inferior_flag" in result
    assert "Error bad_node:" in result
    assert "not in the book" in result
    assert "Section text of" not in result
    assert gb.G.has_node("inferior_st")
    assert gb.G.nodes["inferior_flag"]["formula"] == "inferior_st"
    assert not gb.G.has_node("bad_node")
    assert len(history.events_for_node("inferior_st")) == 1
    assert len(history.events_for_node("inferior_flag")) == 1
    assert history.events_for_node("bad_node") == []
    assert define.invoke({"nodes": []}).startswith("Error:")


def test_bad_quote_on_define_names_the_span():
    gb = GraphBuilder()
    _bind(gb)
    message = gb.define_ecg_node(
        "bad_node",
        bool,
        "heart_rate > 0",
        "bad",
        [S1],
        quote={**_span(), "text": "not in the book"},
        Name="Bad Node",
    )
    assert message.startswith("Error:")
    assert "not in the book" in message
    assert "Section text of" not in message
    assert not gb.G.has_node("bad_node")
    assert QUOTE in message
    assert not gb.G.has_node("bad_node")


def test_define_qualifier_description_lists_object_fields(tmp_path: Path):
    tools = get_history_graph_tools(GraphBuilder(), NodeHistoryLog(tmp_path, agent_name="V2"))
    text = _tool(tools, "define_qualifier_node").description
    for field in (
        "node_name",
        "Name",
        "text",
        "targets",
        "effect",
        "condition",
        "description",
        "thoughts",
        "quote",
        "sources",
    ):
        assert f"{field}:" in text
    assert "boolean" in text
    trigger = _tool(tools, "trigger_qualifier").description
    assert "boolean" in trigger
    assert "from:" in trigger
    assert "to:" in trigger


def test_batch_patient_rule_and_qualifier_require_thoughts_and_quotes(tmp_path: Path):
    gb = GraphBuilder()
    gb.set_persist_quotes(False)
    _bind(gb)
    tools = get_history_graph_tools(gb, NodeHistoryLog(tmp_path, agent_name="V2"))
    patient = _tool(tools, "define_patient_node")
    rule = _tool(tools, "define_rule_node")
    qualifier = _tool(tools, "define_qualifier_node")

    missing_thoughts = patient.invoke(
        {
            "nodes": {
                "node_name": "age",
                "Name": "Age",
                "datatype": "number",
                "description": "years",
                "subject_key": "age",
                "thoughts": "",
                "quote": _span(),
            }
        }
    )
    assert "thoughts" in missing_thoughts.lower()
    assert not gb.G.has_node("age")
    missing_quote = patient.invoke(
        {
            "nodes": {
                "node_name": "age",
                "Name": "Age",
                "datatype": "number",
                "description": "years",
                "subject_key": "age",
                "thoughts": "Age is a subject field.",
                "quote": {},
            }
        }
    )
    assert "finding" in missing_quote.lower()
    assert not gb.G.has_node("age")
    ok_patient = patient.invoke(
        {
            "nodes": {
                "node_name": "age",
                "Name": "Age",
                "datatype": "number",
                "description": "years",
                "subject_key": "age",
                "thoughts": "Age is a subject field.",
                "quote": _span(),
            }
        }
    )
    assert "OK age" in ok_patient

    missing_rule = rule.invoke(
        {
            "nodes": {
                "node_name": "tachycardia",
                "Name": "Tachycardia",
                "formula": "heart_rate > 100",
                "description": "fast",
                "thoughts": "Heart rate above 100.",
                "quote": {},
            }
        }
    )
    assert "finding" in missing_rule.lower()
    assert not gb.G.has_node("tachycardia")
    ok_rule = rule.invoke(
        {
            "nodes": {
                "node_name": "tachycardia",
                "Name": "Tachycardia",
                "formula": "heart_rate > 100",
                "description": "fast",
                "thoughts": "Heart rate above 100.",
                "quote": _span(),
            }
        }
    )
    assert "OK tachycardia" in ok_rule

    missing_qualifier = qualifier.invoke(
        {
            "nodes": {
                "node_name": "v4r_caveat",
                "Name": "V4R Caveat",
                "text": "Right-sided leads are not on this tracing.",
                "activation": "always",
                "description": "V4R",
                "thoughts": "",
                "quote": _span(),
            }
        }
    )
    assert "thoughts" in missing_qualifier.lower()
    assert not gb.G.has_node("v4r_caveat")
    ok_qualifier = qualifier.invoke(
        {
            "nodes": {
                "node_name": "v4r_caveat",
                "Name": "V4R Caveat",
                "text": "Right-sided leads are not on this tracing.",
                "activation": "always",
                "description": "V4R",
                "thoughts": "The section cannot be checked on the standard leads.",
                "quote": _span(),
            }
        }
    )
    assert "OK v4r_caveat" in ok_qualifier


def test_describe_ecg_features_lists_v4_and_not_retired_ids():
    gb = GraphBuilder()
    tool = describe_ecg_features_tool(gb)
    description = tool.description
    global_part, lead_part = description.split("Lead families.", maxsplit=1)
    assert ", ".join(_FEATURE_GLOBAL_FAMILIES) in global_part
    assert "that node's id is the family name" in global_part
    assert ", ".join(_FEATURE_LEAD_FAMILIES) in lead_part
    assert ", ".join(_FEATURE_LEAD_ORDER) in lead_part
    assert "The node id is {family}_lead_{lead}." in lead_part
    assert "ST_deviation_J_point_lead_V4" in lead_part
    for name in _FEATURE_GLOBAL_FAMILIES:
        assert name not in lead_part
    for name in _FEATURE_LEAD_FAMILIES:
        assert name not in global_part
    overview = tool.invoke({})
    assert "V4R" in overview
    assert "not computed" in overview
    for name in RETIRED:
        assert name not in overview
    detail = tool.invoke({"family": "ST_deviation_J_point"})
    assert "ST_deviation_J_point_lead_V4" in detail
    assert MISSING_LEAD_SENTENCE in detail
    rejected = gb.define_ecg_node(
        "v4r_approx",
        float,
        "ST_deviation_J_point_lead_V4R > 1",
        "do not encode V4 as V4R",
        ["-1"],
        Name="V4R Approximation",
    )
    assert MISSING_LEAD_SENTENCE in rejected
    assert not gb.G.has_node("v4r_approx")


def test_fresh_graph_has_94_builtins_and_load_drops_unlinked_retired(tmp_path: Path):
    fresh = GraphBuilder()
    ecg = [name for name, data in fresh.G.nodes(data=True) if data.get("type") == "ECG"]
    assert len(ecg) == 94
    for name in RETIRED:
        assert name not in fresh.G

    gb = GraphBuilder()
    gb.G.add_node(
        "HRV_SDNN",
        label="HRV_SDNN",
        Name="HRV SDNN",
        type="ECG",
        sources=[-1],
        description="unlinked builtin",
    )
    gb.G.add_node(
        "HRV_RMSSD",
        label="HRV_RMSSD",
        Name="HRV RMSSD",
        type="ECG",
        sources=[-1],
        description="still linked",
    )
    gb.G.add_edge("heart_rate", "HRV_RMSSD")
    gb.G.add_node(
        "Smith_3var",
        label="Smith_3var",
        Name="Smith Three Variable",
        type="ECG",
        sources=[S1],
        description="cited literature node",
    )
    path = tmp_path / "Graph.graphml"
    gb.save_graph(path)
    loaded = GraphBuilder()
    loaded.load_graph(path)
    assert not loaded.G.has_node("HRV_SDNN")
    assert loaded.G.has_node("HRV_RMSSD")
    assert loaded.G.has_node("Smith_3var")
    loaded.set_section_text_lookup(lambda source_id: QUOTE if source_id == S1 else None)
    message = loaded.define_ecg_node(
        "HRV_SDNN",
        float,
        "heart_rate",
        "cited SDNN",
        [S1],
        quote=quotes(loaded, {S1: QUOTE}),
        Name="HRV SDNN",
    )
    assert "defined successfully" in message
    assert loaded.G.has_node("HRV_SDNN")
    assert not loaded.is_builtin_node("HRV_SDNN")


def test_v2_tool_list_uses_get_sections_and_describe_ecg_features(tmp_path: Path):
    catalog = SourceCatalog(documents_root=tmp_path, files=[])
    names = {item.name for item in get_book_tools(catalog, [])}
    names.update(item.name for item in get_graph_analysis_tools(GraphBuilder()))
    assert "get_sections" in names
    assert "describe_ecg_features" in names
    assert "get_section" not in names
