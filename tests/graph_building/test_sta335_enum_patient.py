"""STA-335: V7 Patient enum datatype, GraphML allowed_values, coerce_patient_value."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from graph_building.GraphBuilder import GraphBuilder
from graph_building.graph_saving import load_graphml as builder_load_graphml, save_graphml
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from graph_building.tool_schema import PATIENT_DATATYPES, builder_tool_contract_spec
from graph_building.tools import define_patient_node_tool
from kb.patient_datatypes import (
    ALLOWED_VALUES_ATTR,
    PATIENT_DATATYPES_V5,
    PATIENT_DATATYPES_V7,
    decode_allowed_values,
    encode_allowed_values,
    patient_datatypes_for,
    restore_patient_node_attrs,
)
from kb.quote_spans import SectionRecord
from symptom_detection.AnomalyDetector import AnomalyDetector
from symptom_detection.graph_loading import load_graphml as engine_load_graphml
from symptom_detection.patient_values import UNAVAILABLE, coerce_patient_value
from tests.graph_building.span_factory import quotes

S1 = "Book/V2/0"
QUOTE = "Sex is recorded as M or F."
GRAPHML_NS = {"g": "http://graphml.graphdrawing.org/xmlns"}


def _span(text=QUOTE, section_id=S1, body=QUOTE):
    start = body.find(text)
    assert start >= 0, text
    return {
        "section_id": section_id,
        "source_id": "Book",
        "source_version": "2",
        "section": "Criteria",
        "start": start,
        "end": start + len(text),
        "span_kind": "verbatim",
        "text": text,
    }


def _cite():
    return {"thoughts": "The section states this criterion.", "quote": _span()}


def _bind(graph) -> None:
    def lookup(section_id: str):
        if section_id != S1:
            return None
        return SectionRecord(section_id=section_id, text=QUOTE, source_version="2")

    graph.set_section_record_lookup(lookup)


def _v7_builder() -> GraphBuilder:
    graph = GraphBuilder(agent_version="V7")
    _bind(graph)
    graph.set_persist_quotes(False)
    return graph


def _v5_builder() -> GraphBuilder:
    graph = GraphBuilder()
    _bind(graph)
    graph.set_persist_quotes(False)
    return graph


def _propose(graph: GraphBuilder, tmp_path: Path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    history = NodeHistoryLog(tmp_path, agent_name="V7")
    tools = {item.name: item for item in get_history_graph_tools(graph, history, tmp_path)}
    return tools["propose_tree"]


def _patient(node_id: str, datatype: str, **extra) -> dict:
    payload = {
        "action": "add",
        "node_id": node_id,
        "type": "Patient",
        "Name": node_id.replace("_", " ").title(),
        "datatype": datatype,
        "description": node_id,
        "subject_key": node_id,
        **_cite(),
    }
    payload.update(extra)
    return payload


def _sex_graph(*, enum: bool) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_node("always_ecg", type="ECG", formula="1 > 0")
    if enum:
        graph.add_node(
            "sex",
            type="Patient",
            datatype="enum",
            allowed_values=["M", "F"],
            subject_key="sex",
        )
    else:
        graph.add_node("sex", type="Patient", datatype="string", subject_key="sex")
    graph.add_node("age", type="Patient", datatype="number", subject_key="age")
    graph.add_node("male_40_or_older", type="Rule", formula="sex == 'M' and age >= 40")
    graph.add_node("male_under_40", type="Rule", formula="sex == 'M' and age < 40")
    graph.add_node("female_patient", type="Rule", formula="sex == 'F'")
    for rule in ("male_40_or_older", "male_under_40", "female_patient"):
        graph.add_edge("always_ecg", rule, relationship="triggers")
        graph.add_edge("sex", rule, relationship="triggers")
        if "age" in graph.nodes[rule].get("formula", ""):
            graph.add_edge("age", rule, relationship="triggers")
    return graph


def _rule_hits(graph: nx.DiGraph, subject: dict) -> set[str]:
    detector = AnomalyDetector(graph)
    ir = type("IR", (), {"beats": []})()
    result = detector.evaluate_rules(
        {"II": np.zeros(10)},
        fs=500,
        delineations=ir,  # type: ignore[arg-type]
        subject=subject,
    )
    return set(result["satisfied_rules"])


def test_v5_patient_datatypes_still_include_string():
    assert patient_datatypes_for("V5") == PATIENT_DATATYPES_V5
    assert "string" in PATIENT_DATATYPES
    assert "enum" not in patient_datatypes_for("V5")
    assert "enum" not in patient_datatypes_for("V6")
    spec = builder_tool_contract_spec()
    schema = spec.tools["propose_tree"].schema
    dumped = str(schema)
    assert "string" in dumped
    assert '"enum"' not in dumped or "bool" in dumped
    patient_enums = []

    def walk(node):
        if isinstance(node, dict):
            values = node.get("enum")
            if isinstance(values, list) and "bool" in values and "number" in values:
                patient_enums.append(list(values))
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)
    assert ["bool", "number", "string"] in patient_enums


def test_v7_builder_offers_bool_number_enum_and_rejects_string():
    assert patient_datatypes_for("V7") == PATIENT_DATATYPES_V7
    spec = builder_tool_contract_spec(agent_version="V7")
    schema = spec.tools["propose_tree"].schema
    patient_enums = []

    def walk(node):
        if isinstance(node, dict):
            values = node.get("enum")
            if isinstance(values, list) and "bool" in values and "number" in values:
                patient_enums.append(list(values))
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)
    assert ["bool", "number", "enum"] in patient_enums
    assert ["bool", "number", "string"] not in patient_enums
    assert "allowed_values" in str(schema)

    gb = _v7_builder()
    message = gb.define_patient_node(
        "sex",
        "string",
        "sex",
        [S1],
        quote=_span(),
        Name="Sex",
    )
    assert message.startswith("Error:")
    assert "bool, number, or enum" in message

    tool = define_patient_node_tool(gb)
    tool_message = tool.invoke(
        {
            "nodes": {
                "node_name": "sex",
                "Name": "Sex",
                "datatype": "string",
                "description": "sex",
                "quote": _span(),
                "sources": [S1],
            }
        }
    )
    assert "Error" in tool_message
    assert "bool, number, or enum" in tool_message


def test_v7_enum_allowed_values_rejected_when_missing_empty_or_duplicate():
    gb = _v7_builder()
    missing = gb.define_patient_node("sex", "enum", "sex", [S1], quote=_span(), Name="Sex")
    assert missing.startswith("Error:")
    assert "allowed_values" in missing

    empty = gb.define_patient_node(
        "sex",
        "enum",
        "sex",
        [S1],
        quote=_span(),
        Name="Sex",
        allowed_values=[],
    )
    assert empty.startswith("Error:")
    assert "allowed_values" in empty

    dupes = gb.define_patient_node(
        "sex",
        "enum",
        "sex",
        [S1],
        quote=_span(),
        Name="Sex",
        allowed_values=["M", "F", "M"],
    )
    assert dupes.startswith("Error:")
    assert "distinct" in dupes

    ok = gb.define_patient_node(
        "sex",
        "enum",
        "sex",
        [S1],
        quote=_span(),
        Name="Sex",
        allowed_values=["M", "F"],
    )
    assert "successfully" in ok
    assert gb.G.nodes["sex"]["datatype"] == "enum"
    assert gb.G.nodes["sex"][ALLOWED_VALUES_ATTR] == ["M", "F"]

    number = gb.define_patient_node(
        "age",
        "number",
        "age",
        [S1],
        quote=_span(),
        Name="Age",
        allowed_values=["M"],
    )
    assert number.startswith("Error:")
    assert "only valid when datatype is enum" in number


def test_v7_propose_tree_string_and_bad_enum_are_fixable(tmp_path: Path):
    string_msg = _propose(_v7_builder(), tmp_path).invoke(
        {"nodes": [_patient("sex", "string")]}
    )
    assert string_msg.startswith("Nothing written")
    assert "bool, number, or enum" in string_msg

    missing = _propose(_v7_builder(), tmp_path / "missing").invoke(
        {"nodes": [_patient("sex", "enum")]}
    )
    assert missing.startswith("Nothing written")
    assert "allowed_values" in missing

    dupes = _propose(_v7_builder(), tmp_path / "dupes").invoke(
        {"nodes": [_patient("sex", "enum", allowed_values=["M", "M"])]}
    )
    assert dupes.startswith("Nothing written")
    assert "distinct" in dupes


def test_formula_out_of_list_constant_and_ordering_are_rejected():
    gb = _v7_builder()
    assert "successfully" in gb.define_patient_node(
        "sex",
        "enum",
        "sex",
        [S1],
        quote=_span(),
        Name="Sex",
        allowed_values=["M", "F"],
    )
    outside = gb.define_patient_node(
        "female_patient",
        "bool",
        "female",
        [S1],
        quote=_span(),
        Name="Female Patient",
        formula="sex == 'X'",
    )
    assert outside.startswith("ArithmeticError")
    assert "sex" in outside
    assert '["M","F"]' in outside or "['M', 'F']" in outside or '["M", "F"]' in outside

    ordering = gb.define_patient_node(
        "older_code",
        "bool",
        "order",
        [S1],
        quote=_span(),
        Name="Older Code",
        formula="sex < 'M'",
    )
    assert ordering.startswith("ArithmeticError")
    assert "ordering" in ordering.lower() or "==, !=, in, or not in" in ordering

    ok = gb.define_patient_node(
        "female_patient",
        "bool",
        "female",
        [S1],
        quote=_span(),
        Name="Female Patient",
        formula="sex == 'F'",
    )
    assert "successfully" in ok


def test_allowed_values_graphml_round_trip_through_one_helper(tmp_path: Path):
    encoded = encode_allowed_values(["M", "F"])
    assert encoded == '["M","F"]'
    assert decode_allowed_values(encoded) == ["M", "F"]
    assert decode_allowed_values(["M", "F"]) == ["M", "F"]

    graph = nx.DiGraph()
    graph.add_node(
        "sex",
        type="Patient",
        datatype="enum",
        allowed_values=["M", "F"],
        subject_key="sex",
        description="sex",
        Name="Sex",
    )
    path = tmp_path / "g.graphml"
    save_graphml(graph, path)
    xml = path.read_text(encoding="utf-8")
    root = ET.fromstring(xml)
    keys = []
    for key in root.findall("g:key", GRAPHML_NS) or root.findall("key"):
        name = key.attrib.get("attr.name") or key.attrib.get("{http://graphml.graphdrawing.org/xmlns}attr.name")
        if name == "allowed_values" or key.attrib.get("attr.name") == "allowed_values":
            keys.append(key)
    if not keys:
        for key in root.iter():
            if key.tag.endswith("key") and key.attrib.get("attr.name") == "allowed_values":
                keys.append(key)
    assert keys, xml
    assert keys[0].attrib.get("attr.type") == "string"
    assert keys[0].attrib.get("for") == "node"
    assert '["M","F"]' in xml

    loaded_builder = builder_load_graphml(path)
    loaded_engine = engine_load_graphml(path)
    for loaded in (loaded_builder, loaded_engine):
        assert loaded.nodes["sex"]["datatype"] == "enum"
        assert decode_allowed_values(loaded.nodes["sex"][ALLOWED_VALUES_ATTR]) == ["M", "F"]
        assert ALLOWED_VALUES_ATTR in loaded.nodes["sex"]


def test_enum_without_support_fails_loudly():
    node = {
        "type": "Patient",
        "datatype": "enum",
        ALLOWED_VALUES_ATTR: encode_allowed_values(["M", "F"]),
    }
    with pytest.raises(ValueError, match="enum"):
        restore_patient_node_attrs(node, supported=PATIENT_DATATYPES_V5)
    restore_patient_node_attrs(
        {
            "type": "Patient",
            "datatype": "enum",
            ALLOWED_VALUES_ATTR: encode_allowed_values(["M", "F"]),
        }
    )


def test_rule_results_identical_for_enum_and_string_sex():
    string_graph = _sex_graph(enum=False)
    enum_graph = _sex_graph(enum=True)
    samples = [
        {"sex": "M", "age": 50},
        {"sex": "F", "age": 20},
        {"sex": "M", "age": 20},
    ]
    for subject in samples:
        assert _rule_hits(string_graph, subject) == _rule_hits(enum_graph, subject)


def test_coerce_patient_value_enum_match_and_log(caplog: pytest.LogCaptureFixture):
    allowed = ["M", "F"]
    assert coerce_patient_value("f", "enum", allowed_values=allowed, node_id="sex") == "F"
    assert coerce_patient_value("F", "enum", allowed_values=allowed, node_id="sex") == "F"
    with caplog.at_level(logging.INFO, logger="symptom_detection.patient_values"):
        missing = coerce_patient_value(
            "female", "enum", allowed_values=allowed, node_id="sex"
        )
    assert missing is UNAVAILABLE
    text = "\n".join(caplog.messages)
    assert "sex" in text
    assert "female" in text
    assert "M" in text and "F" in text
    assert coerce_patient_value("78", "number") == 78
    assert coerce_patient_value("true", "bool") is True


def test_v5_builder_still_writes_string():
    gb = _v5_builder()
    message = gb.define_patient_node(
        "sex",
        "string",
        "sex",
        [S1],
        quote=_span(),
        Name="Sex",
    )
    assert "successfully" in message
    assert gb.G.nodes["sex"]["datatype"] == "string"
    enum = gb.define_patient_node(
        "rhythm",
        "enum",
        "rhythm",
        [S1],
        quote=_span(),
        Name="Rhythm",
        allowed_values=["sinus"],
    )
    assert enum.startswith("Error:")
    assert "enum" in enum.lower() or "string" in enum
