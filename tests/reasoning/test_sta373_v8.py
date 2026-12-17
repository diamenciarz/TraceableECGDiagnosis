"""STA-373: V8 report agent."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import networkx as nx

from app.evaluation_agents import _discover_reasoning_versions, default_version, registered_versions
from ecgpipeline.paths import REPO_ROOT
from reasoning.embed_grammar import WIDGET_EXAMPLES, embed_examples_for
from reasoning.kb_attributes import (
    category_of,
    kb_display_enabled,
    node_attribute_payload,
    seriousness_mark,
)
from reasoning.report_render import diagnosis_category, serious_diagnosis_ids
from reasoning.standard_statements import format_lookup_result, load_statements_file, lookup_statements
from reasoning.turn_loop import build_system_prompt, is_turn_loop_package, load_package_config, package_dir
from reasoning.worker_spec import is_v7_agent

V8 = REPO_ROOT / "data" / "reasoning_agents" / "V8"
DEMO_GRAPH = REPO_ROOT / "data" / "graph_building" / "runs" / "run_20261028_175641" / "Graph.graphml"
_GRAPHML_NS = {"g": "http://graphml.graphdrawing.org/xmlns"}
_FIXTURE_IDS = (
    "STEMI",
    "Long_QT",
    "Right_Bundle_Branch_Block",
    "Wide_QRS_Rule",
    "Left_Ventricular_Hypertrophy",
    "ST_Elevation_Rule",
    "Sinus_Rhythm",
    "Anterior_Ischaemia",
    "Conduction_Block",
)
_PROMPT_GLOBS = ("prompts/*.txt", "skills/*.md")


def _demo_diagnosis_ids() -> set[str]:
    ids = set(_FIXTURE_IDS)
    if not DEMO_GRAPH.is_file():
        return ids
    root = ET.parse(DEMO_GRAPH).getroot()
    keys = {
        key.get("id"): key.get("attr.name")
        for key in root.findall("g:key", _GRAPHML_NS)
    }
    for node in root.findall(".//g:node", _GRAPHML_NS):
        attrs = {
            keys.get(item.get("key"), item.get("key")): (item.text or "")
            for item in node.findall("g:data", _GRAPHML_NS)
        }
        if attrs.get("type") == "Diagnosis" and node.get("id"):
            ids.add(str(node.get("id")))
    return ids


def _v8_prompt_texts() -> dict[str, str]:
    documents: dict[str, str] = {}
    for pattern in _PROMPT_GLOBS:
        for path in sorted(V8.glob(pattern)):
            documents[str(path.relative_to(V8))] = path.read_text(encoding="utf-8")
    return documents


def test_v8_system_prompt_assembles() -> None:
    config = load_package_config("V8")
    text = build_system_prompt(package_dir("V8"), config)
    assert "{skill_index}" not in text
    assert "case_inputs" in text
    assert "workers" in text
    assert "ecg_report" in text
    assert "standard_statement" in text
    assert "request_context_tab" in text
    assert "kb_attributes" in text
    addendum = (V8 / "prompts" / "sta369_addendum.txt").read_text(encoding="utf-8")
    assert "Needs confirmation" in addendum
    assert "Needs confirmation" not in text


def test_v9_is_the_default_reasoning_version_and_v8_stays_registered() -> None:
    assert is_turn_loop_package("V8")
    assert is_turn_loop_package("V9")
    assert is_turn_loop_package("V10")
    assert is_v7_agent("V8")
    assert is_v7_agent("V9")
    assert is_v7_agent("V10")
    names = registered_versions("reasoning")
    assert "V8" in names
    assert "V9" in names
    assert "V10" in names
    assert default_version("reasoning") == "V10"


def test_leftover_v5_pycache_dir_is_not_discovered(tmp_path: Path, monkeypatch) -> None:
    leftover = tmp_path / "V5" / "__pycache__"
    leftover.mkdir(parents=True)
    (leftover / "run.cpython-312.pyc").write_bytes(b"\0")
    real = tmp_path / "V8"
    real.mkdir()
    (real / "run.py").write_text("# package\n", encoding="utf-8")
    (real / "config.yaml").write_text("agent_name: V8\n", encoding="utf-8")
    monkeypatch.setattr("app.evaluation_agents.REASONING_AGENTS_DIR", tmp_path)
    assert _discover_reasoning_versions() == ["V8"]
    assert registered_versions("reasoning", {"reasoning": {"V8": {}}}) == ["V8"]


def test_kb_attribute_accessor_exposes_present_fields_only() -> None:
    graph = nx.DiGraph()
    graph.add_node(
        "X",
        type="Diagnosis",
        Name="Placeholder",
        description="stored description",
        quotes=[{"text": "a stored quote"}],
    )
    config = {
        "kb_attributes": {
            "seriousness_fields": ["severity", "urgency"],
            "category_fields": ["category", "group", "family"],
        }
    }
    assert kb_display_enabled(config)
    payload = node_attribute_payload(graph, "X", config)
    assert payload is not None
    assert payload["description"] == "stored description"
    assert payload["quotes"]
    assert "severity" not in payload.get("named_fields", {})
    assert "severity" in payload["named_fields_absent"]
    assert seriousness_mark(graph.nodes["X"], config) is False
    assert category_of(graph.nodes["X"], config) == ""

    graph.nodes["X"]["severity"] = "high"
    graph.nodes["X"]["category"] = "ST-T"
    graph.nodes["X"]["sources"] = ["Source/V1/1"]
    graph.nodes["X"]["text"] = "stored body text"
    payload_full = node_attribute_payload(graph, "X", config)
    assert payload_full is not None
    assert payload_full["sources"] == ["Source/V1/1"]
    assert payload_full["text"] == "stored body text"
    assert seriousness_mark(graph.nodes["X"], config) is True
    assert category_of(graph.nodes["X"], config) == "ST-T"


def test_v8_seriousness_and_category_ignore_names() -> None:
    graph = nx.DiGraph()
    graph.add_node("STEMI", type="Diagnosis", Name="Anterior ST elevation")
    graph.add_node("Right_Bundle_Branch_Block", type="Diagnosis", Name="Right bundle branch block")
    case = {
        "candidates": [
            {"id": "STEMI"},
            {"id": "Right_Bundle_Branch_Block"},
        ]
    }
    v8 = load_package_config("V8")
    assert "serious_diagnoses" not in v8
    assert serious_diagnosis_ids(case, graph, v8) == set()
    graph.nodes["STEMI"]["severity"] = True
    assert serious_diagnosis_ids(case, graph, v8) == {"STEMI"}
    del graph.nodes["STEMI"]["severity"]
    assert serious_diagnosis_ids(case, graph, v8) == set()
    assert diagnosis_category("Right_Bundle_Branch_Block", graph=graph, case=case) == "QRS"
    assert diagnosis_category(
        "Right_Bundle_Branch_Block",
        graph=graph,
        case=case,
        config=v8,
    ) == "Other"


def _demo_diagnosis_attrs() -> dict[str, dict[str, str]]:
    if not DEMO_GRAPH.is_file():
        return {}
    root = ET.parse(DEMO_GRAPH).getroot()
    keys = {
        key.get("id"): key.get("attr.name")
        for key in root.findall("g:key", _GRAPHML_NS)
    }
    nodes: dict[str, dict[str, str]] = {}
    for node in root.findall(".//g:node", _GRAPHML_NS):
        ident = str(node.get("id") or "")
        attrs = {
            str(keys.get(item.get("key"), item.get("key"))): (item.text or "")
            for item in node.findall("g:data", _GRAPHML_NS)
        }
        if attrs.get("type") == "Diagnosis" and ident:
            nodes[ident] = attrs
    return nodes


def test_demo_kb_has_no_severity_and_v8_does_not_guess() -> None:
    nodes = _demo_diagnosis_attrs()
    assert nodes
    reserved = {"severity", "urgency", "category", "group", "family"}
    for ident, attrs in nodes.items():
        assert reserved.isdisjoint(attrs), ident
    graph = nx.DiGraph()
    for ident, attrs in nodes.items():
        graph.add_node(ident, **attrs)
    case = {"candidates": [{"id": ident} for ident in nodes]}
    v8 = load_package_config("V8")
    assert serious_diagnosis_ids(case, graph, v8) == set()
    payload = node_attribute_payload(graph, next(iter(nodes)), v8)
    assert payload is not None
    assert "severity" in payload.get("named_fields_absent", [])
    assert "severity" not in payload.get("named_fields", {})


def test_v8_embed_examples_use_placeholders() -> None:
    assert "Right_Bundle_Branch_Block" in WIDGET_EXAMPLES["evidence"]
    generic = embed_examples_for({"generic_embed_examples": True})
    assert "Right_Bundle_Branch_Block" not in generic["evidence"]
    assert "diagnosis=X" in generic["evidence"]
    v8 = embed_examples_for(load_package_config("V8"))
    assert "diagnosis=X" in v8["evidence"]
    assert "Right_Bundle_Branch_Block" not in v8["evidence"]


def test_standard_statement_handles_missing_empty_and_lookup(tmp_path: Path) -> None:
    missing = load_statements_file(tmp_path / "nope.json")
    assert missing["available"] is False
    assert missing["statements"] == []
    empty_path = tmp_path / "empty.json"
    empty_path.write_text("{}\n", encoding="utf-8")
    empty = load_statements_file(empty_path)
    assert empty["available"] is True
    assert empty["statements"] == []
    miss = format_lookup_result(empty, "X")
    assert miss["matches"] == []
    assert "KB node name" in miss["note"]

    catalog = load_statements_file(V8 / "data" / "standard_statements.json")
    assert catalog["available"] is True
    assert catalog["aliases_reviewed"] is False
    assert catalog["license"] == "CC-BY-4.0"
    assert "PTB-XL" in catalog["source"]
    assert "Wagner" in catalog["source"]
    assert len(catalog["statements"]) == 71
    for row in catalog["statements"]:
        assert "Mason" not in str(row.get("statement_text") or "")
    hits = lookup_statements(catalog, "SCP:NORM")
    assert hits and hits[0]["statement_text"] == "normal ECG"
    alias = format_lookup_result(catalog, "suspected_rca_occlusion")
    assert alias["matches"]
    assert alias["aliases_reviewed"] is False
    assert "unreviewed" in alias["aliases_note"]
    readme = (V8 / "data" / "README.md").read_text(encoding="utf-8")
    assert "Wagner" in readme
    assert "CC BY 4.0" in readme
    assert "aliases_reviewed" in readme
    prompt = (V8 / "skills" / "ecg_report.md").read_text(encoding="utf-8")
    assert "standard_statement" in prompt
    assert "kb_attributes" in prompt
    assert "KB node name" in prompt


def test_request_context_tab_budget_and_empty_records(tmp_path: Path) -> None:
    from reasoning.context_tab_request import (
        load_request_count,
        make_request_context_tab_tool,
        store_request_count,
    )
    from reasoning.run_state import ReasoningRunState

    state = ReasoningRunState.load(tmp_path)
    config = load_package_config("V8")
    tool = make_request_context_tab_tool(state, config=config, llm=None, agent_name="V8")
    payload = json.loads(tool.invoke({"kind": "patient_context"}))
    assert payload["built"] is False
    assert "no patient records" in payload["reason"]
    store_request_count(tmp_path, int(config["context_tab_requests"]["max"]))
    blocked = tool.invoke({"kind": "patient_context"})
    assert blocked.startswith("Error:")
    assert load_request_count(tmp_path) == int(config["context_tab_requests"]["max"])


def test_v8_prompt_files_omit_demo_diagnosis_ids() -> None:
    needles = {item for item in _demo_diagnosis_ids() if len(item) >= 4}
    found: list[str] = []
    for name, text in _v8_prompt_texts().items():
        for ident in needles:
            if ident in text:
                found.append(f"{name}:{ident}")
    assert found == []
    addendum = (V8 / "prompts" / "sta369_addendum.txt").read_text(encoding="utf-8")
    assert "Needs confirmation" in addendum
    assert addendum not in build_system_prompt(package_dir("V8"), load_package_config("V8"))
