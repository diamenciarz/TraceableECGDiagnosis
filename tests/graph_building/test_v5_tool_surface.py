"""STA-91: V5 lead tool surface after the merge-and-drop."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ecgpipeline.paths import AGENTS_DIR
from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.context_editing import SUPERSEDED_LIST_TOOLS
from graph_building.corpus import SourceCatalog
from graph_building.node_history import NodeHistoryLog
from graph_building.runner import _load_agent_module
from graph_building.tool_schema import (
    FEATURE_FAMILIES,
    V5_ECG_SCRIPT_TOOLS,
    V5_IN_VIEW_TOOLS,
    V5_LEAD_TOOLS,
    V5_REVISE_GRAPH_TOOLS,
    extract_examples,
)
from graph_building.tools import describe_ecg_features_tool, get_graph_analysis_tools
from tests.graph_building.span_factory import quotes

V5 = AGENTS_DIR / "V5"
S1 = "ECG_Emergency_Decision_Making/V1/1"
_REMOVED = frozenset(
    {
        "list_versions",
        "find_sections_about",
        "find_sections_mentioning",
        "find_exact_text",
        "list_formulas",
        "list_disconnected_nodes",
        "get_all_ecg_nodes",
        "get_edge_details",
        "link_qualifier",
        "trigger_qualifier",
        "add_or_update_edge",
        "list_skills",
        "create_skill",
        "define_ecg_script",
        "revise_ecg_script",
    }
)


def _front_matter_tools(name: str) -> list[str]:
    text = (V5 / "skills" / f"{name}.md").read_text(encoding="utf-8")
    assert text.startswith("---\n"), name
    _, rest = text.split("---\n", 1)
    raw, _, _ = rest.partition("\n---")
    payload = yaml.safe_load(raw) or {}
    return [str(item) for item in (payload.get("tools") or [])]


def _v5_tools(tmp_path: Path, graph: GraphBuilder | None = None):
    module = _load_agent_module("V5", V5)
    kg = graph if graph is not None else GraphBuilder()
    kg.set_persist_quotes(False)
    history = NodeHistoryLog(tmp_path, agent_name="V5")
    checkpoints = CheckpointManager(
        run_path=tmp_path,
        kg_builder=kg,
        memory_file=tmp_path / "memory.json",
        agent_name="V5",
    )
    tools = module.build_tools(
        kg=kg,
        history=history,
        run_path=tmp_path,
        run_name=tmp_path,
        catalog=SourceCatalog(documents_root=tmp_path, files=[]),
        documents=[],
        file_status=None,
        checkpoint_manager=checkpoints,
        prefix_skills=["application"],
    )
    return kg, {item.name: item for item in tools}


def test_v5_mounts_exactly_the_44_lead_tools(tmp_path: Path):
    assert len(V5_IN_VIEW_TOOLS) == 35
    assert len(V5_REVISE_GRAPH_TOOLS) == 8
    assert V5_ECG_SCRIPT_TOOLS == frozenset({"write_ecg_script"})
    assert len(V5_LEAD_TOOLS) == 44
    _graph, tools = _v5_tools(tmp_path)
    assert set(tools) == V5_LEAD_TOOLS
    assert not (_REMOVED & set(tools))


def test_skill_front_matter_names_the_nine_gated_tools():
    assert set(_front_matter_tools("revise_graph")) == V5_REVISE_GRAPH_TOOLS
    assert set(_front_matter_tools("ecg_scripts")) == V5_ECG_SCRIPT_TOOLS
    gated = V5_REVISE_GRAPH_TOOLS | V5_ECG_SCRIPT_TOOLS
    for path in (V5 / "skills").glob("*.md"):
        if path.stem in {"revise_graph", "ecg_scripts"}:
            continue
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---"):
            continue
        assert not (set(_front_matter_tools(path.stem)) & gated), path.name


def test_superseded_list_keeps_old_names_and_adds_renamed_tools():
    assert "list_formulas" in SUPERSEDED_LIST_TOOLS
    assert "list_disconnected_nodes" in SUPERSEDED_LIST_TOOLS
    assert "list_versions" in SUPERSEDED_LIST_TOOLS
    assert "find_sections" in SUPERSEDED_LIST_TOOLS
    assert "find_sections_about" in SUPERSEDED_LIST_TOOLS
    assert "find_sections_mentioning" in SUPERSEDED_LIST_TOOLS
    assert "describe_ecg_features" in SUPERSEDED_LIST_TOOLS


def test_list_nodes_with_formula_matches_list_formulas(tmp_path: Path):
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.define_diagnosis_node(
        "orphan_dx",
        "unlinked",
        [S1],
        quote=quotes(graph, {S1: "unlinked diagnosis"}),
        Name="Orphan Dx",
    )
    graph.define_ecg_node(
        "tachycardia",
        bool,
        "heart_rate > 100",
        "fast rate",
        [S1],
        quote=quotes(graph, {S1: "heart rate above 100"}),
        Name="Tachycardia",
    )
    _kg, tools = _v5_tools(tmp_path, graph)
    listed = json.loads(tools["list_nodes"].invoke({"with_formula": True}))
    analysis = {item.name: item for item in get_graph_analysis_tools(graph)}
    formulas = json.loads(analysis["list_formulas"].invoke({}))
    assert listed == formulas
    labels = {row["label"] for row in listed}
    assert "tachycardia" in labels
    assert "heart_rate" not in labels
    assert "orphan_dx" not in labels
    assert "list_formulas" not in tools


def test_validate_graph_reports_disconnected_literature_nodes(tmp_path: Path):
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.define_diagnosis_node(
        "orphan_dx",
        "unlinked",
        [S1],
        quote=quotes(graph, {S1: "unlinked diagnosis"}),
        Name="Orphan Dx",
    )
    _kg, tools = _v5_tools(tmp_path, graph)
    flags = tools["validate_graph"].invoke({})
    assert "orphan_dx" in flags
    assert "no edges" in flags
    assert "list_disconnected_nodes" not in tools


def test_describe_ecg_features_covers_every_builtin_from_get_all_ecg_nodes():
    graph = GraphBuilder()
    listed = set(graph.get_all_ecg_nodes())
    assert listed
    describe = describe_ecg_features_tool(graph)
    covered: set[str] = set()
    for family in FEATURE_FAMILIES:
        text = describe.invoke({"family": family})
        assert not text.startswith("Error"), family
        for line in text.splitlines():
            if " — " not in line:
                continue
            node_id = line.split(" — ", 1)[0].strip()
            if node_id in listed:
                covered.add(node_id)
    assert covered == listed
    overview = describe.invoke({})
    for family in FEATURE_FAMILIES:
        assert family in overview


def test_get_node_details_carries_neighbour_relationship_and_sources(tmp_path: Path):
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.define_ecg_node(
        "tachycardia",
        bool,
        "heart_rate > 100",
        "fast rate",
        [S1],
        quote=quotes(graph, {S1: "heart rate above 100"}),
        Name="Tachycardia",
    )
    graph.define_diagnosis_node(
        "fast_rhythm",
        "fast",
        [S1],
        quote=quotes(graph, {S1: "fast rhythm"}),
        Name="Fast Rhythm",
    )
    graph.define_rule_node(
        "rule_fast",
        "tachycardia",
        "fast if tachy",
        [S1],
        quote=quotes(graph, {S1: "fast if tachy"}),
        diagnosis="fast_rhythm",
        Name="Rule Fast",
    )
    _kg, tools = _v5_tools(tmp_path, graph)
    rows = json.loads(tools["get_node_details"].invoke({"node_ids": "rule_fast"}))
    details = rows[0]
    predecessors = {row["id"]: row for row in details["predecessors"]}
    successors = {row["id"]: row for row in details["successors"]}
    assert predecessors["tachycardia"]["relationship"] == "triggers"
    assert S1 in predecessors["tachycardia"]["sources"]
    assert successors["fast_rhythm"]["relationship"] == "results_in"
    assert S1 in successors["fast_rhythm"]["sources"]
    assert "get_edge_details" not in tools


def test_v5_delete_node_still_removes_a_literature_node(tmp_path: Path):
    graph = GraphBuilder()
    graph.set_persist_quotes(False)
    graph.define_diagnosis_node(
        "stale_pattern",
        "retired criterion",
        [S1],
        quote=quotes(graph, {S1: "retired criterion"}),
        Name="Stale Pattern",
    )
    _kg, tools = _v5_tools(tmp_path, graph)
    assert "delete_node" in tools
    result = tools["delete_node"].invoke({"node_ids": ["stale_pattern"]})
    assert "stale_pattern" in result
    assert "Error" not in result
    assert not graph.G.has_node("stale_pattern")
    builtin = tools["delete_node"].invoke({"node_ids": ["heart_rate"]})
    assert builtin.startswith("Error") or "failed" in builtin.lower() or "builtin" in builtin.lower()
    assert graph.G.has_node("heart_rate")


def test_propose_tree_description_has_three_examples_and_names_delete(tmp_path: Path):
    _graph, tools = _v5_tools(tmp_path)
    propose = tools["propose_tree"]
    examples = extract_examples(propose.description or "")
    assert len(examples) == 3
    add, remove, retype = examples
    assert any(node.get("action") == "add" for node in add["nodes"])
    assert any(node.get("incoming") for node in add["nodes"])
    assert any(node.get("outgoing") for node in add["nodes"])
    assert any(node.get("findings") for node in add["nodes"])
    assert remove["nodes"][0]["remove_edges"]
    assert retype["nodes"][0]["remove_edges"]
    assert retype["nodes"][0]["outgoing"]
    text = propose.description or ""
    assert "delete_node" in text
    assert "remove_from_draft" in text
    assert "remove_edges" in text
