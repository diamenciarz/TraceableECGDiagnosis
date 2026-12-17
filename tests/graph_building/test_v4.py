"""V4 keeps one home per rule and drops stored context in the harness."""

from __future__ import annotations

from tests.helpers.step_fixtures import write_builder_cost_rows

import json
import threading
import time
from pathlib import Path

import yaml
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ecgpipeline.paths import AGENTS_DIR
from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.context_offload import ContextOffloadMiddleware
from graph_building.corpus import SourceCatalog
from graph_building.node_history import NodeHistoryLog
from graph_building.runner import _load_agent_module
from graph_building.tool_catalog import catalog_for_agent
from graph_building.tools import read_skill_tool

V4 = AGENTS_DIR / "V4"


def test_v4_prefix_matches_config_and_the_prompt_does_not_restate_policy():
    config = yaml.safe_load((V4 / "config.yaml").read_text(encoding="utf-8"))
    module = _load_agent_module("V4", V4)
    assert module.prefix_skill_names(config) == [
        "application",
        "pipeline",
        "grounding",
        "node_types",
        "diagnosis_trees",
        "tree",
        "diagnosis_names",
        "qualifiers",
    ]
    assert config["prefix_skills"] == module.prefix_skill_names(config)
    assert "audit_quality" not in config["prefix_skills"]
    assert config["on_demand_skills"] == ["audit_quality", "ecg_scripts"]
    assert "builtin_skills" not in config
    prompt = (V4 / "prompts" / "main_agent.txt").read_text(encoding="utf-8")
    pipeline = (V4 / "skills" / "pipeline.md").read_text(encoding="utf-8")
    run_source = (V4 / "run.py").read_text(encoding="utf-8")
    assert "coherent set of diagnoses" not in prompt
    assert "uncovered/content" not in prompt
    assert "coherent set of diagnoses" not in pipeline
    assert "capacity, not a target" in pipeline
    assert "uncovered/content" in pipeline
    trees = (V4 / "skills" / "diagnosis_trees.md").read_text(encoding="utf-8")
    tree_skill = (V4 / "skills" / "tree.md").read_text(encoding="utf-8")
    assert "Include every new node in that call." in trees
    assert "already on the graph" in trees
    assert "The **Diagnosis**." in trees
    assert "ECG parents" not in pipeline
    assert "results_in" not in pipeline
    assert "diagnosis_trees skill" in pipeline
    assert "update_playbook" not in pipeline
    assert "inject_playbook" not in run_source
    assert "Include every new node" not in prompt
    assert "Include every new node" not in tree_skill
    assert "coherent set of diagnoses" in config["checkpointing_instructions"]
    assert "capacity, not a target" not in run_source
    assert "PREFIX_SKILLS" not in run_source
    assert "stub_stored=False" in run_source
    assert "serialize_writes" not in run_source
    assert "inject_status=True" in run_source
    assert "context_cap_path=PREFERENCES_PATH" in run_source
    assert "include_lookups=False" in run_source


def _turn():
    return [
        AIMessage(
            content="write",
            tool_calls=[
                {
                    "name": "propose_tree",
                    "id": "p1",
                    "type": "tool_call",
                    "args": {"nodes": [{"node_name": "stemi", "quote": "x" * 80}]},
                },
                {
                    "name": "get_sections",
                    "id": "g1",
                    "type": "tool_call",
                    "args": {"file": "Book", "sections": True},
                },
                {
                    "name": "propose_tree",
                    "id": "p2",
                    "type": "tool_call",
                    "args": {"nodes": [{"node_name": "bad"}]},
                },
                {
                    "name": "list_nodes",
                    "id": "old",
                    "type": "tool_call",
                    "args": {},
                },
            ],
        ),
        ToolMessage(
            content="Wrote 1 node, modified 0, 1 edge.",
            name="propose_tree",
            tool_call_id="p1",
        ),
        ToolMessage(
            content="source=Book/V1/0\nThe ST segment is elevated.",
            name="get_sections",
            tool_call_id="g1",
        ),
        ToolMessage(
            content="Nothing written. Draft kept (1 node, 1 problem).",
            name="propose_tree",
            tool_call_id="p2",
        ),
        ToolMessage(
            content="old node list " + ("n" * 400),
            name="list_nodes",
            tool_call_id="old",
        ),
        AIMessage(
            content="again",
            tool_calls=[{"name": "list_nodes", "id": "new", "type": "tool_call", "args": {}}],
        ),
        ToolMessage(content="new node list", name="list_nodes", tool_call_id="new"),
    ]


def _bodies(update):
    assert update is not None
    return [item for item in update["messages"] if getattr(item, "id", None) != "__remove_all__"]


def test_v4_stubs_a_stored_write_and_keeps_sections_and_errors(tmp_path: Path):
    middleware = ContextOffloadMiddleware(tmp_path, stub_stored=True)
    messages = _bodies(middleware.before_model({"messages": _turn()}))
    by_id = {item.tool_call_id: item for item in messages if isinstance(item, ToolMessage)}
    assert "offloaded" in str(by_id["p1"].content)
    assert "Wrote 1 node" not in str(by_id["p1"].content)
    assert "The ST segment is elevated." in str(by_id["g1"].content)
    assert "offloaded" not in str(by_id["g1"].content)
    assert "Nothing written" in str(by_id["p2"].content)
    assert "offloaded" in str(by_id["old"].content)
    assert "new node list" in str(by_id["new"].content)
    calls = {call["id"]: call for call in messages[0].tool_calls}
    assert calls["p1"]["args"].get("_offloaded") is True
    assert "quote" not in calls["p1"]["args"]
    assert calls["p2"]["args"]["nodes"][0]["node_name"] == "bad"
    assert calls["g1"]["args"]["file"] == "Book"

    original = _turn()
    untouched = ContextOffloadMiddleware(tmp_path / "v3")
    left = untouched.before_model({"messages": original})
    kept = original if left is None else _bodies(left)
    kept_by_id = {item.tool_call_id: item for item in kept if isinstance(item, ToolMessage)}
    assert "Wrote 1 node" in str(kept_by_id["p1"].content)


def test_v4_middleware_does_not_serialize_tool_calls(tmp_path: Path):
    middleware = ContextOffloadMiddleware(tmp_path)

    def peak(names: list[str]) -> int:
        active = {"n": 0, "max": 0}
        guard = threading.Lock()
        start = threading.Barrier(len(names))

        def handler(request):
            with guard:
                active["n"] += 1
                active["max"] = max(active["max"], active["n"])
            time.sleep(0.2)
            with guard:
                active["n"] -= 1
            return ToolMessage(
                content="ok",
                tool_call_id=request.tool_call["id"],
                name=request.tool_call["name"],
            )

        def call(name: str) -> None:
            start.wait()

            class Request:
                tool_call = {"name": name, "id": name, "args": {}}
                state = {"messages": []}

            middleware.wrap_tool_call(Request(), handler)

        threads = [threading.Thread(target=call, args=(name,)) for name in names]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return active["max"]

    assert peak(["propose_tree", "define_ecg_node"]) == 2
    assert peak(["list_nodes", "get_graph_summary"]) == 2


def test_v4_context_message_includes_coverage_tasks_and_graph(tmp_path: Path):
    (tmp_path / "tasks.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {"title": "encode posterior criteria", "status": "open"},
                    {"title": "check qualifiers", "status": "in_progress"},
                    {"title": "saved", "status": "done"},
                ]
            }
        ),
        encoding="utf-8",
    )
    write_builder_cost_rows(tmp_path, [{"prompt_tokens": 402000, "context_length": 1050000}])
    documents = [
        Document(
            page_content="ST elevation.",
            metadata={"source_id": "Book/V1/0", "file_name": "Book", "title": "Intro"},
        )
    ]

    class Graph:
        def number_of_nodes(self):
            return 120

        def number_of_edges(self):
            return 54

    class Builder:
        G = Graph()

    middleware = ContextOffloadMiddleware(
        tmp_path,
        context_length=1050000,
        inject_status=True,
        graph=Builder(),
        documents=documents,
    )
    update = middleware.before_model({"messages": [HumanMessage(content="build", id="human")]})
    text = _bodies(update)[-1].content
    assert text.startswith("Context: 402000 of 1050000 tokens.")
    assert "Coverage: Book: 1/1." in text
    assert "Tasks: 2 open — encode posterior criteria; check qualifiers." in text
    assert "Graph: 120 nodes, 54 edges." in text

    plain = ContextOffloadMiddleware(tmp_path, context_length=1050000)
    plain_update = plain.before_model({"messages": [HumanMessage(content="build", id="human")]})
    assert _bodies(plain_update)[-1].content == "Context: 402000 of 1050000 tokens."


def test_v4_read_skill_skips_prefix_and_loads_audit(tmp_path: Path):
    package = tmp_path / "skills"
    package.mkdir()
    (package / "pipeline.md").write_text("# Pipeline\n\nOpen a file.\n", encoding="utf-8")
    (package / "audit_quality.md").write_text(
        "# Audit quality requirements\n\nProof-read the whole graph.\n",
        encoding="utf-8",
    )
    local = tmp_path / "run_skills"
    local.mkdir()
    (local / "mine.md").write_text("# Mine\n\nA run-local skill.\n", encoding="utf-8")
    tool = read_skill_tool(local, package_skills_dir=package, prefix_skills=["pipeline", "qualifiers"])
    assert tool.invoke({"skill_name": "pipeline"}) == "Already in the system prompt."
    assert "Proof-read the whole graph." in tool.invoke({"skill_name": "audit_quality"})
    assert "A run-local skill." in tool.invoke({"skill_name": "mine"})
    plain = read_skill_tool(local, package_skills_dir=package)
    assert "Open a file." in plain.invoke({"skill_name": "pipeline"})


def test_v4_mounts_get_node_details_once(tmp_path: Path):
    module = _load_agent_module("V4", V4)
    kg = GraphBuilder()
    history = NodeHistoryLog(tmp_path, agent_name="V4")
    checkpoints = CheckpointManager(
        run_path=tmp_path,
        kg_builder=kg,
        memory_file=tmp_path / "memory.json",
        agent_name="V4",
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
        prefix_skills=["pipeline"],
    )
    names = [item.name for item in tools]
    assert names.count("get_node_details") == 1
    assert names.count("get_edge_details") == 1
    assert names.count("query_node_names") == 1
    assert names.count("show_subtree") == 1
    assert "read_ledger" in names
    assert "write_handoff" in names
    assert "finish_sections" in names
    assert "record_global_rule" in names
    assert "list_global_rules" in names
    assert "read_playbook" not in names
    assert "update_playbook" not in names
    assert "list_context" not in names
    assert "offload_context" not in names
    catalog = catalog_for_agent(V4)
    assert [agent["id"] for agent in catalog] == ["lead"]
    groups = catalog[0]["groups"]
    flat = [row["id"] for group in groups for row in group["tools"]]
    assert flat.count("get_node_details") == 1
    assert "show_subtree" in flat
    assert "read_ledger" in flat
    assert "write_handoff" in flat
    assert "record_global_rule" in flat
    assert "list_global_rules" in flat
    assert "read_playbook" not in flat
    assert "update_playbook" not in flat
    assert "list_context" not in flat
    assert "offload_context" not in flat
