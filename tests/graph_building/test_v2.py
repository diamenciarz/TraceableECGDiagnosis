import json
from tests.helpers.step_fixtures import write_builder_cost_rows
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from ecgpipeline.paths import AGENTS_DIR
from graph_building.context_offload import (
    ContextOffloadMiddleware,
    assign_indexes,
    context_rows,
    context_status_line,
    format_context_table,
    offload_messages,
)
from graph_building.corpus import CorpusFile, SourceCatalog
from graph_building.source_selection import SOURCE_SELECTION_ENV
from graph_building.node_history import NodeHistoryLog


def _bind_hello(history: NodeHistoryLog) -> None:
    def lookup(section_id: str):
        if not str(section_id).startswith("Book/"):
            return None
        version = str(section_id).split("/")[1]
        return {
            "text": "hello",
            "source_id": "Book",
            "source_version": version,
            "section": "Intro",
        }

    history.bind_sections(lookup)


def _hello_span(section_id: str) -> dict:
    version = section_id.split("/")[1]
    return {
        "text": "hello",
        "source_id": "Book",
        "source_version": version,
        "section_id": section_id,
        "section": "Intro",
        "start": 0,
        "end": 5,
        "span_kind": "verbatim",
    }
from graph_building.section_reasoning import section_visit_heatmap
from graph_building.tasks import get_task_tools
from graph_building.tools import (
    feedback_tool,
    get_sections_tool,
    get_skill_tools,
    list_files_tool,
    list_skills_tool,
    list_versions_tool,
)


def test_v2_package_is_one_agent():
    root = AGENTS_DIR / "V2"
    assert not (AGENTS_DIR / "V1").exists()
    source = (root / "run.py").read_text(encoding="utf-8")
    assert (root / "config.yaml").is_file()
    assert "def run(" in source
    assert "spawn" not in source.lower()
    assert "report_progress" not in source
    assert "get_history_graph_tools" in source
    assert "get_book_tools" in source
    assert "feedback_tool" in source
    assert "fork_instructions" in source
    assert "file_status" in source
    assert "ContextOffloadMiddleware" in source
    assert "set_formula_policy(\"v11\")" in source
    assert "PREFIX_SKILLS" in source
    assert "audit_quality" not in source.split("PREFIX_SKILLS")[1].split(")")[0]
    assert (root / "skills" / "pipeline.md").is_file()
    assert (root / "skills" / "audit_quality.md").is_file()
    assert not (root / "skills" / "subagent_brief.md").is_file()
    assert "Patient" in (root / "skills" / "node_types.md").read_text(encoding="utf-8")
    prompt = (root / "prompts" / "main_agent.txt").read_text(encoding="utf-8")
    assert "sub-agent" not in prompt.lower()
    assert "V1" not in prompt
    assert "feedback" in prompt
    assert "feedback" in (root / "skills" / "pipeline.md").read_text(encoding="utf-8")


def test_offload_by_index_and_exclude():
    messages = assign_indexes(
        [
            HumanMessage(content="start"),
            ToolMessage(content="files: BookA", name="list_files", tool_call_id="t1"),
            AIMessage(content="I will read section 12"),
            ToolMessage(
                content="source=BookA/V1/12\nTitle: RCA\nSTE in III",
                name="get_section",
                tool_call_id="t2",
            ),
            ToolMessage(
                content="source=BookA/V1/13\nTitle: LBBB\nwide QRS",
                name="get_section",
                tool_call_id="t3",
            ),
        ]
    )
    rows = context_rows(messages)
    ids = {row["tool_name"]: row["id"] for row in rows if row["tool_name"]}
    list_id = ids["list_files"]
    updated, dropped = offload_messages(
        messages,
        tool_names=["get_section"],
        exclude=[list_id],
    )
    assert list_id not in dropped
    assert any("offloaded" in str(item.content) and "re-open with get_sections" in str(item.content) for item in updated)
    assert any("files: BookA" in str(item.content) for item in updated)
    thought_id = next(row["id"] for row in rows if row["kind"] == "assistant")
    updated, dropped = offload_messages(updated, indexes=[thought_id])
    assert thought_id in dropped
    stub = next(item for item in updated if thought_id == int((item.additional_kwargs or {}).get("ctx_id") or 0) or str(item.content).startswith(f"[#{thought_id} offloaded"))
    assert "offloaded thought" in str(stub.content)
    assert f"[#{thought_id}" in str(stub.content)


def test_assign_indexes_keeps_empty_tool_call_content():
    messages = assign_indexes(
        [AIMessage(content="", tool_calls=[{"name": "get_section", "id": "c1", "args": {}}])]
    )
    assert messages[0].content == ""
    assert (messages[0].additional_kwargs or {}).get("ctx_id") == 1


def test_offload_keep_last():
    messages = assign_indexes(
        [
            ToolMessage(content="a", name="get_section", tool_call_id="a"),
            ToolMessage(content="b", name="get_section", tool_call_id="b"),
            ToolMessage(content="c", name="get_section", tool_call_id="c"),
        ]
    )
    updated, dropped = offload_messages(messages, tool_names=["get_section"], keep_last=1)
    assert len(dropped) == 2
    live = [item for item in updated if "offloaded" not in str(item.content)]
    assert len(live) == 1
    assert "c" in str(live[0].content)


def test_get_sections_does_not_write_section_reasoning(tmp_path):
    doc = Document(
        page_content="hello",
        metadata={
            "source_id": "Book/V1/0",
            "file_name": "Book",
            "title": "Intro",
            "index": 0,
            "version": "V1",
        },
    )
    catalog = SourceCatalog(
        documents_root=tmp_path,
        files=[CorpusFile("Book", "V1", ("V1",), tmp_path / "book.jsonl")],
    )
    tool = get_sections_tool([doc], catalog)
    text = tool.invoke({"file": "Book", "sections": "0"})
    assert "hello" in text
    assert "operator" not in text.lower()
    assert set(tool.args) == {"file", "sections", "version"}
    assert not (tmp_path / "section_reasoning.json").exists()


def _write_selection(run_dir) -> None:
    (run_dir / "source_selection.json").write_text(
        json.dumps({"files": [{"name": "Book", "version": "V1", "sections": [0, 1]}]}),
        encoding="utf-8",
    )


def test_section_visit_heatmap_uses_writes(tmp_path, monkeypatch):
    from graph_building import section_reasoning as srmod

    history = NodeHistoryLog(tmp_path, agent_name="V2")
    _bind_hello(history)
    history.append(
        op="created",
        node="rca_occlusion",
        thoughts="Intro claim",
        quotes=[_hello_span("Book/V1/0")],
        sources=["Book/V1/0"],
        tool="define_diagnosis_node",
    )
    catalog = {
        "files": [
            {
                "name": "Book",
                "latest_version": "V1",
                "jsonl_path": str(tmp_path / "book.jsonl"),
            }
        ]
    }
    (tmp_path / "source_catalog.json").write_text(__import__("json").dumps(catalog), encoding="utf-8")
    _write_selection(tmp_path)

    def fake_load(jsonl_path, *, file_name, version):
        return [
            Document(page_content="hello", metadata={"source_id": "Book/V1/0", "index": 0, "title": "Intro"}),
            Document(page_content="later", metadata={"source_id": "Book/V1/1", "index": 1, "title": "Next"}),
        ]

    monkeypatch.setattr(srmod, "load_jsonl_sections", fake_load, raising=False)
    import graph_building.corpus as corpus

    monkeypatch.setattr(corpus, "load_jsonl_sections", fake_load)
    grid = section_visit_heatmap(tmp_path)
    assert grid[0]["file_name"] == "Book"
    by_id = {row["source_id"]: row for row in grid[0]["sections"]}
    assert by_id["Book/V1/0"]["write_count"] == 1
    assert by_id["Book/V1/0"]["writes"][0]["thoughts"] == "Intro claim"
    assert by_id["Book/V1/0"]["writes"][0]["node_name"] == "rca_occlusion"
    assert by_id["Book/V1/1"]["write_count"] == 0
    assert by_id["Book/V1/1"]["writes"] == []


def test_section_visit_heatmap_splits_source_versions(tmp_path, monkeypatch):
    from graph_building import section_reasoning as srmod

    history = NodeHistoryLog(tmp_path, agent_name="V2")
    _bind_hello(history)
    history.append(
        op="created",
        node="v1_node",
        thoughts="V1 intro",
        quotes=[_hello_span("Book/V1/0")],
        sources=["Book/V1/0"],
        tool="define_diagnosis_node",
    )
    history.append(
        op="created",
        node="v2_node",
        thoughts="V2 intro",
        quotes=[_hello_span("Book/V2/0")],
        sources=["Book/V2/0"],
        tool="define_diagnosis_node",
    )
    catalog = {
        "files": [
            {
                "name": "Book",
                "latest_version": "V1",
                "versions": ["V1", "V2"],
                "jsonl_path": str(tmp_path / "book.jsonl"),
            }
        ]
    }
    (tmp_path / "source_catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    _write_selection(tmp_path)

    def fake_load(jsonl_path, *, file_name, version):
        return [
            Document(
                page_content="hello",
                metadata={
                    "source_id": f"Book/{version}/0",
                    "index": 0,
                    "title": "Intro" if version == "V1" else "Intro revised",
                },
            ),
        ]

    monkeypatch.setattr(srmod, "load_jsonl_sections", fake_load, raising=False)
    import graph_building.corpus as corpus

    monkeypatch.setattr(corpus, "load_jsonl_sections", fake_load)
    grid = section_visit_heatmap(tmp_path)
    assert [(row["file_name"], row["version"]) for row in grid] == [("Book", "V1"), ("Book", "V2")]
    v1 = {row["source_id"]: row for row in grid[0]["sections"]}
    v2 = {row["source_id"]: row for row in grid[1]["sections"]}
    assert v1["Book/V1/0"]["writes"][0]["thoughts"] == "V1 intro"
    assert v2["Book/V2/0"]["writes"][0]["thoughts"] == "V2 intro"
    assert v2["Book/V2/0"]["title"] == "Intro revised"


def test_section_visit_heatmap_ignores_truncated_graphml(tmp_path, monkeypatch):
    from graph_building import section_reasoning as srmod

    history = NodeHistoryLog(tmp_path, agent_name="V2")
    _bind_hello(history)
    history.append(
        op="created",
        node="rca_occlusion",
        thoughts="Intro claim",
        quotes=[_hello_span("Book/V1/0")],
        sources=["Book/V1/0"],
        tool="define_diagnosis_node",
    )
    (tmp_path / "Graph.graphml").write_text(
        '<?xml version="1.0"?><graphml><graph><node id="x"><data key="d1">Trunc',
        encoding="utf-8",
    )
    catalog = {
        "files": [
            {
                "name": "Book",
                "latest_version": "V1",
                "jsonl_path": str(tmp_path / "book.jsonl"),
            }
        ]
    }
    (tmp_path / "source_catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    _write_selection(tmp_path)

    def fake_load(jsonl_path, *, file_name, version):
        return [
            Document(page_content="hello", metadata={"source_id": "Book/V1/0", "index": 0, "title": "Intro"}),
        ]

    monkeypatch.setattr(srmod, "load_jsonl_sections", fake_load, raising=False)
    import graph_building.corpus as corpus

    monkeypatch.setattr(corpus, "load_jsonl_sections", fake_load)
    grid = section_visit_heatmap(tmp_path)
    row = grid[0]["sections"][0]
    assert row["write_count"] == 1
    assert row["writes"][0]["thoughts"] == "Intro claim"
    assert row["writes"][0]["formula"] == ""


def test_tasks_without_assignees(tmp_path, monkeypatch):
    import json
    from graph_building import tasks as taskmod

    monkeypatch.setattr(taskmod, "RUN_DIR", tmp_path)
    tools = {item.name: item for item in get_task_tools(Path("run_test"), with_assignees=False)}
    added = json.loads(tools["add_task"].invoke({"title": "encode RCA"}))
    assert "assignee" not in added
    assert added["status"] == "open"
    listed = tools["list_tasks"].invoke({})
    assert "encode RCA" in listed
    schema = tools["add_task"].args_schema.model_json_schema()
    assert "assignee" not in schema.get("properties", {})
    list_schema = tools["list_tasks"].args_schema.model_json_schema()
    assert "assignee" not in list_schema.get("properties", {})
    update_schema = tools["update_task"].args_schema.model_json_schema()
    assert "assignee" not in update_schema.get("properties", {})


def test_list_files_includes_operator_note(tmp_path, monkeypatch):
    selection = tmp_path / "source_selection.json"
    selection.write_text(
        json.dumps(
            {
                "files": [
                    {
                        "name": "BookA",
                        "version": "V1",
                        "sections": [0],
                        "note": "ex. 2023 update; prefer this over the parent",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(SOURCE_SELECTION_ENV, str(selection))
    jsonl = tmp_path / "book.jsonl"
    jsonl.write_text("{}\n", encoding="utf-8")
    catalog = SourceCatalog(
        documents_root=tmp_path,
        files=[CorpusFile("BookA", "V1", ("V1",), jsonl)],
    )
    text = list_files_tool(catalog).invoke({})
    payload = json.loads(text)
    assert payload["files"][0]["operator_note"] == "ex. 2023 update; prefer this over the parent"

    catalog_v2 = SourceCatalog(
        documents_root=tmp_path,
        files=[CorpusFile("BookA", "V2", ("V1", "V2"), jsonl)],
    )
    other = json.loads(list_files_tool(catalog_v2).invoke({}))
    assert "operator_note" not in other["files"][0]

    versions = json.loads(list_versions_tool(catalog).invoke({"file": "BookA"}))
    assert versions["versions"][0]["operator_note"] == "ex. 2023 update; prefer this over the parent"

    section = get_sections_tool(
        [
            Document(
                page_content="section body",
                metadata={
                    "source_id": "BookA/V1/0",
                    "file_name": "BookA",
                    "title": "Intro",
                    "index": 0,
                    "version": "V1",
                    "virtual_path": "data/BookA",
                },
            )
        ],
        catalog,
    ).invoke({"file": "BookA", "sections": 0})
    assert "section body" in section
    assert "operator_note" not in section
    assert "ex. 2023 update" not in section


def test_offload_middleware_exposes_tools(tmp_path):
    middleware = ContextOffloadMiddleware(tmp_path)
    names = {item.name for item in middleware.tools}
    assert names == {"list_context", "offload_context"}


def test_read_skill_sees_package_audit_quality(tmp_path):
    package = AGENTS_DIR / "V2" / "skills"
    tools = {item.name: item for item in get_skill_tools(tmp_path, package_skills_dir=package)}
    listed = tools["list_skills"].invoke({})
    assert "audit_quality (package)" in listed
    assert "already in the system prompt" not in listed
    body = tools["read_skill"].invoke({"skill_name": "audit_quality"})
    assert "validate_graph" in body
    assert "save_graph" in body.lower() or "save_graph" in body


def test_list_skills_marks_prefix_skills_as_already_in_the_system_prompt(tmp_path: Path):
    package = tmp_path / "skills"
    package.mkdir()
    (package / "pipeline.md").write_text("# Pipeline\n\nOpen a file.\n", encoding="utf-8")
    (package / "audit_quality.md").write_text("# Audit\n\nProof-read.\n", encoding="utf-8")
    local = tmp_path / "run_skills"
    local.mkdir()
    (local / "mine.md").write_text("# Mine\n\nRun local.\n", encoding="utf-8")
    listed = list_skills_tool(
        local, package_skills_dir=package, prefix_skills=["pipeline"]
    ).invoke({})
    assert "pipeline (package, already in the system prompt)" in listed
    assert "audit_quality (package)" in listed
    assert "already in the system prompt" not in [
        line for line in listed.splitlines() if line.startswith("audit_quality")
    ][0]
    assert "mine (run)" in listed
    plain = list_skills_tool(local, package_skills_dir=package).invoke({})
    assert "pipeline (package)" in plain
    assert "already in the system prompt" not in plain


def test_feedback_tool_requires_capabilities_repeatability_and_context():
    tool = feedback_tool()
    assert tool.name == "feedback"
    assert set(tool.args) == {"capabilities", "repeatability", "context"}
    assert tool.invoke(
        {"capabilities": "   ", "repeatability": "   ", "context": "   "}
    ).startswith("Error")
    assert "capabilities" in tool.invoke(
        {
            "capabilities": "",
            "repeatability": "Name leaves the same way.",
            "context": "Nothing was missing.",
        }
    )
    assert "repeatability" in tool.invoke(
        {
            "capabilities": "Nothing was missing.",
            "repeatability": "  ",
            "context": "Nothing was missing.",
        }
    )
    assert "context" in tool.invoke(
        {
            "capabilities": "Nothing was missing.",
            "repeatability": "Name leaves the same way.",
            "context": "",
        }
    )
    assert tool.invoke(
        {
            "capabilities": "A list_formulas_by_source tool would have saved re-reading sections.",
            "repeatability": "A skill that fixes Diagnosis name order would make the same chapter land the same tree.",
            "context": "The tool description never said when activation is triggered.",
        }
    ) == "Feedback recorded."


def _define_call(call_id: str, label: str) -> dict:
    return {
        "name": "define_ecg_node",
        "id": call_id,
        "type": "tool_call",
        "args": {
            "label": label,
            "Name": label.replace("_", " "),
            "quote": "x" * 400,
            "thoughts": "why this node",
        },
    }


def test_offload_by_tool_name_stubs_call_arguments_and_result():
    messages = assign_indexes([
        AIMessage(content="", tool_calls=[_define_call("c1", "st_iii")]),
        ToolMessage(content="defined st_iii", name="define_ecg_node", tool_call_id="c1"),
    ])
    updated, dropped = offload_messages(messages, tool_names=["define_ecg_node"])
    call = updated[0].tool_calls[0]
    assert call["id"] == "c1"
    assert call["name"] == "define_ecg_node"
    assert call["args"]["label"] == "st_iii"
    assert call["args"]["_offloaded"] is True
    assert "quote" not in call["args"]
    assert "offloaded" in str(updated[1].content)
    assert "defined st_iii" not in str(updated[1].content)
    assert dropped


def test_offload_keep_last_retains_the_latest_call_arguments():
    messages = assign_indexes([
        AIMessage(content="", tool_calls=[_define_call("c1", "first_node")]),
        ToolMessage(content="ok first", name="define_ecg_node", tool_call_id="c1"),
        AIMessage(content="", tool_calls=[_define_call("c2", "second_node")]),
        ToolMessage(content="ok second", name="define_ecg_node", tool_call_id="c2"),
    ])
    updated, _dropped = offload_messages(messages, tool_names=["define_ecg_node"], keep_last=1)
    assert updated[0].tool_calls[0]["args"].get("_offloaded") is True
    assert "quote" not in updated[0].tool_calls[0]["args"]
    assert updated[2].tool_calls[0]["id"] == "c2"
    assert "quote" in updated[2].tool_calls[0]["args"]
    assert "offloaded" in str(updated[1].content)
    assert updated[3].content == "[#4] ok second" or "ok second" in str(updated[3].content)
    assert "offloaded" not in str(updated[3].content)


def test_list_context_shows_argument_size_and_last_prompt(tmp_path: Path):
    messages = assign_indexes([
        AIMessage(content="", tool_calls=[_define_call("c1", "st_iii")]),
    ])
    rows = context_rows(messages)
    table = format_context_table(rows, prompt_tokens=347060)
    assert table.splitlines()[0] == "Last prompt: 347060 tokens."
    assert "assistant define_ecg_node" in table
    assert "0 chars, args " in table
    assert "args 0" not in table

    write_builder_cost_rows(tmp_path, [{"prompt_tokens": 1200}])
    middleware = ContextOffloadMiddleware(tmp_path)

    class Request:
        tool_call = {"name": "list_context", "id": "list-1", "args": {}}
        state = {"messages": messages}

    listed = middleware.wrap_tool_call(Request(), lambda _request: None)
    assert "Last prompt: 1200 tokens." in listed.content
    assert "args " in listed.content


def test_context_line_uses_this_runs_cost_file(tmp_path: Path):
    assert context_status_line(32879, 1050000) == "Context: 32879 of 1050000 tokens."
    assert context_status_line(None, 1050000) == "Context window: 1050000 tokens."
    middleware = ContextOffloadMiddleware(tmp_path, context_length=1050000)
    task = HumanMessage(content="build", id="human-task")
    first = middleware.before_model({"messages": [task]})
    assert first is not None
    placed = [item for item in first["messages"] if getattr(item, "id", None) != "__remove_all__"]
    assert placed[-1].id == "builder-context"
    assert placed[-1].content == "Context window: 1050000 tokens."

    write_builder_cost_rows(tmp_path, [{"prompt_tokens": 32879, "context_length": 1050000}])
    second = middleware.before_model({"messages": placed})
    assert second is not None
    updated = [item for item in second["messages"] if getattr(item, "id", None) != "__remove_all__"]
    assert updated[-1].content == "Context: 32879 of 1050000 tokens."
    assert middleware.before_model({"messages": updated}) is None

    class Request:
        tool_call = {"name": "list_context", "id": "list-1", "args": {}}
        state = {"messages": updated}

    listed = middleware.wrap_tool_call(Request(), lambda _request: None)
    assert "Last prompt: 32879 tokens. Window: 1050000 tokens." in listed.content


def test_offload_note_stays_in_the_log_and_not_in_memory(tmp_path: Path):
    memory = tmp_path / "memory.json"
    middleware = ContextOffloadMiddleware(tmp_path, memory_file=memory)
    messages = assign_indexes([
        ToolMessage(content="source=Book/V1/0\nbody", name="get_sections", tool_call_id="t1"),
    ])

    class Request:
        tool_call = {
            "name": "offload_context",
            "id": "off-1",
            "args": {"indexes": [1], "note": "ledger already has this"},
        }
        state = {"messages": messages}

    middleware.wrap_tool_call(Request(), lambda _request: None)
    assert not memory.exists()
    log = (tmp_path / "context_offload.jsonl").read_text(encoding="utf-8")
    assert "ledger already has this" in log


def test_injected_memory_is_one_trailing_message(tmp_path: Path):
    from graph_building.run_state import MEMORY_STORE, discard_run_state, replace_store

    memory = tmp_path / "memory.json"
    replace_store(
        tmp_path,
        MEMORY_STORE,
        {"memory": [{"category": "general", "note": "inferior STE is one parent"}]},
    )
    middleware = ContextOffloadMiddleware(tmp_path, memory_file=memory, inject_memory=True)
    task = HumanMessage(content="build the graph", id="human-task")
    first = middleware.before_model({"messages": [task]})
    assert first is not None
    placed = [item for item in first["messages"] if getattr(item, "id", None) != "__remove_all__"]
    assert placed[-1].id == "builder-memory"
    assert "inferior STE is one parent" in placed[-1].content
    assert middleware.before_model({"messages": placed}) is None

    replace_store(tmp_path, MEMORY_STORE, {"memory": []})
    cleared = middleware.before_model({"messages": placed})
    assert cleared is not None
    assert all(getattr(item, "id", None) != "builder-memory" for item in cleared["messages"])

    silent = ContextOffloadMiddleware(tmp_path, memory_file=memory, inject_memory=False)
    replace_store(
        tmp_path,
        MEMORY_STORE,
        {"memory": [{"category": "general", "note": "should stay out"}]},
    )
    assert silent.before_model({"messages": [task]}) is None
    discard_run_state(tmp_path)


def test_memory_tools_render_review_notes_on_the_graph(tmp_path: Path):
    from graph_building.GraphBuilder import GraphBuilder
    from graph_building.graph_saving import load_graphml, save_graphml
    from graph_building.tools import delete_memory_tool, get_memory_tools, render_memory_text, write_memory_tool

    names = [item.name for item in get_memory_tools(tmp_path, include_read=False)]
    assert names == ["write_memory", "delete_memory"]
    full = [item.name for item in get_memory_tools(tmp_path)]
    assert full == ["write_memory", "read_memory", "delete_memory", "get_memory_categories"]

    graph = GraphBuilder()
    path = tmp_path / "memory.json"
    writer = write_memory_tool(path, graph)
    note = "A" * 2500
    assert writer.invoke({"note": note, "category": "review", "mode": "set"}) == "Saved in 'review' (1 note)."
    assert graph.G.graph["review_notes"] == note
    from graph_building.run_state import MEMORY_STORE, discard_run_state, store_payload

    rendered = render_memory_text(store_payload(tmp_path, MEMORY_STORE)["memory"])
    assert note in rendered
    assert "D:\\" not in writer.invoke({"note": "shorter", "category": "review", "mode": "set"})

    graphml = tmp_path / "Graph.graphml"
    save_graphml(graph.G, graphml)
    loaded = load_graphml(graphml)
    assert loaded.graph["review_notes"] == "shorter"

    deleter = delete_memory_tool(path, graph)
    assert deleter.invoke({"category": ""}).startswith("Error")
    assert deleter.invoke({"category": "review"}) == "Deleted 'review'."
    assert "review_notes" not in graph.G.graph
    discard_run_state(tmp_path)
