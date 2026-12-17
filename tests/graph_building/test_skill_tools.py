"""STA-92: skills bring their tools, cache-safe. No provider calls."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from ecgpipeline.paths import AGENTS_DIR
from graph_building.context_editing import (
    MAX_CACHE_MARKERS,
    STATE_MESSAGE_ID,
    ContextEditingMiddleware,
    clear_old_tool_pairs,
    clear_to_low_mark,
    newest_skill_read_ids,
    opening_cache_host_id,
)
from graph_building.continuation import ARTIFACTS, copy_continuation_artifacts
from graph_building.paths import UNLOCKED_TOOLS_FILENAME
from graph_building.run_state import (
    UNLOCKED_TOOLS_STORE,
    RunState,
    discard_run_state,
    persist_run,
    replace_store,
)
from graph_building.skill_index import (
    gated_tool_names,
    load_skill_catalog,
    load_unlocked_tools,
    model_facing_tools,
    parse_skill_document,
    skill_body,
)
from graph_building.tools import read_skill_tool
from graph_building.checkpointing import CheckpointManager
from graph_building.GraphBuilder import GraphBuilder
from graph_building.runner import _load_agent_module, apply_fork
from graph_building.corpus import SourceCatalog
from run_records.log import read_run_log
from tests.graph_building.test_cache_markers import _apply, _cost
from tests.graph_building.test_context_editing import _call, _tool
from ecgpipeline.llm_resilience import kb_cache_breakpoint, set_kb_cache_breakpoint

V5 = AGENTS_DIR / "V5"


class _Tool:
    def __init__(self, name: str) -> None:
        self.name = name


class _Request:
    def __init__(self, tools: list[_Tool]) -> None:
        self.tools = list(tools)

    def override(self, **kwargs):
        return _Request(kwargs.get("tools", self.tools))


def _names(tools) -> list[str]:
    return [item.name for item in tools]


def _write_skill(folder: Path, slug: str, when: str, tools: list[str], body: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    listed = "\n".join(f"  - {name}" for name in tools)
    folder.joinpath(f"{slug}.md").write_text(
        f"---\nwhen: {when}\ntools:\n{listed}\n---\n\n{body}\n",
        encoding="utf-8",
    )


def _fixture_package(tmp_path: Path) -> Path:
    package = tmp_path / "package_skills"
    _write_skill(
        package,
        "gated_one",
        "When the first gated tools are needed.",
        ["hidden_alpha", "hidden_beta"],
        "# Gated one\n\nUse the first hidden tools.",
    )
    _write_skill(
        package,
        "gated_two",
        "When the second gated tool is needed.",
        ["hidden_gamma"],
        "# Gated two\n\nUse the second hidden tool.",
    )
    _write_skill(
        package,
        "open_skill",
        "When no extra tools are needed.",
        [],
        "# Open\n\nNo tools.",
    )
    return package


def _all_tools() -> list[_Tool]:
    return [
        _Tool("always_on"),
        _Tool("hidden_alpha"),
        _Tool("hidden_beta"),
        _Tool("always_two"),
        _Tool("hidden_gamma"),
    ]


def _middleware(run: Path, package: Path) -> ContextEditingMiddleware:
    return ContextEditingMiddleware(
        run,
        package_skills_dir=package,
        stub_cleared=True,
        keep_pairs=1,
    )


def test_v5_skills_have_when_and_tools_list():
    folder = V5 / "skills"
    catalog = load_skill_catalog(folder)
    assert catalog
    for slug, meta in catalog.items():
        assert meta["when"], slug
        assert "\n" not in meta["when"], slug
        assert isinstance(meta["tools"], list), slug


def test_v5_prefix_skills_strip_front_matter():
    module = _load_agent_module("V5", V5)
    text = module._load_skills(V5, ["application", "node_types"])
    assert not text.lstrip().startswith("---")
    assert "when:" not in text.split("#", 1)[0]
    assert "How this graph is used" in text
    assert "Nodes, trees, and names" in text


def test_parse_and_strip_front_matter():
    raw = (
        "---\n"
        "when: When a fixture skill is needed.\n"
        "tools:\n"
        "  - hidden_alpha\n"
        "  - hidden_beta\n"
        "---\n\n"
        "# Fixture\n\nBody of the skill.\n"
    )
    meta, body = parse_skill_document(raw)
    assert meta["when"] == "When a fixture skill is needed."
    assert meta["tools"] == ["hidden_alpha", "hidden_beta"]
    assert "when:" not in body
    assert "tools:" not in body
    assert body.strip().startswith("# Fixture")
    assert "Body of the skill." in skill_body(raw)


def test_model_facing_list_before_and_after_a_read(tmp_path: Path):
    package = _fixture_package(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    skills = run / "skills"
    skills.mkdir()
    tools = _all_tools()
    middleware = _middleware(run, package)
    before = middleware.model_facing_tools(tools)
    assert _names(before) == ["always_on", "always_two"]

    captured: list[_Request] = []

    def handler(request: _Request) -> _Request:
        captured.append(request)
        return request

    wrapped = middleware.wrap_model_call(_Request(tools), handler)
    assert _names(wrapped.tools) == ["always_on", "always_two"]

    reader = read_skill_tool(skills, package_skills_dir=package, run_path=run)
    body = reader.invoke({"skill_name": "gated_one"})
    assert "Use the first hidden tools." in body
    assert "when:" not in body
    assert "tools:" not in body
    assert not body.lstrip().startswith("---")

    after = middleware.model_facing_tools(tools)
    assert _names(after) == ["always_on", "hidden_alpha", "hidden_beta", "always_two"]
    captured.clear()
    wrapped = middleware.wrap_model_call(_Request(tools), handler)
    assert _names(wrapped.tools) == ["always_on", "hidden_alpha", "hidden_beta", "always_two"]
    assert load_unlocked_tools(run)["skills"] == ["gated_one"]


def test_unlocked_set_survives_reset_and_resumed_thread(tmp_path: Path):
    package = _fixture_package(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    skills = run / "skills"
    skills.mkdir()
    tools = _all_tools()
    middleware = _middleware(run, package)
    read_skill_tool(skills, package_skills_dir=package, run_path=run).invoke(
        {"skill_name": "gated_one"}
    )
    assert _names(middleware.model_facing_tools(tools)) == [
        "always_on",
        "hidden_alpha",
        "hidden_beta",
        "always_two",
    ]
    messages = [
        SystemMessage(content="sys", id="sys"),
        HumanMessage(content="TASK", id="task"),
        AIMessage(
            content="",
            id="ai-a",
            tool_calls=[_call("a", "search")],
        ),
        _tool("a", "search", "old"),
    ]
    reset, _removed, _kept = middleware._reset(messages)
    assert any(isinstance(item, SystemMessage) for item in reset)
    assert _names(middleware.model_facing_tools(tools)) == [
        "always_on",
        "hidden_alpha",
        "hidden_beta",
        "always_two",
    ]

    persist_run(run)
    discard_run_state(run)
    resumed = _middleware(run, package)
    assert _names(resumed.model_facing_tools(tools)) == [
        "always_on",
        "hidden_alpha",
        "hidden_beta",
        "always_two",
    ]
    assert load_unlocked_tools(run)["skills"] == ["gated_one"]
    discard_run_state(run)


def test_tool_order_is_stable_after_unlock(tmp_path: Path):
    package = _fixture_package(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    skills = run / "skills"
    skills.mkdir()
    tools = _all_tools()
    middleware = _middleware(run, package)
    reader = read_skill_tool(skills, package_skills_dir=package, run_path=run)
    reader.invoke({"skill_name": "gated_two"})
    reader.invoke({"skill_name": "gated_one"})
    first = _names(middleware.model_facing_tools(tools))
    second = _names(middleware.model_facing_tools(tools))
    assert first == second
    assert first == [
        "always_on",
        "hidden_alpha",
        "hidden_beta",
        "always_two",
        "hidden_gamma",
    ]
    assert first != sorted(first)


def test_one_prefix_change_per_unlock_and_markers_stay(tmp_path: Path):
    package = _fixture_package(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    skills = run / "skills"
    skills.mkdir()
    tools = _all_tools()
    set_kb_cache_breakpoint(None)
    _cost(run, 1_000)
    middleware = _middleware(run, package)
    original = [
        SystemMessage(content="sys", id="sys"),
        HumanMessage(content="TASK", id="task"),
    ]
    placed = _apply(middleware.before_model({"messages": original}), original)
    opening = opening_cache_host_id(placed)
    first_ids = list(kb_cache_breakpoint())
    assert opening in first_ids
    assert STATE_MESSAGE_ID not in first_ids
    assert len(first_ids) <= MAX_CACHE_MARKERS

    prefixes = [_names(middleware.model_facing_tools(tools))]
    reader = read_skill_tool(skills, package_skills_dir=package, run_path=run)
    reader.invoke({"skill_name": "gated_one"})
    prefixes.append(_names(middleware.model_facing_tools(tools)))
    reader.invoke({"skill_name": "gated_one"})
    prefixes.append(_names(middleware.model_facing_tools(tools)))
    reader.invoke({"skill_name": "gated_two"})
    prefixes.append(_names(middleware.model_facing_tools(tools)))
    assert prefixes[0] != prefixes[1]
    assert prefixes[1] == prefixes[2]
    assert prefixes[2] != prefixes[3]
    assert len({tuple(row) for row in prefixes}) == 3

    placed_again = _apply(middleware.before_model({"messages": placed}), placed)
    later_ids = list(kb_cache_breakpoint())
    assert opening_cache_host_id(placed_again) == opening
    assert later_ids[0] == first_ids[0]
    assert STATE_MESSAGE_ID not in later_ids
    assert len(later_ids) <= MAX_CACHE_MARKERS


def test_newest_skill_read_survives_a_clearing_batch():
    messages = [
        HumanMessage(content="TASK", id="task"),
        AIMessage(
            content="",
            id="ai-old",
            tool_calls=[_call("rs-old", "read_skill", {"skill_name": "gated_one"})],
        ),
        _tool("rs-old", "read_skill", "# Gated one\n\nfirst read"),
        AIMessage(
            content="",
            id="ai-new",
            tool_calls=[_call("rs-new", "read_skill", {"skill_name": "gated_one"})],
        ),
        _tool("rs-new", "read_skill", "# Gated one\n\nnewest read"),
        AIMessage(
            content="",
            id="ai-two",
            tool_calls=[_call("rs-two", "read_skill", {"skill_name": "gated_two"})],
        ),
        _tool("rs-two", "read_skill", "# Gated two\n\nother skill"),
        AIMessage(content="", id="ai-s1", tool_calls=[_call("s1", "search")]),
        _tool("s1", "search", "old search " * 40),
        AIMessage(content="", id="ai-s2", tool_calls=[_call("s2", "search")]),
        _tool("s2", "search", "new search"),
    ]
    assert newest_skill_read_ids(messages) == {"rs-new", "rs-two"}
    kept, removed = clear_old_tool_pairs(messages, keep_pairs=1, stub=True)
    assert "rs-old" in removed
    assert "rs-new" not in removed
    assert "rs-two" not in removed
    old = next(item for item in kept if isinstance(item, ToolMessage) and item.tool_call_id == "rs-old")
    newest = next(item for item in kept if isinstance(item, ToolMessage) and item.tool_call_id == "rs-new")
    assert str(old.content).startswith("Cleared")
    assert "newest read" in str(newest.content)

    batch, batch_removed, _cut = clear_to_low_mark(
        messages,
        prompt_tokens=80,
        low_tokens=0,
        keep_pairs=1,
        stub=True,
    )
    assert "rs-old" in batch_removed
    assert "rs-new" not in batch_removed
    assert "rs-two" not in batch_removed
    newest_batch = next(
        item for item in batch if isinstance(item, ToolMessage) and item.tool_call_id == "rs-new"
    )
    assert "newest read" in str(newest_batch.content)


def test_out_of_view_registered_tool_still_runs(tmp_path: Path):
    package = _fixture_package(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    middleware = _middleware(run, package)
    tools = _all_tools()
    assert "hidden_alpha" not in _names(middleware.model_facing_tools(tools))
    seen: list[str] = []

    class Req:
        tool_call = {"name": "hidden_alpha", "id": "c1", "args": {}}
        state = {"messages": []}

    def handler(request):
        seen.append(request.tool_call["name"])
        return "ran hidden"

    result = middleware.wrap_tool_call(Req(), handler)
    assert result == "ran hidden"
    assert seen == ["hidden_alpha"]


def test_skill_loaded_event_includes_skill_turn_and_call_id(tmp_path: Path):
    import graph_building.progress as progress_mod
    from graph_building.progress import RunProgressLogger

    package = _fixture_package(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    skills = run / "skills"
    skills.mkdir()
    logger = RunProgressLogger(run, print_to_stdout=False)
    logger.begin_turn()
    token = progress_mod._CURRENT_TOOL_CALL.set("call-skill-1")
    try:
        body = read_skill_tool(skills, package_skills_dir=package, run_path=run).invoke(
            {"skill_name": "gated_one"}
        )
    finally:
        progress_mod._CURRENT_TOOL_CALL.reset(token)
    assert "Use the first hidden tools." in body
    rows = [row for row in read_run_log(run) if row.get("event") == "skill_loaded"]
    assert len(rows) == 1
    assert rows[0]["skill"] == "gated_one"
    assert rows[0]["turn"] == 0
    assert rows[0]["call_id"] == "call-skill-1"


def test_fork_and_continuation_copy_unlocked_tools(tmp_path: Path):
    parent = tmp_path / "runs" / "parent"
    parent.mkdir(parents=True)
    graph = GraphBuilder()
    state = RunState.load(parent)
    state.attach_graph(graph)
    replace_store(
        parent,
        UNLOCKED_TOOLS_STORE,
        {"skills": ["gated_one"], "tools": ["hidden_alpha", "hidden_beta"]},
    )
    persist_run(parent, label="seed")
    discard_run_state(parent)
    assert str(UNLOCKED_TOOLS_FILENAME) in set(ARTIFACTS.values())
    copied = tmp_path / "copied"
    copy_continuation_artifacts(parent, copied, skip=("messages.json",), status="forked")
    assert not (copied / UNLOCKED_TOOLS_FILENAME).exists()
    assert load_unlocked_tools(copied)["skills"] == ["gated_one"]
    discard_run_state(copied)

    child = tmp_path / "runs" / "child"
    child.mkdir()
    child_graph = GraphBuilder()
    checkpoints = CheckpointManager(
        run_path=child,
        kg_builder=child_graph,
        memory_file=child / "memory.json",
        agent_name="V5",
    )
    apply_fork(
        child_graph,
        checkpoints,
        "parent",
        child,
        catalog=SourceCatalog(documents_root=tmp_path, files=[]),
        runs_dir=tmp_path / "runs",
    )
    assert load_unlocked_tools(child)["skills"] == ["gated_one"]
    discard_run_state(child)


def test_model_facing_helpers_keep_registration_order():
    tools = _all_tools()
    gated = {"hidden_alpha", "hidden_beta", "hidden_gamma"}
    visible = model_facing_tools(tools, gated=gated, unlocked={"hidden_beta"})
    assert _names(visible) == ["always_on", "hidden_beta", "always_two"]


def test_gated_names_come_from_front_matter_not_hard_coded(tmp_path: Path):
    package = _fixture_package(tmp_path)
    catalog = load_skill_catalog(package)
    assert gated_tool_names(catalog) == {"hidden_alpha", "hidden_beta", "hidden_gamma"}
    assert "define_ecg_script" not in gated_tool_names(catalog)
    assert "revise_ecg_script" not in gated_tool_names(catalog)
    assert "write_ecg_script" not in gated_tool_names(catalog)
