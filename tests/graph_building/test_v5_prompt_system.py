"""STA-93: V5 prompt system — mounted tool names, when: lines, skill index."""

from __future__ import annotations

import json
import re
from pathlib import Path

import jsonschema
import yaml
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ecgpipeline.paths import AGENTS_DIR
from graph_building.context_editing import RESET_CONTINUATION_LINE, ContextEditingMiddleware
from graph_building.runner import _load_agent_module
from graph_building.skill_index import (
    fill_skill_index,
    format_skill_index,
    load_skill_catalog,
    parse_skill_document,
)
from graph_building.tool_schema import (
    TOOL_SPECS,
    V5_LEAD_TOOLS,
    extract_examples,
)
from tests.graph_building.test_context_editing import _call, _tool

V5 = AGENTS_DIR / "V5"
_FOLDED = (
    "pipeline.md",
    "grounding.md",
    "diagnosis_trees.md",
    "diagnosis_names.md",
    "tree.md",
)
_WORKER_TOOLS = frozenset({"submit_finding", "finalize"})
_STALE = frozenset(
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
        "repair_tree",
        "get_sections",
        "quote",
        "list_unprocessed_sections",
        "record_concepts",
        "read_memory",
        "read_playbook",
        "complete_task",
        "read_section",
        "define_ecg_node",
        "define_patient_node",
        "define_rule_node",
        "define_diagnosis_node",
        "define_qualifier_node",
        "modify_ecg_node",
        "modify_patient_node",
        "modify_rule_node",
        "modify_diagnosis_node",
        "modify_qualifier_node",
        "offload_context",
        "list_context",
    }
)
_KNOWN_TOOLS = set(TOOL_SPECS) | V5_LEAD_TOOLS | _WORKER_TOOLS | _STALE
_MOUNTED = V5_LEAD_TOOLS | _WORKER_TOOLS
_NEVER_RE = re.compile(r"\bNever\b")


def _mentioned_tools(text: str) -> set[str]:
    found: set[str] = set()
    for name in _KNOWN_TOOLS:
        escaped = re.escape(name)
        if "_" in name:
            if re.search(rf"\b{escaped}\b", text):
                found.add(name)
            continue
        if re.search(rf"`{escaped}`", text) or re.search(rf"\b{escaped}\s*\(", text):
            found.add(name)
    return found


def _package_texts() -> dict[Path, str]:
    files: dict[Path, str] = {}
    for folder in (V5 / "prompts", V5 / "skills"):
        for path in sorted(folder.iterdir()):
            if path.suffix in {".txt", ".md"} and path.is_file():
                files[path] = path.read_text(encoding="utf-8")
    for name in ("config.yaml", "README.md"):
        path = V5 / name
        if path.is_file():
            files[path] = path.read_text(encoding="utf-8")
    return files


def test_folded_skill_files_are_gone_and_default_build_exists():
    skills = V5 / "skills"
    for name in _FOLDED:
        assert not (skills / name).exists(), name
    assert (skills / "default_build.md").is_file()
    config = yaml.safe_load((V5 / "config.yaml").read_text(encoding="utf-8"))
    assert config["prefix_skills"] == ["application", "node_types", "qualifiers"]
    assert config["on_demand_skills"] == [
        "default_build",
        "audit_quality",
        "revise_graph",
        "ecg_scripts",
    ]


def test_every_v5_skill_has_when_front_matter():
    folder = V5 / "skills"
    paths = sorted(folder.glob("*.md"))
    assert paths
    for path in paths:
        meta, body = parse_skill_document(path.read_text(encoding="utf-8"))
        assert meta["when"], path.name
        assert "\n" not in meta["when"], path.name
        assert not body.lstrip().startswith("---"), path.name


def test_every_tool_name_in_v5_prompts_and_skills_is_mounted():
    stray: list[str] = []
    never_lines: list[str] = []
    for path, text in _package_texts().items():
        mentioned = _mentioned_tools(text)
        extra = sorted(mentioned - _MOUNTED)
        if extra:
            stray.append(f"{path.relative_to(V5)}: {extra}")
        for index, line in enumerate(text.splitlines(), start=1):
            if _NEVER_RE.search(line):
                never_lines.append(f"{path.relative_to(V5)}:{index}: {line.strip()}")
    assert stray == []
    assert never_lines == []


def test_skill_json_examples_validate_against_mounted_tools():
    invalid: list[str] = []
    missing: list[str] = []
    for path in sorted((V5 / "skills").glob("*.md")):
        examples = extract_examples(path.read_text(encoding="utf-8"))
        if path.stem in {"revise_graph", "ecg_scripts"}:
            assert examples, path.name
        for index, example in enumerate(examples):
            matched = False
            for name in sorted(_MOUNTED):
                spec = TOOL_SPECS.get(name)
                if spec is None:
                    continue
                try:
                    jsonschema.validate(instance=example, schema=spec["schema"])
                except jsonschema.ValidationError:
                    continue
                matched = True
                break
            if not matched:
                invalid.append(f"{path.name}[{index}]: {json.dumps(example, ensure_ascii=False)}")
                missing.append(path.name)
    assert invalid == []


def test_skill_index_is_generated_from_when_lines():
    catalog = load_skill_catalog(V5 / "skills")
    config = yaml.safe_load((V5 / "config.yaml").read_text(encoding="utf-8"))
    index = format_skill_index(
        catalog,
        prefix_skills=config["prefix_skills"],
        on_demand_skills=config["on_demand_skills"],
    )
    for slug, meta in catalog.items():
        assert f"- {slug} — {meta['when']}" in index
    assert "already in this prompt" in index
    assert "read_skill(\"default_build\")" not in index
    assert "default_build" in index
    assert "brings write_ecg_script" in index
    assert "brings resolve_conflict" in index
    prompt = (V5 / "prompts" / "main_agent.txt").read_text(encoding="utf-8")
    assert "{skill_index}" in prompt
    filled = fill_skill_index(prompt, index)
    assert "{skill_index}" not in filled
    assert "default_build" in filled
    assert "read_skill(\"default_build\")" in prompt


def test_main_agent_states_job_default_goal_and_stores():
    text = (V5 / "prompts" / "main_agent.txt").read_text(encoding="utf-8")
    assert "Default: build the diagnostic knowledge graph" in text
    assert "default_build" in text
    assert "operator instructions" in text.lower() or "operator" in text
    for store in (
        "graph",
        "draft",
        "ledger",
        "findings",
        "tasks",
        "memory",
        "handoff",
        "global_rules",
        "skills",
    ):
        assert f"- {store} " in text or f"- {store} —" in text, store


def test_human_task_does_not_repeat_main_agent():
    source = (V5 / "run.py").read_text(encoding="utf-8")
    assert "There is no get_sections" not in source
    assert "Memory is already in the prompt" not in source
    assert "The playbook is already in the prompt" not in source
    assert "Never fail a section" not in source
    module = _load_agent_module("V5", V5)
    assert "default_build" in module.on_demand_skill_names(
        yaml.safe_load((V5 / "config.yaml").read_text(encoding="utf-8"))
    )


def test_reset_adds_continuation_line_once(tmp_path: Path):
    middleware = ContextEditingMiddleware(tmp_path, keep_pairs=1)
    messages = [
        SystemMessage(content="sys", id="sys"),
        HumanMessage(content="TASK-SENTINEL", id="task"),
        AIMessage(content="", id="ai-a", tool_calls=[_call("a", "search")]),
        _tool("a", "search", "old"),
    ]
    reset, _removed, _kept = middleware._reset(messages)
    task = next(item for item in reset if getattr(item, "id", None) == "task")
    assert str(task.content) == "TASK-SENTINEL\n\n" + RESET_CONTINUATION_LINE
    again, _removed, _kept = middleware._reset(reset)
    task_again = next(item for item in again if getattr(item, "id", None) == "task")
    assert str(task_again.content).count(RESET_CONTINUATION_LINE) == 1
