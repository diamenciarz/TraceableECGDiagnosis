"""Tool names and descriptions as mounted on an kb-builder package.

Used by Agent Instructions. Instantiates the same factory functions as run.py
with a throwaway graph so the overlay text matches what the model sees.
"""

from __future__ import annotations

import inspect
import re
import tempfile
from pathlib import Path
from typing import Any

from langchain.tools import tool

from graph_building.GraphBuilder import GraphBuilder
from graph_building.checkpointing import CheckpointManager
from graph_building.context_offload import ContextOffloadMiddleware
from graph_building.global_rules import get_global_rule_tools
from graph_building.quote_spans import lookup_from_documents
from graph_building.section_ledger import get_ledger_tools
from graph_building.corpus import SourceCatalog
from graph_building.history_wrap import get_history_graph_tools
from graph_building.node_history import NodeHistoryLog
from graph_building.tasks import get_task_tools
from graph_building.tool_schema import (
    V5_ECG_SCRIPT_TOOLS,
    V5_IN_VIEW_TOOLS,
    V5_REVISE_GRAPH_TOOLS,
    apply_v5_tool_contracts,
)
from graph_building.tools import (
    concept_ledger_tools,
    create_checkpoint_tool,
    get_book_tools,
    get_graph_analysis_tools,
    get_memory_tools,
    get_skill_tools,
    list_unprocessed_sections_tool,
    locate_quote_lookup_tool,
    preview_quote_tool,
    report_progress_tool,
    save_graph_tool,
    show_subtree_tool,
    feedback_tool,
)

_V5_LEAD_GROUPS: list[tuple[str, str, frozenset[str]]] = [
    ("in_view", "In view", V5_IN_VIEW_TOOLS),
    ("revise_graph", "Behind revise_graph", V5_REVISE_GRAPH_TOOLS),
    ("ecg_scripts", "Behind ecg_scripts", V5_ECG_SCRIPT_TOOLS),
]

_GROUPS: list[tuple[str, str, frozenset[str]]] = [
    (
        "literature",
        "Literature",
        frozenset(
            {
                "list_files",
                "list_versions",
                "list_sections",
                "get_sections",
                "find_sections",
                "find_sections_about",
                "find_sections_mentioning",
                "find_exact_text",
                "list_unprocessed_sections",
                "get_document_overview",
            }
        ),
    ),
    (
        "grounding",
        "Grounding",
        frozenset(
            {
                "preview_quote",
                "locate_quote",
                "locate_quote_tool",
                "quote",
            }
        ),
    ),
    (
        "graph_write",
        "Graph write",
        frozenset(
            {
                "propose_tree",
                "view_draft",
                "remove_from_draft",
                "discard_draft",
                "define_ecg_node",
                "define_ecg_script",
                "revise_ecg_script",
                "write_ecg_script",
                "define_patient_node",
                "define_rule_node",
                "define_diagnosis_node",
                "define_qualifier_node",
                "link_qualifier",
                "trigger_qualifier",
                "add_or_update_edge",
                "modify_ecg_node",
                "modify_patient_node",
                "modify_rule_node",
                "modify_diagnosis_node",
                "modify_qualifier_node",
                "merge_nodes",
                "delete_node",
                "resolve_conflict",
                "split_node",
                "add_citation",
                "refine_criterion",
                "supersede_edition",
                "apply_global_rule",
                "link_cross_reference",
            }
        ),
    ),
    (
        "graph_inspect",
        "Graph inspect",
        frozenset(
            {
                "list_nodes",
                "list_formulas",
                "list_disconnected_nodes",
                "show_subtree",
                "get_node_details",
                "get_edge_details",
                "get_graph_summary",
                "get_all_ecg_nodes",
                "query_node_names",
                "read_history",
                "describe_ecg_features",
                "validate_graph",
            }
        ),
    ),
    (
        "concept_list",
        "Concept list",
        frozenset(
            {
                "concept_list",
                "literature_coverage",
                "record_concepts",
                "revise_concept",
                "mark_sections_reviewed",
            }
        ),
    ),
    (
        "memory",
        "Memory",
        frozenset(
            {
                "write_memory",
                "read_memory",
                "delete_memory",
                "get_memory_categories",
            }
        ),
    ),
    (
        "global_rules",
        "Global rules",
        frozenset({"record_global_rule", "list_global_rules"}),
    ),
    (
        "tasks",
        "Tasks",
        frozenset({"list_tasks", "add_task", "update_task", "complete_task"}),
    ),
    (
        "skill_tools",
        "Skill tools",
        frozenset({"read_skill", "list_skills", "create_skill"}),
    ),
    (
        "context",
        "Context",
        frozenset({"list_context", "offload_context"}),
    ),
    (
        "ledger",
        "Section ledger",
        frozenset(
            {
                "read_ledger",
                "start_section",
                "record_answers",
                "record_conflict",
                "finish_sections",
                "fail_sections",
                "revisit_section",
                "write_handoff",
            }
        ),
    ),
    (
        "dispatch",
        "Dispatch",
        frozenset({"ask_sections", "decide_finding", "read_findings"}),
    ),
    (
        "findings",
        "Findings",
        frozenset({"submit_finding", "finalize"}),
    ),
    (
        "finding_check",
        "Finding check",
        frozenset({"check_finding_quotes"}),
    ),
    (
        "team",
        "Team",
        frozenset(
            {
                "spawn_survey_subagent",
                "spawn_research_subagent",
                "spawn_graph_subagent",
                "spawn_audit_subagent",
            }
        ),
    ),
    (
        "run",
        "Run",
        frozenset({"create_checkpoint", "save_graph", "report_progress", "load_graph", "feedback"}),
    ),
]


def _spawn_tools() -> list[Any]:
    """Spawn-tool stubs kept so a future multi-agent package can be catalogued. V2 does not mount them."""

    @tool
    def spawn_survey_subagent(
        goal: str,
        source_ids: list[str] | None = None,
    ) -> str:
        """Read literature and write every condition you find into the concept ledger.

        goal says which part of the corpus is still thin. source_ids are optional
        hints. Choose how many sections to open. Record each condition, and mark
        spans that teach none.
        """
        return ""

    @tool
    def spawn_research_subagent(
        goal: str,
        source_ids: list[str] | None = None,
        extra_notes: str = "",
    ) -> str:
        """Investigate literature and return a structured findings work-order.

        source_ids (file_name/version/section_index) are starting hints and may
        span many files. The child may search the rest of the enabled corpus.
        """
        return ""

    @tool
    def spawn_graph_subagent(goal: str, findings_brief: str) -> str:
        """Integrate a research brief into the shared knowledge graph.

        Sequential: only one graph sub-agent should run at a time.
        """
        return ""

    @tool
    def spawn_audit_subagent(goal: str = "") -> str:
        """Proof-read the graph against quality requirements.

        May spawn research or the graph writer to fix issues, then re-check.
        Always run before final save_graph.
        """
        return ""

    return [
        spawn_survey_subagent,
        spawn_research_subagent,
        spawn_graph_subagent,
        spawn_audit_subagent,
    ]


def _type_label(spec: Any) -> str:
    if not isinstance(spec, dict):
        return "any"
    if "type" in spec:
        value = spec["type"]
        if isinstance(value, list):
            return " | ".join(str(item) for item in value)
        return str(value)
    if "anyOf" in spec:
        parts = [_type_label(item) if isinstance(item, dict) else str(item) for item in spec["anyOf"]]
        return " | ".join(parts)
    if "items" in spec:
        return f"array[{_type_label(spec['items'])}]"
    return "any"


_PARAM_LINE = re.compile(r"^([A-Za-z_][\w]*)\s*:\s+\S")


def _format_tool_description(text: str) -> str:
    """Dedent a tool docstring and turn `name: …` rows into a markdown list."""
    cleaned = inspect.cleandoc(text).strip()
    if not cleaned:
        return ""
    lines: list[str] = []
    for raw in cleaned.splitlines():
        line = raw.rstrip()
        if not line.strip():
            lines.append("")
            continue
        stripped = line.strip()
        if _PARAM_LINE.match(stripped):
            name, _, rest = stripped.partition(":")
            lines.append(f"- **{name.strip()}**: {rest.strip()}")
        else:
            lines.append(stripped)
    return "\n".join(lines).strip()


def format_tool_text(item: Any) -> str:
    """Plain text the model is given: description plus argument list."""
    description = _format_tool_description(str(getattr(item, "description", None) or ""))
    lines = [description] if description else []
    properties: dict[str, Any] = {}
    required: list[str] = []
    schema_model = getattr(item, "args_schema", None)
    if isinstance(schema_model, dict):
        properties = dict(schema_model.get("properties") or {})
        required = [str(name) for name in (schema_model.get("required") or [])]
    elif schema_model is not None and hasattr(schema_model, "model_json_schema"):
        payload = schema_model.model_json_schema()
        properties = dict(payload.get("properties") or {})
        required = [str(name) for name in (payload.get("required") or [])]
    elif isinstance(getattr(item, "args", None), dict):
        properties = dict(item.args)
    skip = {"args", "kwargs"}
    fields = [(name, spec) for name, spec in properties.items() if name not in skip]
    if fields:
        if lines:
            lines.append("")
        lines.append("### Arguments")
        for name, spec in fields:
            info = spec if isinstance(spec, dict) else {}
            req = "required" if name in required else "optional"
            line = f"- **{name}** (`{_type_label(info)}`, {req})"
            note = _format_tool_description(str(info.get("description") or ""))
            if note:
                line += f": {note}"
            lines.append(line)
    return "\n".join(lines).strip() or "(no description)"


def _group_id(name: str, groups: list[tuple[str, str, frozenset[str]]]) -> str:
    for group_id, _title, names in groups:
        if name in names:
            return group_id
    if name.startswith("spawn_"):
        return "team"
    if name.startswith("define_"):
        return "graph_write"
    return "other"


def _group_tools(
    tools: list[Any],
    groups: list[tuple[str, str, frozenset[str]]] | None = None,
    *,
    skill_for: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    groups = groups if groups is not None else _GROUPS
    seen: set[str] = set()
    buckets: dict[str, list[dict[str, str]]] = {group_id: [] for group_id, _title, _names in groups}
    buckets["other"] = []
    mapping = skill_for or {}
    for item in tools:
        name = str(getattr(item, "name", "") or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        row: dict[str, str] = {
            "id": name,
            "title": name,
            "content": format_tool_text(item),
        }
        skill = mapping.get(name)
        if skill:
            row["skill"] = skill
        buckets[_group_id(name, groups)].append(row)
    grouped: list[dict[str, Any]] = []
    for group_id, title, _names in groups:
        rows = buckets.get(group_id) or []
        if rows:
            grouped.append({"id": group_id, "title": title, "tools": rows})
    if buckets["other"]:
        grouped.append({"id": "other", "title": "Other", "tools": buckets["other"]})
    return grouped


def _is_single_agent(agent_path: Path) -> bool:
    source = (agent_path / "run.py").read_text(encoding="utf-8")
    return "spawn" not in source.lower()


def _collect_tools(agent_path: Path, tmp: Path) -> list[Any]:
    kg = GraphBuilder()
    kg.set_formula_policy("v11")
    kg.set_persist_quotes(False)
    history = NodeHistoryLog(tmp, agent_name=agent_path.name)
    catalog = SourceCatalog(documents_root=tmp, files=[])
    documents: list[Any] = []
    checkpoints = CheckpointManager(
        run_path=tmp,
        kg_builder=kg,
        memory_file=tmp / "memory.json",
        skills_dir=tmp / "skills",
        agent_name=agent_path.name,
    )
    skills_dir = agent_path / "skills"
    single = _is_single_agent(agent_path)
    source = (agent_path / "run.py").read_text(encoding="utf-8")
    if "ask_sections" in source:
        from graph_building.runner import _load_agent_module

        module = _load_agent_module(agent_path.name, agent_path)
        return module.build_tools(
            kg=kg,
            history=history,
            run_path=tmp,
            run_name=tmp,
            catalog=catalog,
            documents=documents,
            file_status=None,
            checkpoint_manager=checkpoints,
            prefix_skills=[],
        )
    include_read = "include_read=False" not in source
    include_lookups = "include_lookups=False" not in source
    analysis = get_graph_analysis_tools(kg, include_lookups=include_lookups)
    if not include_lookups:
        analysis.append(show_subtree_tool(kg))
    tools: list[Any] = (
        get_book_tools(
            catalog=catalog,
            documents=documents,
            search_full_text_limit=0,
        )
        + [
            preview_quote_tool(kg),
            locate_quote_lookup_tool(catalog),
        ]
        + get_history_graph_tools(kg, history, tmp)
        + analysis
        + concept_ledger_tools(tmp, documents, None, write=True)
        + get_memory_tools(tmp, include_read=include_read)
        + get_task_tools(tmp, with_assignees=not single)
        + get_skill_tools(tmp, package_skills_dir=skills_dir if skills_dir.is_dir() else None)
        + [
            save_graph_tool(kg, tmp),
            create_checkpoint_tool(checkpoints),
        ]
    )
    if "ContextEditingMiddleware" in source:
        lookup = lookup_from_documents(documents)
        tools = (
            tools
            + get_ledger_tools(tmp)
            + get_global_rule_tools(tmp, lookup)
            + [feedback_tool()]
        )
    elif single:
        offload = ContextOffloadMiddleware(tmp, memory_file=tmp / "memory.json")
        tools = tools + list(offload.tools) + [feedback_tool()]
    else:
        tools = (
            tools
            + [list_unprocessed_sections_tool(documents, history, None)]
            + _spawn_tools()
            + [report_progress_tool(tmp)]
        )
    return tools


def _worker_tools() -> list[Any]:
    from graph_building.lead_worker import make_worker_tools

    return make_worker_tools(
        lookup=lambda _section_id: None,
        section_ids=set(),
        questions=["What diagnostic criterion does this section state?"],
        holder={},
    )


def make_judge_tools() -> list[Any]:
    """Catalog/docs tool surface for the finding-check judge.

    Production calls ``check_finding_quotes()`` directly; this is the schema
    the model-facing docs and tests use.
    """

    @tool
    def check_finding_quotes(
        claim: str,
        quotes: list[str],
        existing_nodes: list | None = None,
    ) -> str:
        """Judge whether quotes support one claim."""
        del existing_nodes
        return ""

    tools = [check_finding_quotes]
    apply_v5_tool_contracts(tools)
    return tools


def _judge_tools() -> list[Any]:
    return make_judge_tools()


def _audit_worker_catalog_tools() -> list[Any]:
    """The same factories the audit worker mounts, with an empty review job."""
    from graph_building.audit_worker import audit_worker_tools

    return audit_worker_tools()


def catalog_for_agent(agent_path: Path) -> list[dict[str, Any]]:
    """Tool docs as Tools/<Agent>/<Category>/<Tool> for Agent Instructions."""
    agent_path = Path(agent_path)
    from graph_building.skill_index import gated_tool_skills, load_skill_catalog

    skills_dir = agent_path / "skills"
    skill_for = gated_tool_skills(load_skill_catalog(skills_dir if skills_dir.is_dir() else None))
    with tempfile.TemporaryDirectory(prefix="builder_tool_catalog_") as raw:
        collected = _collect_tools(agent_path, Path(raw))
    source = (agent_path / "run.py").read_text(encoding="utf-8")
    lead_groups = list(_V5_LEAD_GROUPS if "ask_sections" in source else _GROUPS)
    if "review_inferences" in source:
        from graph_building.tool_schema import V8_AUDIT_TOOLS, V8_CONTEXT_TOOLS

        lead_groups.append(("audit", "Audit", V8_AUDIT_TOOLS))
        lead_groups.append(("context", "Context", V8_CONTEXT_TOOLS))
    lead = _group_tools(collected, groups=lead_groups, skill_for=skill_for)
    agents = [{"id": "lead", "title": "Lead", "groups": lead}]
    if "ask_sections" in source:
        agents.append({"id": "worker", "title": "Worker", "groups": _group_tools(_worker_tools())})
        agents.append({"id": "judge", "title": "Judge", "groups": _group_tools(_judge_tools())})
    if "review_inferences" in source:
        agents.append(
            {
                "id": "audit_worker",
                "title": "Audit worker",
                "groups": _group_tools(_audit_worker_catalog_tools()),
            }
        )
    return agents
