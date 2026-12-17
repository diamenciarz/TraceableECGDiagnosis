"""One lead dispatches short-lived section workers and writes the graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from langchain.agents import create_agent
from langchain_core.messages import SystemMessage

from agent_harness.errors import WorkerErrorPolicy, raise_if_model_unreachable
from agent_harness.prompt_cache import configure_prompt_cache
from agent_harness.worker_pool import WorkerPool
from agent_harness.prompt_loader import load_prompt as _load_prompt, load_skills as _load_skills
from symptom_detection.ecg_script_sandbox import with_scripts_notice
from agent_harness.context import ContextEditingMiddleware
from agent_harness.tool_contracts import ToolContract
from app.ui_preferences import PREFERENCES_PATH
from graph_building.v7_context import (
    BuilderCommittedWrites,
    BuilderStatePanel,
    builder_closed_work,
    builder_context_kwargs,
    builder_handoff_policy,
)
from graph_building.corpus import compact_corpus_summary, load_latest_sections, scan_corpus
from graph_building.history_wrap import get_history_graph_tools
from graph_building.control import RunStopped, stop_mode
from graph_building.lead_worker import (
    WORKER_SYSTEM,
    ask_sections_limit,
    lead_dispatch_tools,
    related_node_briefings_full,
    wrap_graph_writes,
)
from graph_building.tool_descriptions import rewrite_cite_description
from graph_building.tool_schema import V7_LEAD_TOOLS, builder_tool_contract_spec
from kb.patient_datatypes import patient_datatypes_from_config
from graph_building.load_agents import AgentLoader
from graph_building.node_history import NodeHistoryLog
from graph_building.global_rules import get_global_rule_tools
from graph_building.paths import OPERATOR_PROMPT_FILENAME
from graph_building.progress import RunProgressLogger
from graph_building.quote_spans import lookup_from_documents
from graph_building.runner import AgentCallbacks, fork_instructions
from graph_building.streaming import run_agent_streaming
from graph_building.thread_state import load_messages
from graph_building.tasks import get_task_tools
from graph_building.skill_index import (
    fill_skill_index,
    format_skill_index,
    load_skill_catalog,
)
from graph_building.tools import (
    feedback_tool,
    get_book_tools,
    get_graph_analysis_tools,
    get_memory_tools,
    get_skill_tools,
    save_graph_tool,
    show_subtree_tool,
)

_LEAD_BOOK_TOOLS = (
    "list_files",
    "list_sections",
    "find_sections",
)


def _skill_names(config: dict[str, Any], key: str) -> list[str]:
    raw = config.get(key) or []
    if not isinstance(raw, list):
        return []
    names: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text:
            names.append(text)
    return names


def prefix_skill_names(config: dict[str, Any]) -> list[str]:
    """Names injected into the system prompt. config.yaml is the list."""
    return _skill_names(config, "prefix_skills")


def on_demand_skill_names(config: dict[str, Any]) -> list[str]:
    """Names loaded with read_skill. config.yaml is the list."""
    return _skill_names(config, "on_demand_skills")


def _operator_prompt(run_path: Path) -> str:
    path = Path(run_path) / OPERATOR_PROMPT_FILENAME
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return ""
    return f"## Operator instructions\n\n{text}\n"


def _context_editing(config: dict[str, Any]) -> dict[str, Any]:
    return builder_context_kwargs(config)


def _lead_book_tools(
    catalog: Any,
    documents: list[dict[str, Any]],
    file_status: dict[str, dict[str, Any]] | None,
) -> list[Any]:
    """Listing and search only. The lead does not read section text."""
    allowed = set(_LEAD_BOOK_TOOLS)
    tools = [
        item
        for item in get_book_tools(
            catalog=catalog,
            documents=documents,
            file_status=file_status,
            search_full_text_limit=0,
        )
        if item.name in allowed
    ]
    for item in tools:
        description = rewrite_cite_description(str(getattr(item, "description", "") or ""))
        if description:
            item.description = description
    return tools


def build_tools(
    *,
    kg: Any,
    history: NodeHistoryLog,
    run_path: Path,
    run_name: Path,
    catalog: Any,
    documents: list[dict[str, Any]],
    file_status: dict[str, dict[str, Any]] | None,
    checkpoint_manager: Any,
    prefix_skills: Sequence[str],
    worker_runner: Any = None,
    model: Any = None,
    max_ask_sections: int | None = None,
    system_prompt: str = "",
    full_related_node_briefings: bool = False,
    worker_error_policy: WorkerErrorPolicy | None = None,
    worker_pool: WorkerPool | None = None,
) -> list[Any]:
    """Tools mounted for the lead. Section text stays with the workers."""
    analysis_tools = get_graph_analysis_tools(kg, include_lookups=False)
    analysis_tools.append(show_subtree_tool(kg))
    lookup = lookup_from_documents(documents)
    worker_prompt = system_prompt.strip() or _load_prompt(Path(__file__).parent, "worker") or WORKER_SYSTEM
    section_cap = ask_sections_limit({"max_ask_sections": max_ask_sections})
    writes = get_history_graph_tools(kg, history, run_path, include_typed_writes=False)
    writes = writes + get_global_rule_tools(run_path, lookup)
    tools = (
        _lead_book_tools(catalog, documents, file_status)
        + wrap_graph_writes(writes, run_path, graph=kg, history=history)
        + analysis_tools
        + get_memory_tools(run_name, include_read=False, graph=kg)
        + get_task_tools(run_name, with_assignees=False, include_complete=False)
        + lead_dispatch_tools(
            run_path,
            lookup,
            graph=kg,
            worker_runner=worker_runner,
            model=model,
            max_ask_sections=section_cap,
            system_prompt=worker_prompt,
            full_related_node_briefings=full_related_node_briefings,
            worker_error_policy=worker_error_policy,
            worker_pool=worker_pool,
        )
        + get_skill_tools(
            run_name,
            package_skills_dir=Path(__file__).parent / "skills",
            prefix_skills=prefix_skills,
        )
        + [
            save_graph_tool(kg, run_path),
            feedback_tool(),
        ]
    )
    tools = [item for item in tools if str(getattr(item, "name", "") or "") in V7_LEAD_TOOLS]
    ToolContract.apply(tools, builder_tool_contract_spec(agent_version="V7"))
    return tools


def run(
    agent_loader: AgentLoader,
    documents: list[dict[str, Any]],
    config: dict[str, Any],
    callbacks: AgentCallbacks,
    progress_logger: RunProgressLogger | None = None,
) -> dict[str, Any]:
    agent_path = Path(__file__).parent
    session_id = (
        agent_loader.run_name.name
        if hasattr(agent_loader.run_name, "name")
        else str(agent_loader.run_name)
    )
    configure_prompt_cache(agent_loader.llm, session_id, isolate=True)
    agent_loader.KG_builder.set_formula_policy("v11")
    agent_loader.KG_builder.set_persist_quotes(False)
    agent_loader.KG_builder.set_patient_datatypes(patient_datatypes_from_config(config, "V7"))
    history = NodeHistoryLog(agent_loader.run_path, agent_name=agent_path.name)
    file_status = config.get("file_status")
    catalog = scan_corpus()
    book_documents = load_latest_sections(catalog)
    prefix = prefix_skill_names(config)
    on_demand = on_demand_skill_names(config)
    editing = ContextEditingMiddleware(
        agent_loader.run_path,
        handoff=builder_handoff_policy(agent_loader.run_path),
        state_panel=BuilderStatePanel(
            agent_loader.run_path,
            graph=agent_loader.KG_builder,
            documents=book_documents,
            file_status=file_status,
            memory_file=agent_loader.run_path / "memory.json",
            context_length=config.get("context_length"),
            context_cap_path=PREFERENCES_PATH,
            package_skills_dir=agent_path / "skills",
            prefix_skills=prefix,
        ),
        committed_writes=BuilderCommittedWrites(agent_loader.run_path),
        closed_work=builder_closed_work(agent_loader.run_path),
        context_length=config.get("context_length"),
        **_context_editing(config),
    )
    policy = WorkerErrorPolicy.from_config(config)
    if policy is not None:
        policy.bind(agent_loader.llm)
    pool = WorkerPool.from_config(
        config,
        error_policy=policy,
        stop_check=lambda: stop_mode(agent_loader.run_path) == "immediate",
    )
    if pool is None:
        raise RuntimeError("Builder V7 requires worker_pool in config.yaml")
    pool.bind(agent_loader.llm)
    try:
        tools = build_tools(
            kg=agent_loader.KG_builder,
            history=history,
            run_path=agent_loader.run_path,
            run_name=agent_loader.run_name,
            catalog=catalog,
            documents=book_documents,
            file_status=file_status,
            checkpoint_manager=callbacks.checkpoint_manager,
            prefix_skills=prefix,
            model=agent_loader.llm,
            max_ask_sections=ask_sections_limit(config),
            system_prompt=_load_prompt(agent_path, "worker"),
            full_related_node_briefings=related_node_briefings_full(config),
            worker_error_policy=policy,
            worker_pool=pool,
        )

        skill_index = format_skill_index(
            load_skill_catalog(agent_path / "skills"),
            prefix_skills=prefix,
            on_demand_skills=on_demand,
        )
        main_prompt = fill_skill_index(_load_prompt(agent_path, "main_agent"), skill_index)
        static_prefix = with_scripts_notice(
            f"{main_prompt}\n\n"
            f"## Built-in skills\n\n{_load_skills(agent_path, prefix)}\n\n"
            f"## Configuration instructions\n\n"
            f"Auditing:\n{config.get('audit_instructions', '')}\n"
        )
        operator = _operator_prompt(agent_loader.run_path)
        goal_note = (
            "These operator instructions are the goal for this run; they replace the default goal.\n"
            if operator
            else ""
        )
        human_task = (
            f"{fork_instructions(config, single_agent=True, get_sections=False)}\n"
            f"{goal_note}"
            f"{operator}"
            f"Corpus:\n{compact_corpus_summary(catalog, book_documents, file_status)}\n"
        )

        agent = create_agent(
            agent_loader.llm,
            tools,
            system_prompt=SystemMessage(content=static_prefix),
            middleware=[editing],
        )

        thread = load_messages(agent_loader.run_path) if config.get("resume_thread") else None
        streamed = run_agent_streaming(
            agent,
            human_task,
            progress_logger,
            run_path=agent_loader.run_path,
            messages=thread,
            checkpoint_stop_at_turn=True,
            raise_if_abort=(
                (lambda: raise_if_model_unreachable(agent_loader.run_path))
                if policy is not None
                else None
            ),
        )
        if streamed.get("stopped"):
            raise RunStopped("Stopped at end of turn.")

        return {
            "output": streamed.get("output", ""),
            "messages": streamed.get("messages", []),
            "summary": "Extraction completed.",
        }
    finally:
        pool.shutdown(wait=True)
