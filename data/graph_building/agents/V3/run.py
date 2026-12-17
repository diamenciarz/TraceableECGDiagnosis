"""One agent reads literature and writes the graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import SystemMessage

from agent_harness.prompt_loader import load_prompt as _load_prompt, load_skills as _load_skills
from symptom_detection.ecg_script_sandbox import with_scripts_notice
from app.ui_preferences import PREFERENCES_PATH
from graph_building.context_offload import ContextOffloadMiddleware
from graph_building.corpus import compact_corpus_summary, load_latest_sections, scan_corpus
from graph_building.history_wrap import get_history_graph_tools
from graph_building.load_agents import AgentLoader
from graph_building.node_history import NodeHistoryLog
from graph_building.paths import OPERATOR_PROMPT_FILENAME
from graph_building.progress import RunProgressLogger
from graph_building.runner import AgentCallbacks, fork_instructions
from graph_building.streaming import run_agent_streaming
from graph_building.thread_state import load_messages
from graph_building.tasks import get_task_tools
from graph_building.tools import (
    concept_ledger_tools,
    create_checkpoint_tool,
    get_book_tools,
    get_graph_analysis_tools,
    get_memory_tools,
    get_skill_tools,
    locate_quote_lookup_tool,
    preview_quote_tool,
    save_graph_tool,
    feedback_tool,
)

PREFIX_SKILLS = (
    "application",
    "pipeline",
    "grounding",
    "node_types",
    "diagnosis_trees",
    "tree",
    "diagnosis_names",
    "qualifiers",
)


def _operator_prompt(run_path: Path) -> str:
    path = Path(run_path) / OPERATOR_PROMPT_FILENAME
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return ""
    return f"## Operator instructions\n\n{text}\n"


def run(
    agent_loader: AgentLoader,
    documents: list[dict[str, Any]],
    config: dict[str, Any],
    callbacks: AgentCallbacks,
    progress_logger: RunProgressLogger | None = None,
) -> dict[str, Any]:
    agent_path = Path(__file__).parent
    agent_loader.KG_builder.set_formula_policy("v11")
    agent_loader.KG_builder.set_persist_quotes(False)
    history = NodeHistoryLog(agent_loader.run_path, agent_name="V3")
    file_status = config.get("file_status")
    catalog = scan_corpus()
    book_documents = load_latest_sections(catalog)
    task_tools = get_task_tools(agent_loader.run_name, with_assignees=False)
    analysis_tools = get_graph_analysis_tools(agent_loader.KG_builder)
    ledger_write = concept_ledger_tools(
        agent_loader.run_path, book_documents, file_status, write=True
    )
    offload = ContextOffloadMiddleware(
        agent_loader.run_path,
        memory_file=agent_loader.run_path / "memory.json",
        inject_memory=True,
        context_length=config.get("context_length"),
        on_model_turn=callbacks.checkpoint_manager.begin_model_turn,
        context_cap_path=PREFERENCES_PATH,
    )

    tools = (
        get_book_tools(
            catalog=catalog,
            documents=book_documents,
            file_status=file_status,
            search_full_text_limit=0,
        )
        + get_history_graph_tools(agent_loader.KG_builder, history, agent_loader.run_path)
        + analysis_tools
        + [
            preview_quote_tool(agent_loader.KG_builder),
            locate_quote_lookup_tool(catalog),
        ]
        + ledger_write
        + get_memory_tools(
            agent_loader.run_name,
            include_read=False,
            graph=agent_loader.KG_builder,
        )
        + task_tools
        + get_skill_tools(agent_loader.run_name, package_skills_dir=agent_path / "skills")
        + [
            save_graph_tool(agent_loader.KG_builder, agent_loader.run_path),
            create_checkpoint_tool(callbacks.checkpoint_manager),
            feedback_tool(),
        ]
    )

    static_prefix = with_scripts_notice(
        f"{_load_prompt(agent_path, 'main_agent')}\n\n"
        f"## Built-in skills\n\n{_load_skills(agent_path, PREFIX_SKILLS)}\n\n"
        f"## Configuration instructions\n\n"
        f"Checkpointing:\n{config.get('checkpointing_instructions', '')}\n\n"
        f"Auditing:\n{config.get('audit_instructions', '')}\n"
    )
    human_task = (
        f"{fork_instructions(config, single_agent=True)}\n"
        f"{_operator_prompt(agent_loader.run_path)}"
        "Account for the selected editions, encode a graph that matches what is true, "
        "audit with read_skill('audit_quality'), then save_graph. "
        "Call feedback once with capabilities, repeatability, and context. "
        "current_version is the operator-selected edition; other editions are readable. "
        "Use the task list. Memory is already in the prompt. The context line is "
        "capacity, not a target. Keep a section you still need to quote. Offload a "
        "result the current task no longer needs once the ledger, the graph, or a "
        "task holds that work. write_memory(category=\"review\") is optional, for a "
        "note the reasoning agent should see.\n\n"
        f"Corpus:\n{compact_corpus_summary(catalog, book_documents, file_status)}\n"
    )

    agent = create_agent(
        agent_loader.llm,
        tools,
        system_prompt=SystemMessage(content=static_prefix),
        middleware=[offload],
    )

    thread = load_messages(agent_loader.run_path) if config.get("resume_thread") else None
    streamed = run_agent_streaming(
        agent,
        human_task,
        progress_logger,
        run_path=agent_loader.run_path,
        messages=thread,
    )

    return {
        "output": streamed.get("output", ""),
        "messages": streamed.get("messages", []),
        "summary": "Extraction completed.",
    }
