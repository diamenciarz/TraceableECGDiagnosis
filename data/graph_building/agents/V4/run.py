"""One agent reads literature and writes the graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from langchain.agents import create_agent
from langchain_core.messages import SystemMessage

from agent_harness.prompt_loader import load_prompt as _load_prompt, load_skills as _load_skills
from symptom_detection.ecg_script_sandbox import with_scripts_notice
from app.ui_preferences import PREFERENCES_PATH
from graph_building.context_editing import (
    DEFAULT_CLEAR_HIGH_TOKENS,
    DEFAULT_CLEAR_LOW_TOKENS,
    DEFAULT_KEEP_PAIRS,
    ContextEditingMiddleware,
)
from graph_building.corpus import compact_corpus_summary, load_latest_sections, scan_corpus
from graph_building.history_wrap import get_history_graph_tools
from graph_building.load_agents import AgentLoader
from graph_building.node_history import NodeHistoryLog
from graph_building.global_rules import get_global_rule_tools
from graph_building.paths import OPERATOR_PROMPT_FILENAME
from graph_building.progress import RunProgressLogger
from graph_building.quote_spans import lookup_from_documents
from graph_building.runner import AgentCallbacks, fork_instructions
from graph_building.section_ledger import get_ledger_tools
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
    show_subtree_tool,
    feedback_tool,
)


def prefix_skill_names(config: dict[str, Any]) -> list[str]:
    """Names injected into the system prompt. config.yaml is the list."""
    raw = config.get("prefix_skills") or []
    if not isinstance(raw, list):
        return []
    names: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text:
            names.append(text)
    return names


def _operator_prompt(run_path: Path) -> str:
    path = Path(run_path) / OPERATOR_PROMPT_FILENAME
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return ""
    return f"## Operator instructions\n\n{text}\n"


def _context_editing(config: dict[str, Any]) -> dict[str, Any]:
    raw = config.get("context_editing")
    if not isinstance(raw, dict):
        raw = {}
    kwargs: dict[str, Any] = {
        "clear_high_tokens": int(raw.get("clear_high_tokens") or DEFAULT_CLEAR_HIGH_TOKENS),
        "clear_low_tokens": int(raw.get("clear_low_tokens") or DEFAULT_CLEAR_LOW_TOKENS),
        "keep_pairs": DEFAULT_KEEP_PAIRS if raw.get("keep_pairs") is None else int(raw["keep_pairs"]),
    }
    exclude = raw.get("exclude_tools")
    if isinstance(exclude, list):
        kwargs["exclude_tools"] = exclude
    return kwargs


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
) -> list[Any]:
    """Tools mounted for one run. Lookup names appear once."""
    analysis_tools = get_graph_analysis_tools(kg, include_lookups=False)
    analysis_tools.append(show_subtree_tool(kg))
    lookup = lookup_from_documents(documents)
    return (
        get_book_tools(
            catalog=catalog,
            documents=documents,
            file_status=file_status,
            search_full_text_limit=0,
        )
        + get_history_graph_tools(kg, history, run_path)
        + analysis_tools
        + [
            preview_quote_tool(kg),
            locate_quote_lookup_tool(catalog),
        ]
        + concept_ledger_tools(run_path, documents, file_status, write=True)
        + get_memory_tools(run_name, include_read=False, graph=kg)
        + get_global_rule_tools(run_path, lookup)
        + get_task_tools(run_name, with_assignees=False)
        + get_ledger_tools(run_path, lookup=lookup)
        + get_skill_tools(
            run_name,
            package_skills_dir=Path(__file__).parent / "skills",
            prefix_skills=prefix_skills,
        )
        + [
            save_graph_tool(kg, run_path),
            create_checkpoint_tool(checkpoint_manager),
            feedback_tool(),
        ]
    )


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
    history = NodeHistoryLog(agent_loader.run_path, agent_name="V4")
    file_status = config.get("file_status")
    catalog = scan_corpus()
    book_documents = load_latest_sections(catalog)
    prefix = prefix_skill_names(config)
    editing = ContextEditingMiddleware(
        agent_loader.run_path,
        memory_file=agent_loader.run_path / "memory.json",
        inject_memory=True,
        context_length=config.get("context_length"),
        on_model_turn=callbacks.checkpoint_manager.begin_model_turn,
        stub_stored=False,
        inject_status=True,
        graph=agent_loader.KG_builder,
        documents=book_documents,
        file_status=file_status,
        context_cap_path=PREFERENCES_PATH,
        **_context_editing(config),
    )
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
    )

    static_prefix = with_scripts_notice(
        f"{_load_prompt(agent_path, 'main_agent')}\n\n"
        f"## Built-in skills\n\n{_load_skills(agent_path, prefix)}\n\n"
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
        "Use the task list. Memory is already in the prompt.\n\n"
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
    )

    return {
        "output": streamed.get("output", ""),
        "messages": streamed.get("messages", []),
        "summary": "Extraction completed.",
    }
