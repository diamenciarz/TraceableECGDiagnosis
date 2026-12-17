"""Child create_agent spawn helpers. Return briefs, not transcripts."""

from __future__ import annotations

import json
from typing import Any, Sequence

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

from graph_building.agent_middleware import extraction_middleware
from graph_building.corpus import load_latest_sections, scan_corpus
from graph_building.load_agents import AgentLoader
from graph_building.tools import (
    create_checkpoint_tool,
    get_book_tools,
    get_graph_analysis_tools,
    get_graph_building_tools,
    get_memory_tools,
    list_unprocessed_sections_tool,
    locate_quote_lookup_tool,
    preview_quote_tool,
    save_graph_tool,
)
from graph_building.runner import AgentCallbacks
from graph_building.workers import running_subagent

BRIEF_MAX_CHARS = 3500
STRUCTURED_BRIEF_MAX_CHARS = 12000
FINDING_KEYS = ("kind", "name", "source_ids", "claim")
STRUCTURED_FINDING_KEYS = (
    "kind",
    "name",
    "Name",
    "source_ids",
    "claim",
    "formula",
    "datatype",
    "text",
    "description",
    "activation",
    "targets",
    "effect",
    "condition",
    "qualifies",
    "triggered_by",
    "quote",
)


def _last_text(messages: Sequence[Any]) -> str:
    if not messages:
        return ""
    content = getattr(messages[-1], "content", messages[-1])
    if isinstance(content, str):
        return content
    return str(content)


def compact_research_brief(raw: str, max_chars: int = BRIEF_MAX_CHARS) -> str:
    """Keep a work-order JSON: kind, name, source_ids, one-sentence claim."""
    text = (raw or "").strip()
    if not text:
        return ""
    payload: Any = None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                payload = None
    if isinstance(payload, dict):
        findings = []
        for item in payload.get("findings") or []:
            if not isinstance(item, dict):
                continue
            sources = item.get("source_ids") or item.get("sources") or []
            if isinstance(sources, str):
                sources = [sources]
            findings.append(
                {
                    "kind": item.get("kind") or "",
                    "name": item.get("name") or "",
                    "source_ids": list(sources),
                    "claim": str(item.get("claim") or item.get("description") or "")[:240],
                }
            )
        compact = {
            "findings": findings[:40],
            "notes": str(payload.get("notes") or "")[:500],
        }
        dumped = json.dumps(compact, ensure_ascii=False)
        if len(dumped) > max_chars:
            compact["findings"] = compact["findings"][:20]
            dumped = json.dumps(compact, ensure_ascii=False)[:max_chars]
        return dumped
    if len(text) > max_chars:
        return text[:max_chars] + "\n[truncated]"
    return text


def structured_research_brief(raw: str, max_chars: int = STRUCTURED_BRIEF_MAX_CHARS) -> str:
    """Keep schema fields (formula, quote, qualifier payload) without chapter text."""
    text = (raw or "").strip()
    if not text:
        return ""
    payload: Any = None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                payload = None
    if isinstance(payload, dict):
        findings = []
        for item in payload.get("findings") or []:
            if not isinstance(item, dict):
                continue
            sources = item.get("source_ids") or item.get("sources") or []
            if isinstance(sources, str):
                sources = [sources]
            row: dict[str, Any] = {
                "kind": item.get("kind") or "",
                "name": item.get("name") or "",
                "source_ids": list(sources),
                "claim": str(item.get("claim") or item.get("description") or "")[:400],
            }
            for key in STRUCTURED_FINDING_KEYS:
                if key in {"kind", "name", "source_ids", "claim"}:
                    continue
                if item.get(key) not in (None, "", [], {}):
                    row[key] = item.get(key)
            findings.append(row)
        compact = {
            "findings": findings[:60],
            "notes": str(payload.get("notes") or "")[:800],
        }
        if payload.get("candidates"):
            compact["candidates"] = payload.get("candidates")
        dumped = json.dumps(compact, ensure_ascii=False)
        if len(dumped) > max_chars:
            compact["findings"] = compact["findings"][:30]
            dumped = json.dumps(compact, ensure_ascii=False)[:max_chars]
        return dumped
    if len(text) > max_chars:
        return text[:max_chars] + "\n[truncated]"
    return text


def _child_system(role: str, extra: str = "", skills: str = "") -> str:
    version_rule = (
        "current_version (list_files) is the operator-selected edition for this run. "
        "list_versions / get_sections can open other stored editions."
    )
    skill_block = f"\n\n## Skills\n\n{skills}\n" if skills.strip() else ""
    return (
        f"You are a specialized {role} for ECG knowledge-graph extraction.\n"
        "Ground every claim with sources like file_name/version/section_index "
        f"(e.g. Book/V2/12). {version_rule}\n"
        "Graph writes take the span reference returned by quote(section_id, start, end). "
        "Call several independent tools in one turn.\n"
        f"{extra}{skill_block}"
    )


def make_spawn_tools(
    agent_loader: AgentLoader,
    callbacks: AgentCallbacks,
    research_prompt: str,
    graph_prompt: str,
    progress_logger: Any | None = None,
    file_status: dict[str, dict[str, Any]] | None = None,
    *,
    agent_name: str = "V4",
    graph_book_tools: bool = False,
    compact_briefs: bool = False,
    reuse_agents: bool = False,
    search_full_text_limit: int | None = None,
    trigger_tokens: int = 80_000,
    history: Any | None = None,
    wrap_graph_history: bool = False,
    extra_research_tools: list[Any] | None = None,
    extra_graph_tools: list[Any] | None = None,
    structured_briefs: bool = False,
    research_skills: str = "",
    graph_skills: str = "",
    audit_prompt: str = "",
    audit_skills: str = "",
    extra_audit_tools: list[Any] | None = None,
    survey_prompt: str = "",
    survey_skills: str = "",
    extra_survey_tools: list[Any] | None = None,
    research_task_note: str = "",
    graph_task_note: str = "",
) -> list[Any]:
    catalog = scan_corpus()
    book_documents = load_latest_sections(catalog)
    graph_lock = agent_loader.KG_builder._lock
    search_limit = search_full_text_limit if search_full_text_limit is not None else 20

    research_tools = (
        get_book_tools(
            catalog=catalog,
            documents=book_documents,
            file_status=file_status,
            search_full_text_limit=search_limit,
        )
        + get_memory_tools(agent_loader.run_name)
        + [
            list_unprocessed_sections_tool(book_documents, history, file_status),
        ]
    )
    if extra_research_tools:
        research_tools = research_tools + list(extra_research_tools)
    from symptom_detection.ecg_script_sandbox import scripts_enabled

    if wrap_graph_history and history is not None:
        from graph_building.history_wrap import get_history_graph_tools

        graph_core = get_history_graph_tools(
            agent_loader.KG_builder, history, agent_loader.run_path
        )
    else:
        graph_core = get_graph_building_tools(agent_loader.KG_builder)
        if scripts_enabled():
            from graph_building.ecg_script_tools import make_ecg_script_tools

            graph_core = graph_core + make_ecg_script_tools(
                agent_loader.KG_builder, agent_loader.run_path
            )
    graph_tools = (
        graph_core
        + get_memory_tools(agent_loader.run_name)
        + [
            create_checkpoint_tool(callbacks.checkpoint_manager),
            save_graph_tool(agent_loader.KG_builder, agent_loader.run_path),
            preview_quote_tool(agent_loader.KG_builder),
            locate_quote_lookup_tool(catalog),
        ]
    )
    if extra_graph_tools:
        graph_tools = graph_tools + list(extra_graph_tools)
    if graph_book_tools:
        graph_tools = (
            get_book_tools(
                catalog=catalog,
                documents=book_documents,
                file_status=file_status,
                search_full_text_limit=search_limit,
            )
            + graph_tools
        )
    else:
        from graph_building.quote_spans import make_quote_tool

        graph_tools = graph_tools + [make_quote_tool(agent_loader.KG_builder.section_record)]

    research_agent = None
    graph_agent = None

    def _research_agent():
        nonlocal research_agent
        if research_agent is None or not reuse_agents:
            research_agent = create_agent(
                agent_loader.llm,
                research_tools,
                system_prompt=SystemMessage(
                    content=_child_system(
                        "research sub-agent",
                        research_prompt,
                        skills=research_skills,
                    )
                ),
                middleware=extraction_middleware(agent_loader.llm, trigger_tokens=trigger_tokens),
            )
        return research_agent

    def _graph_agent():
        nonlocal graph_agent
        if graph_agent is None or not reuse_agents:
            graph_agent = create_agent(
                agent_loader.llm,
                graph_tools,
                system_prompt=SystemMessage(
                    content=_child_system(
                        "graph-writer sub-agent",
                        graph_prompt,
                        skills=graph_skills,
                    )
                ),
                middleware=extraction_middleware(agent_loader.llm, trigger_tokens=trigger_tokens),
            )
        return graph_agent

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
        focus = source_ids or []
        if compact_briefs:
            brief_rules = (
                "Return JSON with keys findings (list of "
                "{kind, name, source_ids, claim}) and notes. "
                "name is snake_case with underscores. "
                "claim is one sentence. Do NOT include quotes or section text. "
                "The graph writer will get_sections, call quote(section_id, start, end), and pass that span."
            )
        elif structured_briefs:
            brief_rules = (
                "Return JSON with findings and notes. Each finding keeps schema fields: "
                "kind, name (snake_case), source_ids, claim, and when relevant formula, "
                "datatype, text, description, activation, targets, effect, condition, qualifies, triggered_by, quote. "
                "quote is a span reference from quote(section_id, start, end), or a list of them. "
                "Do not paste full chapter bodies."
            )
        else:
            brief_rules = (
                "Return JSON with keys findings (list of "
                "{kind, name, text, description, formula, sources, quote, activation, "
                "targets, effect, condition, qualifies, triggered_by}) and notes. quote is a span reference from "
                "quote(section_id, start, end), or a list of them, covering every section that "
                "affected the finding."
            )
        note = f"\n{research_task_note.strip()}\n" if str(research_task_note or "").strip() else ""
        task = (
            f"{goal}\n\n"
            "Starting source_ids (hints, not a closed assignment): "
            f"{focus or '(choose with list_files / list_sections / find_sections_about / find_sections_mentioning / find_exact_text)'}\n"
            f"{extra_notes}\n"
            f"{note}\n"
            f"{brief_rules} Citations must be file_name/version/section_index."
        )
        with running_subagent(
            agent_loader.run_path,
            role="research",
            label=goal,
        ):
            result = _research_agent().invoke({"messages": [HumanMessage(content=task)]})
        raw = _last_text(result.get("messages", []))
        if compact_briefs:
            return compact_research_brief(raw)
        if structured_briefs:
            return structured_research_brief(raw)
        return raw

    @tool
    def spawn_graph_subagent(goal: str, findings_brief: str) -> str:
        """Integrate a research brief into the shared knowledge graph.

        Sequential: only one graph sub-agent should run at a time.
        """
        _ = graph_lock
        if compact_briefs:
            brief = compact_research_brief(findings_brief)
        elif structured_briefs:
            brief = structured_research_brief(findings_brief)
        else:
            brief = findings_brief
        quote_rules = (
            "For each finding, get_sections the source_ids, call quote(section_id, start, end), "
            "then define_* with that span reference. "
            if graph_book_tools
            else ""
        )
        graph_note = f"{graph_task_note.strip()}\n" if str(graph_task_note or "").strip() else ""
        task = (
            f"{goal}\n\nFindings brief:\n{brief}\n\n"
            f"{graph_note}"
            f"{quote_rules}"
            "Encode the findings into the current diagnosis tree. "
            "You may modify or merge nodes already written. "
            "Pass thoughts and the span reference returned by quote(section_id, start, end). "
            "Do not pass {source_id: substring}. "
            "Writes without a quote span are rejected. Call independent tools in the same turn. "
            "Return a short summary of nodes and edges written."
        )
        with running_subagent(
            agent_loader.run_path,
            role="graph",
            label=goal,
        ):
            result = _graph_agent().invoke({"messages": [HumanMessage(content=task)]})
        return _last_text(result.get("messages", []))

    spawned = [spawn_research_subagent, spawn_graph_subagent]
    if survey_prompt.strip():
        survey_tools = (
            get_book_tools(
                catalog=catalog,
                documents=book_documents,
                file_status=file_status,
                search_full_text_limit=search_limit,
            )
            + get_memory_tools(agent_loader.run_name)
            + list(extra_survey_tools or [])
        )
        survey_agent = None

        def _survey_agent():
            nonlocal survey_agent
            if survey_agent is None or not reuse_agents:
                survey_agent = create_agent(
                    agent_loader.llm,
                    survey_tools,
                    system_prompt=SystemMessage(
                        content=_child_system(
                            "survey sub-agent",
                            survey_prompt,
                            skills=survey_skills,
                        )
                    ),
                    middleware=extraction_middleware(agent_loader.llm, trigger_tokens=trigger_tokens),
                )
            return survey_agent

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
            focus = source_ids or []
            task = (
                f"{goal}\n\n"
                "Optional source_ids (hints, not a batch size): "
                f"{focus or '(choose with list_sections / literature_coverage / find_sections_about / find_sections_mentioning / find_exact_text)'}\n\n"
                "Write conditions with record_concepts. Mark empty spans with "
                "mark_sections_reviewed. Return a short list of labels you recorded."
            )
            with running_subagent(
                agent_loader.run_path,
                role="survey",
                label=goal,
            ):
                result = _survey_agent().invoke({"messages": [HumanMessage(content=task)]})
            return _last_text(result.get("messages", []))

        spawned.insert(0, spawn_survey_subagent)
    if not audit_prompt.strip():
        return spawned

    audit_tools = (
        get_book_tools(
            catalog=catalog,
            documents=book_documents,
            file_status=file_status,
            search_full_text_limit=search_limit,
        )
        + get_memory_tools(agent_loader.run_name)
        + get_graph_analysis_tools(agent_loader.KG_builder)
        + [
            spawn_research_subagent,
            spawn_graph_subagent,
        ]
    )
    if extra_audit_tools:
        audit_tools = audit_tools + list(extra_audit_tools)

    audit_agent = None

    def _audit_agent():
        nonlocal audit_agent
        if audit_agent is None or not reuse_agents:
            audit_agent = create_agent(
                agent_loader.llm,
                audit_tools,
                system_prompt=SystemMessage(
                    content=_child_system(
                        "audit / proof-reader sub-agent",
                        audit_prompt,
                        skills=audit_skills,
                    )
                ),
                middleware=extraction_middleware(agent_loader.llm, trigger_tokens=trigger_tokens),
            )
        return audit_agent

    @tool
    def spawn_audit_subagent(goal: str = "") -> str:
        """Proof-read the graph against quality requirements.

        May spawn research or the graph writer to fix issues, then re-check.
        Always run before final save_graph.
        """
        task = goal.strip() or (
            "Review the current graph. Flag non-ECG formulas that should be Patient or Qualifier, "
            "illegal edges, missing quotes, disconnected literature nodes "
            "(delete or expand those only), merge opportunities, and related diagnoses. "
            "Never delete unused builtin ECG features (STE in aVF, heart_rate, …); "
            "the evaluation engine needs the full feature set. "
            "Spawn research/graph to fix, or add_task. Return JSON "
            "{verdict: pass|warn|fail, flagged_items, actions_taken}."
        )
        with running_subagent(
            agent_loader.run_path,
            role="audit",
            label=goal,
        ):
            result = _audit_agent().invoke({"messages": [HumanMessage(content=task)]})
        return _last_text(result.get("messages", []))

    spawned.append(spawn_audit_subagent)
    return spawned
