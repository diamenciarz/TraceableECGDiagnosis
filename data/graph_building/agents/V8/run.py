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
from graph_building.section_ledger import heading_only_folds, open_section_ids, seed_ledger
from graph_building.history_wrap import get_history_graph_tools
from graph_building.control import RunStopped, stop_mode
from graph_building.lead_worker import (
    WORKER_SYSTEM,
    ask_sections_limit,
    lead_dispatch_tools,
    related_node_briefings_full,
    wrap_graph_writes,
)
from graph_building.tool_args import ToolArgsArchive
from graph_building.tool_descriptions import AUDIT_HINTS, READ_TOOL_ARGS, rewrite_cite_description
from graph_building.audit_worker import review_inferences as _review_inferences
from graph_building.finding_pointers import point_in_context_findings
from graph_building.kb_checks import (
    AUDIT_STORE,
    audit_status_payload,
    collect_check_rows,
    open_tasks_note,
    remember_listed_rows,
    resolve_flags as _resolve_flags,
    save_with_gate,
    split_dismissed,
)
from graph_building.run_state import RunState
from graph_building.tool_schema import V8_LEAD_TOOLS, builder_tool_contract_spec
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
    show_subtree_tool,
)
from langchain.tools import tool

_LEAD_BOOK_TOOLS = (
    "list_files",
    "list_sections",
    "find_sections",
)


def allowed_section_ids(documents: Sequence[Any]) -> list[str]:
    """Citation ids of the sections this run may read, in corpus order."""
    return list(lookup_from_documents(list(documents)).section_ids)


def prepare_ledger(run_path: Path, documents: Sequence[Any]) -> None:
    """Every allowed section gets a ledger entry, so a section nobody started shows as pending."""
    seed_ledger(run_path, allowed_section_ids(documents), folds=heading_only_folds(list(documents)))


def open_sections(run_path: Path) -> list[str]:
    """Allowed sections with no terminal ledger state. The runner refuses to complete with any."""
    documents = load_latest_sections(scan_corpus())
    return open_section_ids(run_path, allowed_section_ids(documents))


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


# Tools whose identical repeated result becomes a one-line pointer (agent_harness.duplicate_results).
_POINTER_TOOLS = ("list_sections", "read_findings", "read_skill")


def _context_editing(config: dict[str, Any]) -> dict[str, Any]:
    return {
        **builder_context_kwargs(config),
        "pointer_tools": _POINTER_TOOLS,
        # B4: read_findings answers a finding already in the conversation with a pointer row.
        "result_hooks": (point_in_context_findings,),
    }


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
            tool_contract_version="V8",
        )
        + get_skill_tools(
            run_name,
            package_skills_dir=Path(__file__).parent / "skills",
            prefix_skills=prefix_skills,
        )
        + [
            _v8_save_graph_tool(kg, run_path, _save_gate_limit()),
            _v8_validate_graph_tool(kg, run_path),
            _audit_hints_tool(kg, run_path),
            _read_tool_args_tool(run_path),
            _resolve_flags_tool(kg, run_path),
            _review_inferences_tool(
                kg,
                run_path,
                lookup,
                documents,
                catalog,
                worker_runner=worker_runner,
                worker_pool=worker_pool,
                model=model,
                system_prompt=_load_prompt(Path(__file__).parent, "audit_worker"),
            ),
            _v8_feedback_tool(run_path, allowed_section_ids(documents)),
        ]
    )
    tools = [item for item in tools if str(getattr(item, "name", "") or "") in V8_LEAD_TOOLS]
    # The shared list still contains validate_graph. Keep the V8 wrapper.
    seen: set[str] = set()
    unique: list[Any] = []
    for item in reversed(tools):
        name = str(getattr(item, "name", "") or "")
        if name in seen:
            continue
        seen.add(name)
        unique.append(item)
    tools = list(reversed(unique))
    ToolContract.apply(tools, builder_tool_contract_spec(agent_version="V8"))
    return tools


def build_editing(
    run_path: Path,
    *,
    graph: Any,
    documents: list[dict[str, Any]],
    file_status: dict[str, dict[str, Any]] | None,
    config: dict[str, Any],
    agent_path: Path,
    prefix_skills: Sequence[str],
) -> ContextEditingMiddleware:
    """The lead's context middleware. The run and the tests build it here."""
    return ContextEditingMiddleware(
        run_path,
        handoff=builder_handoff_policy(run_path),
        state_panel=BuilderStatePanel(
            run_path,
            graph=graph,
            documents=documents,
            file_status=file_status,
            memory_file=run_path / "memory.json",
            context_length=config.get("context_length"),
            context_cap_path=PREFERENCES_PATH,
            package_skills_dir=agent_path / "skills",
            prefix_skills=prefix_skills,
        ),
        committed_writes=BuilderCommittedWrites(run_path),
        closed_work=builder_closed_work(run_path),
        context_length=config.get("context_length"),
        **_context_editing(config),
    )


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
    agent_loader.KG_builder.set_patient_datatypes(patient_datatypes_from_config(config, "V8"))
    agent_loader.KG_builder.set_kb_checks(list(config.get("kb_checks") or []))
    RunState.for_run(agent_loader.run_path).enable_store(AUDIT_STORE)
    history = NodeHistoryLog(agent_loader.run_path, agent_name=agent_path.name)
    file_status = config.get("file_status")
    catalog = scan_corpus()
    book_documents = load_latest_sections(catalog)
    prepare_ledger(agent_loader.run_path, book_documents)
    prefix = prefix_skill_names(config)
    on_demand = on_demand_skill_names(config)
    editing = build_editing(
        agent_loader.run_path,
        graph=agent_loader.KG_builder,
        documents=book_documents,
        file_status=file_status,
        config=config,
        agent_path=agent_path,
        prefix_skills=prefix,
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
        raise RuntimeError("This builder requires worker_pool in config.yaml")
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


def _v8_feedback_tool(run_path: Path, section_ids: Sequence[str]):
    inner = feedback_tool()

    @tool("feedback", description=inner.description)
    def feedback(capabilities: str, repeatability: str, context: str) -> str:
        """Record three notes after this run. Refused while an allowed section has no terminal state."""
        still_open = open_section_ids(run_path, section_ids)
        if still_open:
            shown = ", ".join(still_open[:20])
            return (
                f"Error: {len(still_open)} sections have no terminal state: {shown}"
                f"{'...' if len(still_open) > 20 else ''}. Close each one: ask_sections then "
                "finish_sections with a digest, or fail_sections with a reason (it accepts a pending section)."
            )
        return inner.invoke(
            {"capabilities": capabilities, "repeatability": repeatability, "context": context}
        )

    return feedback


def _save_gate_limit() -> int:
    import yaml

    loaded = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text(encoding="utf-8"))
    try:
        return int((loaded or {}).get("save_gate_refusals") or 2)
    except (TypeError, ValueError):
        return 2


def _v8_save_graph_tool(kg: Any, run_path: Path, limit: int):
    @tool
    def save_graph() -> str:
        """Save the graph. Open tracked flags are refused until the configured limit.

        Run `validate_graph`, then record an outcome for every listed flag in one `resolve_flags` call.
        Example: {}
        """
        return save_with_gate(kg, run_path, limit=limit)

    return save_graph


def _v8_validate_graph_tool(kg: Any, run_path: Path):
    @tool
    def validate_graph(show_dismissed: bool = False) -> str:
        """List hygiene and audit flags. Hints stay on audit_hints.

        A flag you recorded as false_flag or overruled stays hidden until something its check reads changes; hidden_dismissed counts them.
        Run `validate_graph`, then record an outcome for every listed flag in one `resolve_flags` call.
        Example: {}
        """
        remember_listed_rows(kg, run_path)
        rows, _hints = collect_check_rows(kg, run_path)
        tasks = open_tasks_note(run_path)
        if not rows:
            return "OK: no hygiene flags." + tasks
        import json

        listed, dismissed = split_dismissed(kg, run_path, rows)
        shown = rows if show_dismissed else listed
        hidden = {str(row.get("flag_id") or ""): row for row in dismissed}
        flags = [hidden.get(str(row.get("flag_id") or ""), row) for row in shown]
        payload: dict[str, Any] = {"flag_count": len(flags), "flags": flags, "hidden_dismissed": len(dismissed)}
        if tasks:
            from graph_building.tasks import open_task_lines

            payload["open_tasks"] = open_task_lines(run_path)
        return json.dumps(payload, ensure_ascii=False)

    return validate_graph


HINT_PAGE = 100
HINT_ORDER = ("no_quote_spans", "criteria_windows")


def hint_page(hints: list[dict[str, Any]], offset: int) -> dict[str, Any]:
    """One page of hints, most actionable first. Nothing is dropped across pages."""
    rank = {check: index for index, check in enumerate(HINT_ORDER)}
    ordered = sorted(hints, key=lambda row: rank.get(str(row.get("check") or ""), len(rank)))
    page = ordered[offset : offset + HINT_PAGE]
    by_check: dict[str, int] = {}
    for row in ordered:
        check = str(row.get("check") or "")
        by_check[check] = by_check.get(check, 0) + 1
    after = ordered[offset + len(page) :]
    remaining: dict[str, int] = {}
    for row in after:
        check = str(row.get("check") or "")
        remaining[check] = remaining.get(check, 0) + 1
    payload: dict[str, Any] = {
        "hints": page,
        "total": len(ordered),
        "offset": offset,
        "count": len(page),
        "by_check": by_check,
        "remaining_by_check": remaining,
        "next_offset": offset + len(page) if after else None,
    }
    if after:
        payload["next"] = f"Call audit_hints with offset={offset + len(page)} for the next page."
    return payload


def _audit_hints_tool(kg: Any, run_path: Path):
    @tool("audit_hints", description=AUDIT_HINTS + '\nExample: {"offset": 0}')
    def audit_hints(offset: int = 0) -> str:
        """List hint-only notes, one page of 100 at a time. Hints never block save_graph. Hints are ordered most actionable first: no_quote_spans, then criteria_windows. `total`, `by_check` and `remaining_by_check` count the whole list, so you can see what later pages hold. Call audit_hints with offset=next_offset for the next page; later pages are never dropped and can be read at any time.

        Example: {"offset": 0}
        """
        import json

        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            return "Error: offset must be a whole number, 0 or more."
        _rows, hints = collect_check_rows(kg, run_path)
        return json.dumps(hint_page(hints, offset), ensure_ascii=False)

    return audit_hints


def _read_tool_args_tool(run_path: Path):
    archive = ToolArgsArchive(run_path)

    @tool("read_tool_args", description=READ_TOOL_ARGS + '\nExample: {"call_id": "call_ab12cd34"}')
    def read_tool_args(call_id: str) -> str:
        """Return the full arguments of an earlier tool call, exactly as sent.

        Example: {"call_id": "call_ab12cd34"}
        """
        wanted = str(call_id or "").strip()
        stored = archive.read(wanted)
        if stored is None:
            return (
                f"Error: no stored arguments for call_id {wanted!r}. Arguments are stored "
                "only after they are cut from your context; a call whose arguments you can "
                "still read in your context has none stored, and an id that was never "
                "shortened or never existed is refused too."
            )
        return stored

    return read_tool_args


def _resolve_flags_tool(kg: Any, run_path: Path):
    @tool
    def resolve_flags(items: list) -> str:
        """Record an outcome for every listed flag in one call.

        Each item is {flag_id, outcome, reason}. outcome is fixed, rewritten, false_flag, or overruled.
        formula_grouping and inferred_branch_stale accept only fixed or rewritten.
        overruled is only for inference_review. An empty reason is refused.
        quoted_branch_not_encoded also accepts task_added (an open add_task names the node).
        condition_without_tree also accepts not_a_diagnosis. For those two checks, false_flag and
        not_a_diagnosis need a reason that repeats at least 20 characters of a quote the node cites.
        Run `validate_graph`, then record an outcome for every listed flag in one `resolve_flags` call.
        Example: {"items": [{"flag_id": "fl-0000000000", "outcome": "false_flag", "reason": "The number is the cited cut-off."}]}
        """
        import json

        parsed = items
        if isinstance(items, str):
            parsed = json.loads(items)
        if not isinstance(parsed, list):
            return "Error: items must be a list."
        result = _resolve_flags(kg, run_path, parsed)
        return json.dumps(result, ensure_ascii=False)

    return resolve_flags


def _review_inferences_tool(
    kg: Any,
    run_path: Path,
    lookup: Any,
    documents: list[dict[str, Any]],
    catalog: Any,
    *,
    worker_runner: Any,
    worker_pool: Any,
    model: Any,
    system_prompt: str,
):
    @tool
    def review_inferences(rule_ids: Any = "all") -> str:
        """Ask an audit worker to review inferred branches that have no verdict.

        rule_ids is "all" or a list of Rule ids.
        Example: {"rule_ids": "all"}
        """
        chosen: Any = rule_ids
        if isinstance(rule_ids, str) and rule_ids.strip() not in {"", "all"}:
            import json

            try:
                chosen = json.loads(rule_ids)
            except json.JSONDecodeError:
                chosen = [rule_ids.strip()]
        return _review_inferences(
            kg,
            run_path,
            lookup=lookup,
            documents=documents,
            catalog=catalog,
            rule_ids=chosen,
            worker_runner=worker_runner,
            worker_pool=worker_pool,
            model=model,
            system_prompt=system_prompt,
        )

    return review_inferences


def reset_fork_audit(run_path: Path) -> None:
    """A V8 fork starts the refusal counter again. Continue does not call this."""
    from graph_building.kb_checks import reset_audit_gate

    reset_audit_gate(run_path)


def audit_summary(run_path: Path, *, terminal: str = "completed", progress_logger: Any = None) -> dict[str, Any]:
    """Best-effort audit counts for the run manifest. The runner merges this into extra."""
    state = RunState.for_run(run_path)
    graph = state.graph
    if graph is None:
        return {
            "status": "failed" if terminal == "failed" else "stopped" if terminal == "stopped" else "complete",
            "open_by_check": {},
            "open_count": 0,
            "refusals": 0,
        }
    summary = audit_status_payload(graph, run_path, terminal=terminal)
    if progress_logger is not None:
        progress_logger.on_audit_summary(int(summary["open_count"]), dict(summary["open_by_check"]))
    return summary
