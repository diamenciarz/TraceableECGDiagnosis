"""Lead-agent turn loop for diagnosis reasoning V5 (STA-120 / R9)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage

from ecgpipeline import step_records
from langchain_core.tools import tool

from agent_harness.context_clear import assemble_cache_markers
from agent_harness.errors import (
    MODEL_UNREACHABLE_FILENAME,
    WorkerErrorPolicy,
    load_model_unreachable_notice,
    model_unreachable_path,
    raise_if_model_unreachable,
    write_model_unreachable_notice,
)
from agent_harness.prompt_cache import enable_worker_tail_cache, prompt_cache_isolated
from agent_harness.prompt_loader import load_prompt, load_skills
from ecgpipeline.paths import repo_relative
from graph_building.cost import RunCostCallback, resolve_context_length
from graph_building.skill_index import fill_skill_index, format_skill_index, load_skill_catalog
from graph_building.streaming import run_agent_streaming
from graph_building.workers import is_subagent_row
from agent_harness.context import ContextEditingMiddleware as HarnessContextEditingMiddleware
from reasoning.context_editing import REASONING_TASK_ID, ReasoningContextEditingMiddleware
from reasoning.progress import ReasoningProgressLogger
from reasoning.decide import make_decide_tool
from reasoning.read_tools import make_read_tools
from reasoning.report_tools import make_report_tools
from reasoning.run_state import ReasoningRunState

REASONING_AGENTS_ROOT = Path(__file__).resolve().parents[2] / "data" / "reasoning_agents"
REASONING_SYSTEM_ID = "reasoning-system"
TURN_LOOP_PACKAGES = frozenset({"V8"})
DEFAULT_MAX_PARALLEL_WORKERS = 4


@dataclass
class TurnLoopResult:
    turns: int = 0
    model_calls: int = 0
    stopped_reason: str = ""
    messages: list[Any] = field(default_factory=list)


def package_dir(agent_name: str = "V8") -> Path:
    return REASONING_AGENTS_ROOT / agent_name


def is_turn_loop_package(agent_name: str) -> bool:
    """True for the V8 ReasoningRunState package. ``rules_only`` is not."""
    name = str(agent_name or "").strip()
    if name in TURN_LOOP_PACKAGES:
        return True
    return bool(name) and name != "rules_only" and name.startswith("V") and name[1:].isdigit()


def config_flag(config: Mapping[str, Any] | None, name: str) -> bool:
    if not isinstance(config, dict):
        return False
    return bool(config.get(name))


def reasoning_parallel_workers(config: Mapping[str, Any] | None) -> int | None:
    """Wave concurrency cap. ``None`` means unbounded (V5)."""
    if not isinstance(config, dict) or "max_parallel_workers" not in config:
        return None
    raw = config.get("max_parallel_workers")
    try:
        number = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_MAX_PARALLEL_WORKERS
    return max(1, number)


def load_package_config(agent_name: str = "V8") -> dict[str, Any]:
    path = package_dir(agent_name) / "config.yaml"
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _start_error_reason(message: str) -> str | None:
    """Map unusable-case start errors. Other start_error values stay on V5's loop."""
    text = str(message or "")
    if text.startswith("EmptyCandidates"):
        return "empty_candidates"
    if text.startswith("GraphNotFound"):
        return "graph_not_found"
    return None


def build_system_prompt(
    agent_path: Path,
    config: Mapping[str, Any],
) -> str:
    prefix = list(config.get("prefix_skills") or [])
    on_demand = list(config.get("on_demand_skills") or [])
    catalog = load_skill_catalog(agent_path / "skills")
    skill_index = format_skill_index(
        catalog,
        prefix_skills=prefix,
        on_demand_skills=on_demand,
    )
    system = fill_skill_index(load_prompt(agent_path, "system_prompt"), skill_index)
    skills = load_skills(agent_path, prefix)
    if skills.strip():
        system = f"{system.rstrip()}\n\n## Built-in skills\n\n{skills}\n"
    return system.strip()


def fill_human_task(
    template: str,
    *,
    recording_id: str,
    graph: str,
    slot_range: str,
    operator_goal: str = "",
    changes_since_last_run: str = "",
) -> str:
    text = str(template or "")
    text = text.replace("{{recording_id}}", recording_id)
    text = text.replace("{{graph}}", graph)
    text = text.replace("{{slot_range}}", slot_range)
    if operator_goal.strip():
        text = text.replace("{{#operator_goal}}", "").replace("{{/operator_goal}}", "")
        text = text.replace("{{operator_goal}}", operator_goal.strip())
    else:
        text = _strip_mustache_block(text, "operator_goal")
    if changes_since_last_run.strip():
        text = text.replace("{{#changes_since_last_run}}", "").replace("{{/changes_since_last_run}}", "")
        text = text.replace("{{changes_since_last_run}}", changes_since_last_run.strip())
    else:
        text = _strip_mustache_block(text, "changes_since_last_run")
    return text.strip()


def _strip_mustache_block(text: str, name: str) -> str:
    lines = []
    skip = False
    open_tag = "{{#" + name + "}}"
    close_tag = "{{/" + name + "}}"
    for line in text.splitlines():
        if line.strip() == open_tag:
            skip = True
            continue
        if line.strip() == close_tag:
            skip = False
            continue
        if not skip:
            lines.append(line)
    return "\n".join(lines)


def package_extra_tools(
    state: ReasoningRunState,
    *,
    agent_name: str,
    config: Mapping[str, Any] | None = None,
    llm: Any = None,
    graph: Any = None,
    model_name: str = "",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
) -> list[Any]:
    """Tools ``run.py`` mounts before the turn loop (decide, workers, report)."""
    from reasoning.lead_tools import make_worker_lead_tools
    from reasoning.run_config import load_effective_config

    cfg = load_effective_config(
        state.run_dir,
        agent_name,
        dict(config) if config is not None else None,
        initialize=config is not None,
    )
    tools: list[Any] = []
    mounted: set[str | None] = set()
    if is_turn_loop_package(agent_name):
        from reasoning.changes_tool import make_changes_since_last_run_tool

        tools.append(make_changes_since_last_run_tool(state))
        mounted.add("changes_since_last_run")
        if "decide" not in mounted:
            tools.append(make_decide_tool(state))
            mounted.add("decide")
        for item in make_worker_lead_tools(
            state,
            llm=llm,
            graph=graph,
            model_name=model_name,
            agent_name=agent_name,
            recording_id=recording_id,
            graph_label=graph_label,
            slot_range=slot_range,
            operator_goal=operator_goal,
            config=cfg,
        ):
            name = getattr(item, "name", None)
            if name not in mounted:
                tools.append(item)
                mounted.add(name)
        for tool in make_report_tools(state, graph=graph, config=cfg, agent_name=agent_name):
            name = getattr(tool, "name", None)
            if name not in mounted:
                tools.append(tool)
                mounted.add(name)
        if isinstance(cfg.get("kb_attributes"), dict):
            from reasoning.kb_attributes import make_kb_attributes_tool

            extra = make_kb_attributes_tool(
                graph=graph,
                config=cfg,
                case=state.read().payload("case"),
            )
            name = getattr(extra, "name", None)
            if name not in mounted:
                tools.append(extra)
                mounted.add(name)
        if isinstance(cfg.get("standard_statements"), dict):
            from reasoning.standard_statements import make_standard_statement_tool

            extra = make_standard_statement_tool(config=cfg, agent_name=agent_name)
            name = getattr(extra, "name", None)
            if name not in mounted:
                tools.append(extra)
                mounted.add(name)
        if isinstance(cfg.get("context_tab_requests"), dict):
            from reasoning.context_tab_request import make_request_context_tab_tool

            extra = make_request_context_tab_tool(
                state,
                config=cfg,
                llm=llm,
                graph=graph,
                model_name=model_name,
                agent_name=agent_name,
            )
            name = getattr(extra, "name", None)
            if name not in mounted:
                tools.append(extra)
                mounted.add(name)
    return tools


def _model_call_count(run_dir: Path) -> int:
    return len(step_records.cost_rows(run_dir))


_PHASE_COST_ROLES = frozenset({"signal_check", "qualifier_eval", "qualifier"})


def _lead_model_call_count(run_dir: Path) -> int:
    """Lead model calls only: workers and pre-phase rows do not count."""
    count = 0
    for row in step_records.cost_rows(run_dir):
        from run_records.money import cost_row_role

        role = cost_row_role(row).strip().lower()
        if role in _PHASE_COST_ROLES or is_subagent_row(row):
            continue
        count += 1
    return count


def _logged_rows(logger: ReasoningProgressLogger) -> list[dict[str, Any]]:
    try:
        return step_records.execution_rows(logger.run_path)
    except Exception:
        return []


def run_turn_loop(
    state: ReasoningRunState,
    *,
    llm: Any,
    model_name: str,
    extra_tools: Sequence[Any] = (),
    shared_tools: Sequence[Any] | None = None,
    agent_name: str = "V8",
    config: Mapping[str, Any] | None = None,
    tool_contract: Any | None = None,
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    progress_logger: ReasoningProgressLogger | None = None,
    should_stop: Callable[[TurnLoopResult], bool] | None = None,
    graph: Any = None,
    middleware: Any | None = None,
) -> TurnLoopResult:
    """Run the lead agent with builder-style logging until idle, stop, or cost limit."""
    from reasoning.run_config import load_effective_config

    cfg = load_effective_config(
        state.run_dir,
        agent_name,
        dict(config) if config is not None else None,
    )
    agent_path = package_dir(agent_name)
    system_text = build_system_prompt(agent_path, cfg)
    from reasoning.case_id import (
        ensure_neutral_case_id,
        model_visible_graph_label,
        model_visible_recording_id,
        redact_model_text,
        wrap_tools_redact_identity,
    )
    from reasoning.run_scope import (
        format_changes_for_prompt,
        format_failed_slots_for_prompt,
        load_changes_since_last_run,
        load_run_scope,
    )
    from reasoning.run_state import CASE_STORE

    ensure_neutral_case_id(state, cfg, recording_id)
    from reasoning.case_reads import candidate_ids
    from reasoning.errors import EMPTY_CANDIDATES_ERROR, CaseUnusable
    from reasoning.worker_log import record_start_error, start_error_message

    case = state.read().payload(CASE_STORE)
    if not candidate_ids(case):
        record_start_error(state.run_dir, EMPTY_CANDIDATES_ERROR)
        return TurnLoopResult(stopped_reason="empty_candidates")
    human_template = load_prompt(agent_path, "human_prompt")
    human_task = fill_human_task(
        human_template,
        recording_id=model_visible_recording_id(case, recording_id) or "recording",
        graph=model_visible_graph_label(case, graph_label) or repo_relative(agent_path),
        slot_range=slot_range or "all",
        operator_goal=operator_goal,
        changes_since_last_run=format_changes_for_prompt(load_changes_since_last_run(state)),
    )
    from reasoning.mapped_context import delivery_text

    extra = delivery_text(case if isinstance(case, dict) else {}, "lead")
    if extra:
        human_task = f"{human_task}\n\n{extra}"
    failed_slots = format_failed_slots_for_prompt(load_run_scope(state))
    if failed_slots:
        human_task = f"{human_task}\n\n{failed_slots}"
    human_task = redact_model_text(human_task, case)
    logger = progress_logger or ReasoningProgressLogger(state, print_to_stdout=False)
    if middleware is None:
        middleware = ReasoningContextEditingMiddleware(
            state,
            package_dir=agent_path,
            config=cfg,
        )

    from agent_harness.worker_pool import WorkerPool

    runtime_cfg = dict(cfg)
    reasoning_pool = WorkerPool.from_config(runtime_cfg, run_dir=state.run_dir)
    try:
        read_tools = make_read_tools(state, deliver_once=True)
        tools = list(read_tools) + list(shared_tools or ()) + list(extra_tools)
        tools = _bind_worker_lead_tools(
            state,
            tools,
            llm=llm,
            model_name=model_name,
            agent_name=agent_name,
            recording_id=recording_id,
            graph_label=graph_label,
            slot_range=slot_range,
            operator_goal=operator_goal,
            config=runtime_cfg,
            graph=graph,
        )
        tools = wrap_tools_redact_identity(tools, lambda: state.read().payload(CASE_STORE))
        if tool_contract is not None:
            from agent_harness.tool_contracts import ToolContract

            ToolContract.apply(tools, tool_contract)
        from reasoning.tool_catalog import persist_bound_tools

        persist_bound_tools(state.run_dir, tools)
        if not any(str(row.get("kind") or "") == "system" for row in _logged_rows(logger)):
            logger.on_system(system_text)
            logger.on_task(human_task)
        context_length = cfg.get("context_length") or resolve_context_length(model_name)
        cost_callback = RunCostCallback(
            state.run_dir,
            model_name,
            logger,
            context_length=context_length,
            step_ledger=True,
        )
        existing = list(getattr(llm, "callbacks", None) or [])
        if cost_callback not in existing:
            try:
                llm.callbacks = existing + [cost_callback]
            except Exception:
                pass

        def _on_model_turn() -> None:
            prompt, _window, _capped = middleware._window_numbers()
            try:
                current = int(getattr(logger, "turn", -1))
            except (TypeError, ValueError):
                current = -1
            open_turn = bool(getattr(logger, "_turn_open", False))
            hint = 0 if current < 0 else current + (1 if open_turn else 0)
            middleware.set_turn_hint(hint, prompt_tokens=prompt)

        middleware.on_model_turn = _on_model_turn
        if isinstance(middleware, HarnessContextEditingMiddleware):
            middleware.set_request_overhead(system_text, tools)
        agent = create_agent(
            llm,
            tools,
            system_prompt=SystemMessage(content=system_text, id=REASONING_SYSTEM_ID),
            middleware=[middleware],
        )

        messages: list[Any] = [HumanMessage(content=human_task, id=REASONING_TASK_ID)]
        result = TurnLoopResult(messages=messages)
        raw_max = cfg.get("max_iterations")
        max_calls = max(1, int(raw_max)) if raw_max not in (None, "") else None
        enforce_cap = config_flag(cfg, "enforce_lead_turn_cap")
        checkpoint_at_turn = config_flag(cfg, "checkpoint_stop_at_turn")
        abort_unreachable = WorkerErrorPolicy.enabled(cfg) or config_flag(
            cfg, "abort_on_worker_unreachable"
        )
        # V7 has no turn cap: persist the lead thread every stream update so an
        # immediate stop keeps every finished turn.
        persist_lead = max_calls is None

        from run_records.context import bound_agent

        def _raise_if_abort() -> None:
            from run_records.spend_gate import raise_if_spend_gate

            raise_if_spend_gate()
            if abort_unreachable:
                raise_if_model_unreachable(state.run_dir)
            err = start_error_message(state.run_dir)
            if _start_error_reason(err):
                raise CaseUnusable(err)

        with bound_agent(state.run_dir, agent_id=agent_name, role="lead"):
            if prompt_cache_isolated(llm):
                enable_worker_tail_cache(
                    assemble_cache_markers,
                    prefix=[
                        SystemMessage(content=system_text, id=REASONING_SYSTEM_ID),
                        HumanMessage(content=human_task, id=REASONING_TASK_ID),
                    ],
                )
            middleware.set_turn_hint(0, prompt_tokens=None)
            try:
                def _stop_after_accepted_submit(tool_name: str, tool_body: Any) -> bool:
                    if str(tool_name) != "submit_report":
                        return False
                    text = tool_body if isinstance(tool_body, str) else str(tool_body or "")
                    if text.strip() == "Report already submitted.":
                        return True
                    try:
                        payload = json.loads(text)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        return False
                    return isinstance(payload, dict) and (
                        payload.get("submitted") is True or payload.get("fallback") is True
                    )

                streamed = run_agent_streaming(
                    agent,
                    human_task,
                    logger,
                    run_path=state.run_dir,
                    messages=messages,
                    persist_messages=persist_lead,
                    max_lead_calls=max_calls if enforce_cap else None,
                    checkpoint_stop_at_turn=checkpoint_at_turn,
                    raise_if_abort=_raise_if_abort,
                    stop_after_tool=_stop_after_accepted_submit,
                )
            except CaseUnusable as exc:
                step_records.mark_finished(state.run_dir, "lead", status="start_error", error=exc.message)
                result.model_calls = (
                    _lead_model_call_count(state.run_dir)
                    if enforce_cap
                    else _model_call_count(state.run_dir)
                )
                result.turns = max(0, logger.turn + 1)
                result.stopped_reason = _start_error_reason(exc.message) or "start_error"
                return result
            except BaseException as exc:
                step_records.write_record(
                    state.run_dir, "lead", "error", error=f"{type(exc).__name__}: {exc}"
                )
                step_records.mark_finished(
                    state.run_dir, "lead", status="error", error=type(exc).__name__
                )
                raise
            messages = list(streamed.get("messages") or messages)
            result.messages = messages
            if enforce_cap:
                result.model_calls = _lead_model_call_count(state.run_dir)
            else:
                result.model_calls = _model_call_count(state.run_dir)
            result.turns = max(0, logger.turn + 1)
            if streamed.get("cost_limit"):
                result.stopped_reason = "cost_limit"
            elif _report_checks_failed(state):
                result.stopped_reason = "report_checks_failed"
            elif streamed.get("stopped"):
                result.stopped_reason = "should_stop"
            elif streamed.get("capped") or (
                enforce_cap and max_calls is not None and result.model_calls >= max_calls
            ):
                result.stopped_reason = "max_iterations"
            elif should_stop and should_stop(result):
                result.stopped_reason = "should_stop"
            elif (
                not enforce_cap
                and max_calls is not None
                and result.model_calls >= max_calls
            ):
                result.stopped_reason = "max_iterations"
            elif reason := _start_error_reason(start_error_message(state.run_dir)):
                result.stopped_reason = reason
            else:
                last_ai = next(
                    (item for item in reversed(messages) if getattr(item, "type", "") == "ai"),
                    None,
                )
                tool_calls = getattr(last_ai, "tool_calls", None) or [] if last_ai else []
                result.stopped_reason = "no_tool_calls" if not tool_calls else "completed"
            step_records.mark_started(state.run_dir, "lead")
            step_records.mark_finished(
                state.run_dir,
                "lead",
                status=result.stopped_reason or "completed",
                turns=result.turns,
                model_calls=result.model_calls,
            )
        return result

    finally:
        if reasoning_pool is not None:
            reasoning_pool.shutdown(wait=True)
            runtime_cfg.pop("_worker_pool_runtime", None)


def _report_checks_failed(state: ReasoningRunState) -> bool:
    """True when ``submit_report`` ended the run on repeated structural failure."""
    from reasoning.report_tools import REPORT_CHECKS_FAILED, REPORT_STOP_REASON_KEY
    from reasoning.run_state import REPORT_STORE

    report = state.read().payload(REPORT_STORE)
    return isinstance(report, dict) and report.get(REPORT_STOP_REASON_KEY) == REPORT_CHECKS_FAILED


def _bind_worker_lead_tools(
    state: ReasoningRunState,
    tools: list[Any],
    *,
    llm: Any,
    model_name: str,
    agent_name: str,
    recording_id: str,
    graph_label: str,
    slot_range: str,
    operator_goal: str,
    config: Mapping[str, Any],
    graph: Any = None,
) -> list[Any]:
    """Replace catalog stubs with worker tools bound to this run's model."""
    from reasoning.lead_tools import WORKER_LEAD_TOOL_NAMES, make_worker_lead_tools

    bound = [
        item
        for item in tools
        if getattr(item, "name", None) not in WORKER_LEAD_TOOL_NAMES
    ]
    bound.extend(
        make_worker_lead_tools(
            state,
            llm=llm,
            model_name=model_name,
            agent_name=agent_name,
            recording_id=recording_id,
            graph_label=graph_label,
            slot_range=slot_range,
            graph=graph,
            operator_goal=operator_goal,
            config=config,
        )
    )
    return bound


def stub_decide_tool() -> Any:
    """Minimal ``decide`` stand-in for tests until STA-117 lands."""

    @tool
    def decide(diagnosis: str, status: str, evidence_items: list | None = None) -> str:
        """Record one ledger row (stub for harness tests)."""
        del evidence_items
        return f"Stub decide: {diagnosis} -> {status}"

    return decide


def stub_write_report_tool() -> Any:
    @tool
    def write_report(section: str, markdown: str) -> str:
        """Write one model-owned section (stub)."""
        words = len(str(markdown or "").split())
        return f"Stub preview for {section}: {words} words."

    return write_report
