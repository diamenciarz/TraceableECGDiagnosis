"""One lead reads one recording and writes the diagnostic ECG report."""

from __future__ import annotations

from typing import Any, Callable

from agent_harness.context import ContextEditingMiddleware
from agent_harness.errors import WorkerErrorPolicy
from agent_harness.prompt_cache import configure_prompt_cache
from agent_harness.tool_contracts import ToolContract, ToolContractSpec
from agent_harness.worker_pool import WorkerPool
from reasoning.lead_worker import immediate_stop
from reasoning.run_package import execute_v5_turn_loop
from reasoning.run_config import load_effective_config
from reasoning.turn_loop import package_extra_tools
from reasoning.run_state import ReasoningRunState
from reasoning.context_editing import reasoning_context_kwargs, reasoning_injections
from reasoning.worker_wait import join_open_workers

_V10_CONTRACT = ToolContractSpec()


def run(
    session: Any | None = None,
    *,
    state: ReasoningRunState | None = None,
    llm: Any | None = None,
    model_name: str = "",
    api_base: str = "",
    api_key: str = "",
    invoke: Callable[..., Any] | None = None,
    emit: Callable[[str, Any], None] | None = None,
    trace: Any | None = None,
    stage: str | None = None,
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    extra_tools: tuple[Any, ...] | list[Any] = (),
    should_stop: Callable[..., bool] | None = None,
    signal_check_llm: Any = None,
    qualifier_eval_llm: Any = None,
    context_tabs_llm: Any = None,
    graph: Any = None,
) -> Any:
    """Package entry point: mount the V10 turn loop on ``ReasoningRunState``."""
    del session, api_base, api_key, invoke, emit, trace, stage
    if state is None:
        raise TypeError("Reasoning V10 requires state=ReasoningRunState")
    if llm is None:
        raise TypeError("Reasoning V10 requires llm=")
    configure_prompt_cache(llm, state.run_dir.name, isolate=True)
    for extra in (signal_check_llm, qualifier_eval_llm, context_tabs_llm):
        if extra is not None and extra is not llm:
            configure_prompt_cache(extra, state.run_dir.name, isolate=True)
    tools = list(extra_tools)
    mounted = {getattr(item, "name", None) for item in tools}
    config = load_effective_config(state.run_dir, "V10")
    policy = WorkerErrorPolicy.from_config(config)
    if policy is None:
        raise RuntimeError("Reasoning V10 requires worker_error_policy in config.yaml")
    policy.bind(llm)
    for extra in (signal_check_llm, qualifier_eval_llm, context_tabs_llm):
        if extra is not None and extra is not llm:
            policy.bind(extra)
    pool = WorkerPool.from_config(
        config,
        error_policy=policy,
        stop_check=lambda: immediate_stop(state.run_dir),
    )
    if pool is None:
        raise RuntimeError("Reasoning V10 requires worker_pool in config.yaml")
    pool.bind(llm)
    for extra in (signal_check_llm, qualifier_eval_llm, context_tabs_llm):
        if extra is not None and extra is not llm:
            pool.bind(extra)
    try:
        return _run_with_pool(
            state,
            llm=llm,
            model_name=model_name,
            recording_id=recording_id,
            graph_label=graph_label,
            slot_range=slot_range,
            operator_goal=operator_goal,
            should_stop=should_stop,
            signal_check_llm=signal_check_llm,
            qualifier_eval_llm=qualifier_eval_llm,
            context_tabs_llm=context_tabs_llm,
            graph=graph,
            config=config,
            tools=tools,
            mounted=mounted,
        )
    finally:
        pool.shutdown(wait=True)
        join_open_workers(state.run_dir)


def _run_with_pool(
    state: ReasoningRunState,
    *,
    llm: Any,
    model_name: str,
    recording_id: str,
    graph_label: str,
    slot_range: str,
    operator_goal: str,
    should_stop: Callable[..., bool] | None,
    signal_check_llm: Any,
    qualifier_eval_llm: Any,
    context_tabs_llm: Any,
    graph: Any,
    config: dict[str, Any],
    tools: list[Any],
    mounted: set[Any],
) -> Any:
    for tool in package_extra_tools(
        state,
        agent_name="V10",
        config=config,
        llm=llm,
        model_name=str(model_name or "unknown"),
        recording_id=recording_id,
        graph_label=graph_label,
        slot_range=slot_range,
        operator_goal=operator_goal,
        graph=graph,
    ):
        name = getattr(tool, "name", None)
        if name not in mounted:
            tools.append(tool)
            mounted.add(name)
    ToolContract.apply(tools, _V10_CONTRACT)
    handoff, state_panel, committed_writes, closed_work = reasoning_injections(
        state,
        config=config,
    )
    middleware = ContextEditingMiddleware(
        state.run_dir,
        handoff=handoff,
        state_panel=state_panel,
        committed_writes=committed_writes,
        closed_work=closed_work,
        context_length=config.get("context_length"),
        **reasoning_context_kwargs(config),
    )
    return execute_v5_turn_loop(
        state,
        llm=llm,
        model_name=str(model_name or "unknown"),
        agent_name="V10",
        recording_id=recording_id,
        graph_label=graph_label,
        slot_range=slot_range,
        operator_goal=operator_goal,
        extra_tools=tools,
        should_stop=should_stop,
        signal_check_llm=signal_check_llm,
        qualifier_eval_llm=qualifier_eval_llm,
        context_tabs_llm=context_tabs_llm,
        graph=graph,
        config=config,
        tool_contract=_V10_CONTRACT,
        middleware=middleware,
    )
