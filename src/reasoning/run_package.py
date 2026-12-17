"""Execute a mounted reasoning agent package (V5 turn loop)."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from ecgpipeline import step_records
from reasoning.context_tabs import (
    load_context_tabs,
    reuse_session_tabs,
    run_context_tabs_phase,
    session_tabs_present,
)
from reasoning.qualifier_eval import _llm_for_qualifier_eval, run_qualifier_eval_phase
from reasoning.report_fallback import apply_ledger_fallback_report_if_needed
from reasoning.run_state import CASE_STORE, ReasoningRunState
from reasoning.signal_check import run_signal_check_phase
from reasoning.turn_loop import (
    TurnLoopResult,
    is_turn_loop_package,
    load_package_config,
    run_turn_loop,
)


def _llm_for_signal_check(llm: Any, signal_check_llm: Any) -> Any:
    """Use a dedicated model when the caller supplied one.

    Tests pass an idle model through ``signal_check_llm``. There is no
    model-type swap here: a missing argument uses the lead.
    """
    if signal_check_llm is not None:
        return signal_check_llm
    return llm


def execute_v5_turn_loop(
    state: ReasoningRunState,
    *,
    llm: Any,
    model_name: str,
    agent_name: str = "V8",
    recording_id: str = "",
    graph_label: str = "",
    slot_range: str = "",
    operator_goal: str = "",
    extra_tools: Sequence[Any] = (),
    shared_tools: Sequence[Any] | None = None,
    should_stop: Callable[..., bool] | None = None,
    config: dict[str, Any] | None = None,
    tool_contract: Any | None = None,
    signal_check_llm: Any = None,
    qualifier_eval_llm: Any = None,
    context_tabs_llm: Any = None,
    graph: Any = None,
    middleware: Any | None = None,
) -> TurnLoopResult:
    """Run the lead turn loop with builder-compatible logging."""
    from reasoning.run_config import load_effective_config

    cfg = load_effective_config(
        state.run_dir,
        agent_name,
        dict(config) if config is not None else None,
    )
    from reasoning.case_id import ensure_neutral_case_id
    from reasoning.run_scope import load_run_scope

    ensure_neutral_case_id(state, cfg, recording_id)
    from reasoning.case_reads import candidate_ids
    from reasoning.errors import EMPTY_CANDIDATES_ERROR
    from reasoning.worker_log import record_start_error

    if not candidate_ids(state.read().payload(CASE_STORE)):
        record_start_error(state.run_dir, EMPTY_CANDIDATES_ERROR)
        result = TurnLoopResult(stopped_reason="empty_candidates")
        apply_ledger_fallback_report_if_needed(
            state,
            stopped_reason=result.stopped_reason,
            config=cfg,
        )
        return result
    rerun = bool(load_run_scope(state).get("rerun"))
    if is_turn_loop_package(agent_name) and not rerun:
        run_signal_check_phase(
            state,
            llm=_llm_for_signal_check(llm, signal_check_llm),
            model_name=model_name,
            agent_name=agent_name,
            graph=graph,
            config=cfg,
        )
        with step_records.timed("qualifier_phase", parent="reasoning"):
            run_qualifier_eval_phase(
                state,
                llm=_llm_for_qualifier_eval(llm, qualifier_eval_llm),
                graph=graph,
                model_name=model_name,
                recording_id=recording_id,
                graph_label=graph_label,
                slot_range=slot_range,
                operator_goal=operator_goal,
                agent_name=agent_name,
                config=cfg,
            )
        case_payload = state.read().payload(CASE_STORE)
        existing_tabs = session_tabs_present(case_payload, state)
        from_session = isinstance(case_payload, dict) and isinstance(case_payload.get("context_tabs"), dict) and bool(
            case_payload["context_tabs"].get("from_session")
        )
        stored_tabs = list(load_context_tabs(state).get("tabs") or [])
        with step_records.timed("context_tabs", parent="reasoning") as tabs_timing, step_records.code_step(
            state.run_dir, "context_tabs"
        ) as tabs_step:
            if from_session or existing_tabs:
                tabs_timing.cache_hit = True
                tabs_step["reused_session_tabs"] = True
                if existing_tabs and not stored_tabs:
                    reuse_session_tabs(state, existing_tabs)
            else:
                tabs_timing.cache_hit = False
                outcomes = run_context_tabs_phase(
                    state,
                    llm=llm,
                    model_name=model_name,
                    agent_name=agent_name,
                    graph=graph,
                    context_tabs_llm=context_tabs_llm,
                )
                tabs_step["n_workers"] = len(outcomes)
    try:
        with step_records.timed("lead", parent="reasoning"):
            result = run_turn_loop(
                state,
                llm=llm,
                model_name=model_name,
                extra_tools=extra_tools,
                shared_tools=shared_tools,
                agent_name=agent_name,
                config=cfg,
                tool_contract=tool_contract,
                recording_id=recording_id,
                graph_label=graph_label,
                slot_range=slot_range,
                operator_goal=operator_goal,
                should_stop=should_stop,
                graph=graph,
                middleware=middleware,
            )
    except BaseException:
        _close_report_generation(state, "error")
        raise
    apply_ledger_fallback_report_if_needed(
        state,
        stopped_reason=result.stopped_reason,
        config=cfg,
    )
    # A report that was started but never accepted closes here, not silently.
    _close_report_generation(state, "error")
    _record_report_step(state)
    return result


def _close_report_generation(state: ReasoningRunState, status: str) -> None:
    from reasoning.report_tools import end_report_generation

    end_report_generation(state, status=status)


def _record_report_step(state: ReasoningRunState) -> None:
    """Step record for the report: the single writer of ``report_scaffold.json`` (STA-475).

    The scaffold file is written once, here, and only for a submitted report. The
    ``finished`` row carries the scaffold and rejection counters, so a rerun reads
    them without parsing the lead's calls.
    """
    import json

    from reasoning.freeze import report_case_ledger
    from reasoning.paths import REPORT_SCAFFOLD_FILENAME
    from reasoning.report_scaffold import derive_findings, scaffold_payload
    from reasoning.run_state import CHECKS_STORE, EVIDENCE_STORE, REPORT_STORE

    snapshot = state.read()
    payload = snapshot.payload(REPORT_STORE)
    sections = payload.get("sections") if isinstance(payload, dict) else None
    submitted = bool(isinstance(payload, dict) and payload.get("submitted"))
    case, ledger = report_case_ledger(state)
    derived = derive_findings(
        case=case,
        ledger=ledger,
        evidence=snapshot.payload(EVIDENCE_STORE),
        report_store=payload if isinstance(payload, dict) else {},
    )
    checks = snapshot.payload(CHECKS_STORE)
    checks = checks if isinstance(checks, dict) else {}
    by_tool = checks.get("tool_calls") if isinstance(checks.get("tool_calls"), dict) else {}
    rejected_by_check: dict[str, int] = {}
    for row in checks.get("failures") or []:
        if isinstance(row, dict) and row.get("check"):
            name = str(row["check"])
            rejected_by_check[name] = rejected_by_check.get(name, 0) + int(row.get("count") or 0)
    artifacts = ["report.md", "report.json"]
    # STA-500: a plain audit row, not a timer. Scaffold counters only; no ts_start/ts_end.
    outcome: dict[str, Any] = {}
    if submitted:
        from pathlib import Path

        Path(state.run_dir).joinpath(REPORT_SCAFFOLD_FILENAME).write_text(
            json.dumps(
                {"schema_version": 1, "rows": scaffold_payload(derived)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        artifacts.append(REPORT_SCAFFOLD_FILENAME)
    outcome.update(
        submitted=submitted,
        sections=sorted(str(key) for key in sections) if isinstance(sections, dict) else [],
        artifacts=artifacts,
        scaffold_rows=len(derived.rows),
        scaffold_value_tokens=sum(len(row.clauses) for row in derived.rows),
        slots_filled=sum(1 for row in derived.rows if row.slot),
        slots_empty=sum(1 for row in derived.rows if not row.slot),
        interpretation_calls=int((by_tool.get("write_interpretation") or {}).get("calls") or 0),
        interpretation_rejected=int((by_tool.get("write_interpretation") or {}).get("rejected") or 0),
        report_calls=int((by_tool.get("write_report") or {}).get("calls") or 0),
        report_rejected=int((by_tool.get("write_report") or {}).get("rejected") or 0),
        rejected_by_check=dict(sorted(rejected_by_check.items())),
    )
    step_records.write_record(state.run_dir, "report", "started")
    step_records.write_record(state.run_dir, "report", "finished", status="ok", **outcome)
