"""Diagnosis reasoning agent (V5) runtime helpers."""

from reasoning.case_builder import build_case_store
from reasoning.case_reads import attach_case_reads, known_refs
from reasoning.decide import decide, make_decide_tool
from reasoning.lead_tools import (
    ask_worker,
    make_worker_lead_tools,
    reopen,
    wait_for,
    wait_for_workers,
    worker_status,
)
from reasoning.lead_corrections import accept_verdicts, resume_signal_check
from reasoning.freeze import freeze_values
from reasoning.checks import IDENTICAL_FAILURE_LIMIT, record_check_attempt, submit_check_issues, write_check_issues
from reasoning.overlay import infer_overlay, infer_overlay_action, write_corrections_sidecar
from reasoning.report_fallback import apply_ledger_fallback_report_if_needed, report_is_submitted
from reasoning.report_tools import make_report_tools, submit_report, view_report, write_report
from reasoning.errors import tool_error
from reasoning.paths import reasoning_run_dir
from reasoning.preclose import apply_preclose, preclose_uncontested_rows
from reasoning.read_tools import (
    inspect_diagnosis,
    inspect_feature,
    inspect_rule,
    make_read_tools,
    missing_info,
    read_document,
    read_patient,
)
from reasoning.refs import format_ref, is_well_formed_ref, parse_ref
from reasoning.resolve import resolve_ref, resolve_refs
from reasoning.qualifier_eval import (
    boolean_facts,
    run_qualifier_eval_phase,
    text_qualifiers_in_scope,
)
from reasoning.run_state import (
    CASE_STORE,
    FROZEN_STORE,
    LEDGER_STORE,
    OVERRIDES_STORE,
    QUALIFIER_FACTS_STORE,
    REASONING_STORES,
    ReasoningRunState,
    bind_reasoning_run_state,
    discard_reasoning_run_state,
    peek_reasoning_run_state,
    persist_reasoning_run,
)
from reasoning.turn_context import turn_context_for_run
from reasoning.compare_runs import compute_reasoning_run_metrics, format_comparison_table
from reasoning.harness import (
    ScriptedChatModel,
    beats_window_fixture,
    idle_signal_check_script,
    run_dry_v5,
    seed_zero_beat_run,
    zero_beat_039c_fixture,
)
from reasoning.run_overrides import SIGNAL_CHECK_WORKER_ID, load_overrides
from reasoning.rerun import rerun_math
from reasoning.tree_overrides import (
    CLEAN_TREE_REASONING,
    override_rule,
    split_diagnoses_for_workers,
)
from reasoning.context_tabs import run_context_tabs_phase, run_context_tabs_worker
from reasoning.signal_check import resume_signal_check_worker, run_signal_check_phase
from reasoning.seed import MissingWindowInput, WindowInputs, load_window_inputs, seed_reasoning_run
from reasoning.turn_loop import (
    TurnLoopResult,
    build_system_prompt,
    fill_human_task,
    load_package_config,
    run_turn_loop,
    stub_decide_tool,
    stub_write_report_tool,
)
from reasoning.workers import (
    WorkerOutcome,
    build_waves,
    open_diagnoses_for_workers,
    resume_worker,
    run_open_workers,
    run_worker,
    worker_prefix_messages,
    worker_start_messages,
)

__all__ = [
    "FROZEN_STORE",
    "OVERRIDES_STORE",
    "QUALIFIER_FACTS_STORE",
    "REASONING_STORES",
    "SIGNAL_CHECK_WORKER_ID",
    "ReasoningRunState",
    "TurnLoopResult",
    "apply_ledger_fallback_report_if_needed",
    "accept_verdicts",
    "ask_worker",
    "apply_preclose",
    "attach_case_reads",
    "bind_reasoning_run_state",
    "boolean_facts",
    "beats_window_fixture",
    "build_case_store",
    "build_system_prompt",
    "compute_reasoning_run_metrics",
    "decide",
    "format_comparison_table",
    "freeze_values",
    "discard_reasoning_run_state",
    "fill_human_task",
    "format_ref",
    "inspect_diagnosis",
    "inspect_feature",
    "IDENTICAL_FAILURE_LIMIT",
    "inspect_rule",
    "infer_overlay",
    "infer_overlay_action",
    "is_well_formed_ref",
    "known_refs",
    "load_package_config",
    "load_window_inputs",
    "MissingWindowInput",
    "make_decide_tool",
    "make_report_tools",
    "make_read_tools",
    "make_worker_lead_tools",
    "reopen",
    "missing_info",
    "parse_ref",
    "peek_reasoning_run_state",
    "persist_reasoning_run",
    "preclose_uncontested_rows",
    "read_document",
    "read_patient",
    "reasoning_run_dir",
    "report_is_submitted",
    "record_check_attempt",
    "resume_signal_check",
    "resume_signal_check_worker",
    "resume_worker",
    "run_dry_v5",
    "run_open_workers",
    "run_turn_loop",
    "run_worker",
    "ScriptedChatModel",
    "seed_reasoning_run",
    "idle_signal_check_script",
    "load_overrides",
    "rerun_math",
    "run_qualifier_eval_phase",
    "run_context_tabs_phase",
    "run_context_tabs_worker",
    "run_signal_check_phase",
    "text_qualifiers_in_scope",
    "seed_zero_beat_run",
    "stub_decide_tool",
    "stub_write_report_tool",
    "submit_check_issues",
    "submit_report",
    "view_report",
    "wait_for",
    "wait_for_workers",
    "worker_status",
    "write_check_issues",
    "write_corrections_sidecar",
    "write_report",
    "WindowInputs",
    "WorkerOutcome",
    "CLEAN_TREE_REASONING",
    "build_waves",
    "open_diagnoses_for_workers",
    "override_rule",
    "split_diagnoses_for_workers",
    "worker_prefix_messages",
    "worker_start_messages",
    "zero_beat_039c_fixture",
    "resolve_ref",
    "resolve_refs",
    "tool_error",
    "turn_context_for_run",
]
