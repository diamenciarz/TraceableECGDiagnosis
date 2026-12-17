"""Ledger-only report when the run ends without ``submit_report`` (STA-121 / R11)."""

from __future__ import annotations

from typing import Any, Mapping

import networkx as nx
from graph_building.run_state import thaw

from reasoning.report_render import (
    build_ledger_fallback_markdown,
    preview_model_markdown,
)
from reasoning.checks import structural_errors_from_store
from reasoning.report_tools import export_report_artifacts
from reasoning.run_state import (
    CASE_STORE,
    CHECKS_STORE,
    EVIDENCE_STORE,
    LEDGER_STORE,
    REPORT_STORE,
    ReasoningRunState,
)

REPORT_SUBMITTED_KEY = "submitted"
REPORT_INCOMPLETE_KEY = "incomplete"
REPORT_FALLBACK_REASON_KEY = "fallback_reason"
REPORT_FALLBACK_ERRORS_KEY = "fallback_errors"


def report_is_submitted(report_store: Mapping[str, Any]) -> bool:
    """True when ``submit_report`` (or equivalent) marked the report committed."""
    return bool(report_store.get(REPORT_SUBMITTED_KEY))


def _stopped_to_reason(stopped_reason: str) -> str:
    reason = str(stopped_reason or "").strip()
    if reason == "max_iterations":
        return "turn cap reached"
    if reason == "cost_limit":
        return "cost limit reached"
    if reason == "report_checks_failed":
        return "report checks failed"
    if reason == "should_stop":
        return "run stopped by caller"
    if reason == "no_tool_calls":
        return "agent finished without submitting"
    if reason:
        return reason.replace("_", " ")
    return "report not submitted"


def apply_ledger_fallback_report_if_needed(
    state: ReasoningRunState,
    *,
    stopped_reason: str = "",
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
) -> bool:
    """Assemble and persist a flagged incomplete report when nothing was submitted.

    Always leaves a ``fallback_report`` step record (item 8), also when nothing was needed.
    """
    from ecgpipeline import step_records

    with step_records.timed("fallback_report", parent="reasoning"), step_records.code_step(
        state.run_dir, "fallback_report", stopped_reason=str(stopped_reason or "")
    ) as outcome:
        applied = _apply_ledger_fallback_report(
            state, stopped_reason=stopped_reason, graph=graph, config=config
        )
        outcome["applied"] = applied
        if applied:
            outcome["reason"] = _stopped_to_reason(stopped_reason)
            outcome["errors"] = structural_errors_from_store(state.read().payload(CHECKS_STORE))
        return applied


def _apply_ledger_fallback_report(
    state: ReasoningRunState,
    *,
    stopped_reason: str = "",
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
) -> bool:
    snapshot = state.read()
    report_store = snapshot.payload(REPORT_STORE)
    if report_is_submitted(report_store):
        return False

    case = snapshot.payload(CASE_STORE)
    ledger = snapshot.payload(LEDGER_STORE)
    evidence = snapshot.payload(EVIDENCE_STORE)
    fallback_reason = _stopped_to_reason(stopped_reason)
    fallback_errors = structural_errors_from_store(snapshot.payload(CHECKS_STORE))
    findings_md, conclusion_md = build_ledger_fallback_markdown(
        case=case,
        ledger=ledger,
        fallback_reason=fallback_reason,
        include_evidence_ids=str(stopped_reason or "").strip() == "cost_limit",
    )

    with state.write("ledger_fallback_report") as tx:
        report = thaw(tx.current(REPORT_STORE))
        if not isinstance(report, dict):
            report = {
                "schema_version": 1,
                "sections": {},
                "decision_changes": [],
                "submitted": False,
                "incomplete": False,
            }
        sections = report.get("sections")
        if not isinstance(sections, dict):
            sections = {}
        for section_id, body in (("findings", findings_md), ("conclusion", conclusion_md)):
            preview, unresolved = preview_model_markdown(body, case=case, evidence=evidence)
            sections[section_id] = {
                "markdown": body,
                "preview": preview,
                "unresolved_refs": unresolved,
                "word_count": len(body.split()),
                "owner": "code_fallback",
            }
        report["sections"] = sections
        report[REPORT_SUBMITTED_KEY] = False
        report[REPORT_INCOMPLETE_KEY] = True
        report[REPORT_FALLBACK_REASON_KEY] = fallback_reason
        report[REPORT_FALLBACK_ERRORS_KEY] = fallback_errors
        tx.replace(REPORT_STORE, report)

    export_report_artifacts(state, graph=graph, config=config)
    return True
