"""``write_report``, ``view_report`` and ``submit_report`` tools (STA-118 / R7, STA-119 / R8)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Mapping

import networkx as nx
from langchain_core.tools import tool

from graph_building.run_state import thaw
from reasoning.checks import (
    INTERPRETATION_CHECKS_TOOL,
    SUBMIT_CHECKS_TOOL,
    WRITE_CHECKS_TOOL,
    record_check_attempt,
    snapshot_stores,
    structural_errors_from_store,
    submit_check_issues,
    write_check_issues,
)
from reasoning.errors import tool_error
from reasoning.overlay import infer_overlay, write_corrections_sidecar
from reasoning.paths import REPORT_JSON_FILENAME, REPORT_MD_FILENAME
from reasoning.report_render import (
    assemble_report_document,
    preview_model_markdown,
    validate_model_section,
)
from reasoning.freeze import load_frozen, report_case_ledger
from reasoning.run_overrides import load_overrides
from reasoning.run_state import (
    CHECKS_STORE,
    EVIDENCE_STORE,
    REPORT_STORE,
    ReasoningRunState,
)

_BAD_INPUT = (TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError)

REPORT_CHECKS_FAILED = "report_checks_failed"
REPORT_STOP_REASON_KEY = "stop_reason"


def _fallback_payload(errors: list[dict[str, str]]) -> str:
    """What submit_report returns once repeated structural failure triggered the fallback."""
    return json.dumps(
        {
            "submitted": False,
            "fallback": True,
            "reason": REPORT_CHECKS_FAILED,
            "errors": errors,
            "message": (
                "submit_report failed its structural checks repeatedly; the run ends with the "
                "ledger fallback report."
            ),
        },
        ensure_ascii=False,
    )


def _mark_report_checks_failed(state: ReasoningRunState) -> None:
    with state.write("report_checks_failed") as tx:
        stored = thaw(tx.current(REPORT_STORE))
        if not isinstance(stored, dict):
            stored = {
                "schema_version": 1,
                "sections": {},
                "decision_changes": [],
                "submitted": False,
                "incomplete": False,
            }
        stored[REPORT_STOP_REASON_KEY] = REPORT_CHECKS_FAILED
        tx.replace(REPORT_STORE, stored)


_REPORT_SPANS: dict[str, Any] = {}
_REPORT_SPANS_LOCK = threading.Lock()


def begin_report_generation(state: ReasoningRunState) -> None:
    """Open the ``report_generation`` span at the first report-writing call of a run (idempotent)."""
    from ecgpipeline import step_records

    key = str(state.run_dir)
    with _REPORT_SPANS_LOCK:
        if key not in _REPORT_SPANS:
            _REPORT_SPANS[key] = step_records.open_span("report_generation", parent="reasoning", bind=False)


def end_report_generation(state: ReasoningRunState, *, status: str = "ok") -> None:
    """Close the run's ``report_generation`` span (no-op when none is open)."""
    with _REPORT_SPANS_LOCK:
        span = _REPORT_SPANS.pop(str(state.run_dir), None)
    if span is not None:
        span.finish(status)


def write_report(
    state: ReasoningRunState,
    section: Any,
    markdown: Any,
    *,
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Replace the Conclusion and return a preview with resolved refs.

    Only ``conclusion`` is writable here; code renders Findings (write one
    interpretation per row with ``write_interpretation``) and every other
    section. Markdown may cite evidence as ``[E1]``, diagnoses as
    ``[[Right_Bundle_Branch_Block]]``, measured values as
    ``{{value feature=qrs_duration lead=V1}}`` and widgets as
    ``{{gauge feature=qrs_duration lead=V1}}``. A value token already prints
    its unit, so never type the unit after it. Typed digits are rejected
    unless they already match a stored value.

    Example: {"section": "conclusion", "markdown": "- [[Right_Bundle_Branch_Block]]: QRS {{value feature=qrs_duration lead=V1}} [E1]."}
    """
    begin_report_generation(state)
    try:
        section_id = str(section or "").strip().lower()
        body = str(markdown or "")
        snapshot = state.read()
        case, ledger = report_case_ledger(state)
        evidence = snapshot.payload(EVIDENCE_STORE)
        err = validate_model_section(
            section_id,
            body,
            case=case,
            evidence=evidence,
            ledger=ledger,
        )
        if err:
            return err
        issues, by_evidence, by_embed = write_check_issues(
            body,
            case=case,
            evidence=evidence,
            ledger=ledger,
            graph=graph,
            config=config,
        )
        outcome = record_check_attempt(
            state,
            tool=WRITE_CHECKS_TOOL,
            issues=issues,
            by_evidence_id=by_evidence,
            by_embed=by_embed,
        )
        if outcome.blocking:
            return outcome.unsaved_write_error() or outcome.blocking
        preview, unresolved = preview_model_markdown(body, case=case, evidence=evidence)
        with state.write("write_report") as tx:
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
            sections[section_id] = {
                "markdown": body,
                "preview": preview,
                "unresolved_refs": unresolved,
                "word_count": len(body.split()),
            }
            report["sections"] = sections
            tx.replace(REPORT_STORE, report)
        export_report_artifacts(state, graph=graph, config=config)
        payload = {
            "section": section_id,
            "preview": preview,
            "word_count": len(body.split()),
            "unresolved_refs": unresolved,
        }
        if outcome.warnings:
            payload["warnings"] = outcome.warnings
        return json.dumps(payload, ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("section", str(exc) or "invalid write_report call", "conclusion")


def view_report(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Show the rendered draft, including code-owned sections and unresolved refs.

    Example: {}
    """
    try:
        document = _assemble(state, graph=graph, config=config)
        export_report_artifacts(state, graph=graph, config=config, document=document)
        summary = {
            "sections": [
                {
                    "id": section.get("id"),
                    "owner": section.get("owner"),
                    "word_count": section.get("word_count")
                    or len(str(section.get("body") or "").split()),
                    "unresolved_refs": section.get("unresolved_refs") or [],
                }
                for section in document.get("sections") or []
                if isinstance(section, dict)
            ],
            "markdown": document.get("markdown"),
            "decision_changes": document.get("decision_changes") or [],
        }
        not_rendered = _not_rendered(document)
        if not_rendered:
            summary["not_rendered"] = not_rendered
        return json.dumps(summary, ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("view_report", str(exc) or "could not render report", "{}")


def _not_rendered(document: Mapping[str, Any]) -> list[dict[str, str]]:
    for section in document.get("sections") or []:
        if isinstance(section, dict) and section.get("id") == "findings":
            return [dict(item) for item in section.get("not_rendered") or [] if isinstance(item, dict)]
    return []


def write_interpretation(
    state: ReasoningRunState,
    items: Any,
    *,
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Save one interpretation per present row. Code writes the rest of each Findings line.

    A batch saves every item that passes and returns the others with the fix.
    Rejections never downgrade: a rejected slot is not saved on any try.

    Example: {"items": [{"diagnosis": "av_nodal_conduction_abnormality", "text": "PR is prolonged on the one beat measured."}]}
    """
    from reasoning.report_scaffold import (
        CONTEXT_ID,
        derive_findings,
        present_ids,
        slot_issues,
        strip_own_evidence,
    )

    try:
        if isinstance(items, str):
            items = json.loads(items)
        if not isinstance(items, list) or not items:
            return tool_error("items", "items must be a non-empty list", '[{"diagnosis": "<id>", "text": "<one or two sentences>"}]')
        snapshot = state.read()
        case, ledger = report_case_ledger(state)
        evidence = snapshot.payload(EVIDENCE_STORE)
        stored = snapshot.payload(REPORT_STORE)
        derived = derive_findings(
            case=case,
            ledger=ledger,
            evidence=evidence,
            report_store=stored if isinstance(stored, Mapping) else {},
            graph=graph,
            config=config,
            check_slots=False,
        )
        rows = {row.diagnosis: row for row in derived.rows}
        from reasoning.case_reads import candidate_ids

        candidates = set(candidate_ids(case))
        accepted: list[tuple[str, str]] = []
        rejected: list[dict[str, Any]] = []
        all_issues: list[Any] = []
        for item in items:
            if not isinstance(item, Mapping):
                raise TypeError("each item needs diagnosis and text")
            dx_id = str(item.get("diagnosis") or "").strip()
            raw_text = str(item.get("text") or "")
            if not dx_id:
                raise KeyError("each item needs a diagnosis")
            row = rows.get(dx_id)
            if dx_id != CONTEXT_ID and dx_id not in candidates:
                error = tool_error("diagnosis", f"{dx_id} is not a candidate", sorted(candidates) or ["(none)"])
                rejected.append({"diagnosis": dx_id, "errors": [error]})
                continue
            text = strip_own_evidence(raw_text, row) if row is not None else " ".join(raw_text.split())
            found = (
                slot_issues(text, row, case=case, evidence=evidence, ledger=ledger, graph=graph, config=config)
                if text and (row is not None or dx_id == CONTEXT_ID)
                else []
            )
            if found:
                all_issues.extend(found)
                rejected.append({"diagnosis": dx_id, "errors": [issue.error for issue in found]})
                continue
            accepted.append((dx_id, text))
        record_check_attempt(
            state,
            tool=INTERPRETATION_CHECKS_TOOL,
            issues=all_issues,
            downgrade=False,
        )
        with state.write("write_interpretation") as tx:
            report = thaw(tx.current(REPORT_STORE))
            if not isinstance(report, dict):
                report = {
                    "schema_version": 1,
                    "sections": {},
                    "decision_changes": [],
                    "submitted": False,
                    "incomplete": False,
                }
            slots = report.get("slots") if isinstance(report.get("slots"), dict) else {}
            order = [str(name) for name in (report.get("row_order") or [])]
            named = [dx_id for dx_id, _text in accepted]
            for dx_id, text in accepted:
                if text:
                    slots[dx_id] = text
                else:
                    slots.pop(dx_id, None)
            report["slots"] = slots
            report["row_order"] = list(dict.fromkeys(named + [name for name in order if name not in named]))
            tx.replace(REPORT_STORE, report)
        refresh_findings_section(state, graph=graph, config=config)
        export_report_artifacts(state, graph=graph, config=config)
        after = derive_findings(
            case=case,
            ledger=ledger,
            evidence=evidence,
            report_store=state.read().payload(REPORT_STORE),
            graph=graph,
            config=config,
        )
        payload: dict[str, Any] = {
            "saved": [dx_id for dx_id, _text in accepted],
            "rejected": rejected,
            "present_rows": present_ids(ledger),
            "rows_without_interpretation": [row.diagnosis for row in after.rows if not row.slot],
        }
        if after.not_rendered:
            payload["not_rendered"] = after.not_rendered
        return json.dumps(payload, ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("items", str(exc) or "invalid write_interpretation call", '[{"diagnosis": "<id>", "text": "<text>"}]')


def refresh_findings_section(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Store the derived Findings (markdown and blocks). Returns the slots not rendered."""
    from reasoning.report_scaffold import derive_findings

    case, ledger = report_case_ledger(state)
    evidence = state.read().payload(EVIDENCE_STORE)
    stored = state.read().payload(REPORT_STORE)
    derived = derive_findings(
        case=case,
        ledger=ledger,
        evidence=evidence,
        report_store=stored if isinstance(stored, Mapping) else {},
        graph=graph,
        config=config,
    )
    preview, unresolved = preview_model_markdown(derived.markdown, case=case, evidence=evidence)
    with state.write("refresh_findings") as tx:
        report = thaw(tx.current(REPORT_STORE))
        if not isinstance(report, dict):
            report = {"schema_version": 1, "sections": {}, "decision_changes": [], "submitted": False, "incomplete": False}
        sections = report.get("sections") if isinstance(report.get("sections"), dict) else {}
        if derived.markdown.strip():
            sections["findings"] = {
                "markdown": derived.markdown,
                "preview": preview,
                "unresolved_refs": unresolved,
                "word_count": len(derived.markdown.split()),
                "blocks": derived.blocks,
            }
        else:
            sections.pop("findings", None)
        report["sections"] = sections
        tx.replace(REPORT_STORE, report)
    return derived.not_rendered


def export_report_artifacts(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
    document: dict[str, Any] | None = None,
) -> bool:
    from symptom_detection.cache_input_versions import write_allowed, write_if_current
    from app.reasoning_cache import CACHE_INPUTS

    if not write_allowed(CACHE_INPUTS):
        return False
    payload = document or _assemble(state, graph=graph, config=config)
    run_dir = Path(state.run_dir)

    def _write() -> None:
        md_path = run_dir / REPORT_MD_FILENAME
        json_path = run_dir / REPORT_JSON_FILENAME
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(str(payload.get("markdown") or ""), encoding="utf-8")
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    write_if_current(CACHE_INPUTS, _write)
    return True


def sidecar_allowed(run_dir: Path) -> bool:
    """True when this run may write the app report sidecar.

    The run scope's ``origin`` decides: "app" writes, "evaluation" does not. A
    run with no origin writes only when its folder is under the reasoning-runs
    root (read at call time). Any other origin value fails closed.
    """
    from reasoning import paths as reasoning_paths
    from reasoning.run_scope import load_run_scope

    origin = str(load_run_scope(Path(run_dir)).get("origin") or "").strip()
    if origin:
        return origin == "app"
    try:
        return Path(run_dir).resolve().is_relative_to(Path(reasoning_paths.REASONING_RUNS_ROOT).resolve())
    except (OSError, ValueError):
        return False


def submit_report(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
    agent_name: str,
    resubmit: bool = False,
    exclude_ids: list[str] | None = None,
) -> str:
    """Run submit checks, infer the overlay, and commit the report.

    ``agent_name`` is the agent of this run. The sidecar is saved under it, so
    the viewer reads the file the run wrote. It is required and never defaulted.

    Example: {}
    """
    if not str(agent_name or "").strip():
        raise ValueError("submit_report needs the run's agent_name")
    try:
        from reasoning.report_fallback import report_is_submitted

        existing = state.read().payload(REPORT_STORE)
        if report_is_submitted(existing if isinstance(existing, Mapping) else {}) and not resubmit:
            return "Report already submitted."
        if isinstance(existing, Mapping) and existing.get(REPORT_STOP_REASON_KEY) == REPORT_CHECKS_FAILED:
            return _fallback_payload(structural_errors_from_store(state.read().payload(CHECKS_STORE)))
        begin_report_generation(state)
        not_rendered = refresh_findings_section(state, graph=graph, config=config)
        case, ledger, evidence, report = snapshot_stores(state)
        issues, by_evidence, by_embed = submit_check_issues(
            case=case,
            evidence=evidence,
            ledger=ledger,
            report=report,
            config=config,
        )
        outcome = record_check_attempt(
            state,
            tool=SUBMIT_CHECKS_TOOL,
            issues=issues,
            by_evidence_id=by_evidence,
            by_embed=by_embed,
        )
        if outcome.fallback:
            _mark_report_checks_failed(state)
            return _fallback_payload(structural_errors_from_store(state.read().payload(CHECKS_STORE)))
        if outcome.blocking:
            return outcome.blocking
        overlay = infer_overlay(case, ledger, evidence)
        dropped = {str(name) for name in (exclude_ids or []) if str(name).strip()}
        if dropped:
            order = [name for name in (overlay.get("order") or []) if str(name) not in dropped]
            diagnoses = {
                name: item
                for name, item in (overlay.get("diagnoses") or {}).items()
                if str(name) not in dropped
            }
            overlay = dict(overlay)
            overlay["order"] = order
            overlay["diagnoses"] = diagnoses
        document = _assemble(state, graph=graph, config=config)
        markdown = str(document.get("markdown") or "")
        sidecar = (
            write_corrections_sidecar(
                state,
                overlay,
                case=case,
                report_markdown=markdown,
                agent_name=agent_name,
            )
            if not resubmit and sidecar_allowed(Path(state.run_dir))
            else None
        )
        with state.write("submit_report") as tx:
            stored = thaw(tx.current(REPORT_STORE))
            if not isinstance(stored, dict):
                stored = {
                    "schema_version": 1,
                    "sections": {},
                    "decision_changes": [],
                    "submitted": False,
                    "incomplete": False,
                }
            stored["submitted"] = True
            stored["incomplete"] = False
            stored["overlay"] = overlay
            if sidecar:
                stored["sidecar"] = sidecar
            tx.replace(REPORT_STORE, stored)
        export_report_artifacts(state, graph=graph, config=config, document=document)
        payload = {
            "submitted": True,
            "overlay": {
                "order": overlay.get("order") or [],
                "diagnoses": {
                    name: {"action": item.get("action"), "beats": item.get("beats")}
                    for name, item in (overlay.get("diagnoses") or {}).items()
                    if isinstance(item, dict)
                },
            },
        }
        end_report_generation(state)
        if outcome.warnings:
            payload["warnings"] = outcome.warnings
        if not_rendered:
            payload["not_rendered"] = not_rendered
        if sidecar:
            payload["sidecar"] = sidecar
        return json.dumps(payload, ensure_ascii=False)
    except _BAD_INPUT as exc:
        return tool_error("submit_report", str(exc) or "could not submit report", "{}")


def record_decision_change(
    report: dict[str, Any],
    *,
    diagnosis_id: str,
    previous: Mapping[str, Any] | None,
    new_status: str,
    decided_by: str,
) -> None:
    if not previous:
        return
    prev_by = str(previous.get("decided_by") or "")
    prev_status = str(previous.get("status") or "")
    if prev_by != "code" and prev_status == new_status:
        return
    changes = report.get("decision_changes")
    if not isinstance(changes, list):
        changes = []
    changes.append(
        {
            "diagnosis": diagnosis_id,
            "from_status": prev_status,
            "to_status": new_status,
            "from_decided_by": prev_by,
            "to_decided_by": decided_by,
        }
    )
    report["decision_changes"] = changes


def _report_overrides(state: ReasoningRunState) -> dict[str, Any]:
    frozen = load_frozen(state)
    if frozen.get("frozen"):
        payload = frozen.get("overrides")
        if isinstance(payload, dict):
            return dict(payload)
    return load_overrides(state)


def _assemble(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph | None,
    config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    snapshot = state.read()
    case, ledger = report_case_ledger(state)
    frozen = load_frozen(state)
    facts_before = frozen.get("facts") if frozen.get("frozen") and isinstance(frozen.get("facts"), dict) else None
    return assemble_report_document(
        case=case,
        ledger=ledger,
        evidence=snapshot.payload(EVIDENCE_STORE),
        report_store=snapshot.payload(REPORT_STORE),
        graph=graph,
        config=config,
        overrides=_report_overrides(state),
        run_dir=Path(state.run_dir),
        facts_before=facts_before,
    )


def make_report_tools(
    state: ReasoningRunState,
    *,
    graph: nx.DiGraph | None = None,
    config: Mapping[str, Any] | None = None,
    agent_name: str,
) -> list[Any]:
    """LangChain tools bound to ``state``. ``agent_name`` is the run's agent."""
    if not str(agent_name or "").strip():
        raise ValueError("make_report_tools needs the run's agent_name")

    @tool("write_interpretation")
    def write_interpretation_call(items: list[dict[str, str]]) -> str:
        """Save one interpretation per present row; code writes the rest of each Findings line.

        Code adds the row's link, label, beats, values and evidence ids, so write
        only what the finding means for this patient, in one or two sentences.
        Items that pass are saved; the others come back with the fix. The reserved
        diagnosis ``context`` is one optional case-level note.

        Example: {"items": [{"diagnosis": "av_nodal_conduction_abnormality", "text": "PR is prolonged on the one beat measured."}]}
        """
        return write_interpretation(state, items, graph=graph, config=config)

    @tool("write_report")
    def write_report_call(section: str, markdown: str) -> str:
        """Replace the Conclusion and return a preview with resolved refs.

        Only ``conclusion`` is writable; code renders Findings. Measured values
        must be written as tokens such as ``{{value feature=qrs_duration lead=V1}}``
        and a token already prints its unit. The section is not saved until this
        call passes.

        Example: {"section": "conclusion", "markdown": "- [[Right_Bundle_Branch_Block]]: QRS {{value feature=qrs_duration lead=V1}} [E1]."}
        """
        return write_report(state, section, markdown, graph=graph, config=config)

    @tool("view_report")
    def view_report_call() -> str:
        """Show the full rendered draft with code-owned sections.

        Example: {}
        """
        return view_report(state, graph=graph, config=config)

    @tool("submit_report")
    def submit_report_call() -> str:
        """Run code checks, infer the overlay, and commit the report.

        Example: {}
        """
        return submit_report(state, graph=graph, config=config, agent_name=agent_name)

    return [write_interpretation_call, write_report_call, view_report_call, submit_report_call]
