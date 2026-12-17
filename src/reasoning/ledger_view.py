"""Ledger and case views for the trailing state message (R9)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping

from reasoning.case_builder import MATH_STATUS_PENDING, missing_patient_for_math
from reasoning.preclose import STATUS_OPEN
from reasoning.run_state import LEDGER_ROWS_KEY


def _number(value: Any) -> str:
    return f"{float(value):g}"


def _flag_detail(flag: Mapping[str, Any]) -> str:
    """The limit and the inputs a flag depends on, compact, for the lead."""
    parts: list[str] = []
    limit = flag.get("limit") if isinstance(flag.get("limit"), Mapping) else {}
    low, high, unit = limit.get("low"), limit.get("high"), str(limit.get("unit") or "")
    if low is not None and high is not None:
        parts.append(f"limit {_number(low)} to {_number(high)} {unit}".strip())
    elif high is not None:
        parts.append(f"limit {_number(high)} {unit}".strip())
    elif low is not None:
        parts.append(f"limit {_number(low)} {unit}".strip())
    inputs = flag.get("inputs") if isinstance(flag.get("inputs"), Mapping) else {}
    neighbours = inputs.get("neighbour_rr_ms")
    if isinstance(neighbours, list) and neighbours:
        parts.append("neighbour RRs " + " and ".join(_number(item) for item in neighbours) + " ms")
    residuals = inputs.get("residuals")
    if isinstance(residuals, Mapping) and residuals:
        parts.append(
            "residuals "
            + ", ".join(
                f"{name} {_number(item.get('residual_mv'))} mV at sample {item.get('sample')}"
                for name, item in residuals.items()
                if isinstance(item, Mapping)
            )
        )
    if inputs.get("median") is not None:
        parts.append(f"median {_number(inputs['median'])}")
    return "; ".join(parts)


def render_signal_check_lines(overrides: Mapping[str, Any] | None) -> list[str]:
    """What code checked before the signal-check agent, one line per flag. No collapse to a count."""
    payload = overrides if isinstance(overrides, Mapping) else {}
    checks = payload.get("checks") if isinstance(payload.get("checks"), Mapping) else {}
    if not checks or not int(checks.get("run") or 0):
        return []
    flags = [item for item in (payload.get("flags") or []) if isinstance(item, Mapping)]
    lines: list[str] = []
    if not flags:
        lines.append(
            f"Signal check: no code flags ({int(checks.get('run') or 0)} checks). "
            'The signal-check agent is callable with ask_worker("signal_check", ...).'
        )
    else:
        lines.append(f"Signal check: code flagged {len(flags)} input(s) ({int(checks.get('run') or 0)} checks).")
        for flag in flags:
            detail = _flag_detail(flag)
            state = ""
            if "resolved" in flag:
                state = " — resolved after the agent's rerun" if flag.get("resolved") else " — still open after the agent's rerun"
            lines.append(f"- {flag.get('message')}" + (f" [{detail}]" if detail else "") + state)
    if payload.get("agent_called"):
        summary = str(payload.get("summary") or "").strip()
        lines.append("Signal-check agent: " + (summary if summary else "reviewed, no edits"))
    return lines


def render_case_facts(case: Mapping[str, Any], overrides: Mapping[str, Any] | None) -> str:
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    lines: list[str] = []
    beats = evaluability.get("analysable_beats")
    if beats is not None:
        lines.append(f"Analysable beats in window: {beats}")
    for fact in evaluability.get("case_facts") or []:
        text = str(fact or "").strip()
        if text:
            lines.append(text)
    lines.extend(render_signal_check_lines(overrides))
    if not lines:
        return "Case facts: none."
    return "Case facts:\n" + "\n".join(lines)


def _candidate_math(case: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in case.get("candidates") or []:
        if not isinstance(item, dict):
            continue
        dx_id = str(item.get("id") or item.get("diagnosis") or "").strip()
        if dx_id:
            out[dx_id] = str(item.get("math_status") or item.get("status") or "?")
    return out


def render_ledger_view(
    ledger: Mapping[str, Any],
    case: Mapping[str, Any],
) -> str:
    rows = ledger.get(LEDGER_ROWS_KEY) if isinstance(ledger.get(LEDGER_ROWS_KEY), dict) else {}
    if not rows and isinstance(ledger.get("rows"), dict):
        rows = ledger.get("rows") or {}
    math = _candidate_math(case)
    open_lines: list[str] = []
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for dx_id in sorted(rows):
        row = rows.get(dx_id) if isinstance(rows.get(dx_id), dict) else {}
        status = str(row.get("status") or STATUS_OPEN)
        if status == STATUS_OPEN:
            note = str(row.get("note") or "").strip()
            suffix = f" — {note}" if note else ""
            math_status = math.get(dx_id, "?")
            if math_status == MATH_STATUS_PENDING:
                missing = missing_patient_for_math(case, dx_id)
                pending = f" (missing {', '.join(missing)})" if missing else " (not decided)"
                open_lines.append(f"- {dx_id}: math={math_status}{pending}, open{suffix}")
            else:
                open_lines.append(f"- {dx_id}: math={math_status}, open{suffix}")
            continue
        decided = str(row.get("decided_by") or "code")
        preclose = str(row.get("note") or "").strip()
        label = f"{status} ({decided})"
        if preclose:
            label = f"{label}: {preclose}"
        grouped[(label, decided)].append(dx_id)
    lines = [f"Ledger — open {len(open_lines)}, pre-closed {len(rows) - len(open_lines)}:"]
    lines.append("Open rows (work these first):")
    if open_lines:
        lines.extend(open_lines)
    else:
        lines.append("- none")
    if grouped:
        lines.append("Pre-closed summary:")
        for (label, _decided), ids in sorted(grouped.items(), key=lambda item: item[0][0]):
            sample = ", ".join(ids[:4])
            extra = f" +{len(ids) - 4} more" if len(ids) > 4 else ""
            lines.append(f"- {label}: {len(ids)} ({sample}{extra})")
    return "\n".join(lines)


def render_report_outline(report: Mapping[str, Any]) -> str:
    sections = report.get("sections") if isinstance(report.get("sections"), dict) else {}
    if not sections:
        return "Report outline: no model sections written yet."
    lines = ["Report outline:"]
    for section_id, body in sorted(sections.items()):
        text = str(body.get("markdown") if isinstance(body, dict) else body or "")
        words = len(text.split())
        unresolved = body.get("unresolved_refs") if isinstance(body, dict) else None
        extra = ""
        if isinstance(unresolved, list) and unresolved:
            extra = f", {len(unresolved)} unresolved refs"
        lines.append(f"- {section_id}: {words} words{extra}")
    return "\n".join(lines)


def render_open_tasks(tasks_payload: Mapping[str, Any]) -> str:
    tasks = tasks_payload.get("tasks") if isinstance(tasks_payload.get("tasks"), list) else []
    open_rows = [
        task
        for task in tasks
        if isinstance(task, dict) and str(task.get("status") or "open").lower() != "done"
    ]
    if not open_rows:
        return ""
    titles = [str(item.get("title") or item.get("id") or "").strip() for item in open_rows]
    titles = [item for item in titles if item]
    if not titles:
        return ""
    return "Open tasks: " + "; ".join(titles[:8])


def render_turn_usage(*, turn: int, prompt_tokens: int | None, window: int | None) -> str:
    parts = [f"Turn {turn}"]
    if prompt_tokens is not None:
        parts.append(f"last prompt ~{prompt_tokens} tokens")
    if window:
        parts.append(f"window {window}")
    return ". ".join(parts) + "."
