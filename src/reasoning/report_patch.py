"""One lead call that rewrites interpretation slots, Conclusion, and reopened next steps.

Findings is derived by code from the ledger and evidence (STA-475), so the patch
writes slots, never Findings. Code-owned sections are rendered again by the
report assembler. This module
does not estimate cost. A provider usage row, when the model returns one, is
recorded as a ``model_call`` step record and mirrored to the job ledger like any other call.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from langchain_core.messages import HumanMessage

from reasoning.report_tools import (
    refresh_findings_section,
    submit_report,
    write_interpretation,
    write_report,
)
from reasoning.run_state import ReasoningRunState


def patch_report(
    state: ReasoningRunState,
    llm: Any,
    *,
    previous_findings: str,
    previous_conclusion: str,
    changed_rows: Mapping[str, Any] | None,
    new_values: Mapping[str, Any] | None,
    touched: list[str] | None = None,
    agent_name: str,
) -> dict[str, Any]:
    """One model call. Writes Findings and Conclusion, then submits under ``agent_name``."""
    if not str(agent_name or "").strip():
        raise ValueError("patch_report needs the run's agent_name")
    if llm is None:
        raise RuntimeError("update-report needs a model")
    prompt = _prompt(
        previous_findings=previous_findings,
        previous_conclusion=previous_conclusion,
        changed_rows=changed_rows or {},
        new_values=new_values or {},
        touched=list(touched or []),
    )
    plan = draft_report_patch(
        llm,
        previous_findings=previous_findings,
        previous_conclusion=previous_conclusion,
        changed_rows=changed_rows,
        new_values=new_values,
        touched=touched,
    )
    apply_report_patch(state, plan, new_values=new_values)
    submitted = submit_report(state, agent_name=agent_name)
    plan["submitted"] = submitted
    return plan


def draft_report_patch(
    llm: Any,
    *,
    previous_findings: str,
    previous_conclusion: str,
    changed_rows: Mapping[str, Any] | None,
    new_values: Mapping[str, Any] | None,
    touched: list[str] | None = None,
) -> dict[str, Any]:
    """One model call. Returns the rewrite and does not write the run."""
    if llm is None:
        raise RuntimeError("update-report needs a model")
    prompt = _prompt(
        previous_findings=previous_findings,
        previous_conclusion=previous_conclusion,
        changed_rows=changed_rows or {},
        new_values=new_values or {},
        touched=list(touched or []),
    )
    result = llm.invoke([HumanMessage(content=prompt)])
    parsed = _parse_result(result)
    steps = parsed.get("next_steps") if isinstance(parsed.get("next_steps"), dict) else {}
    slots = parsed.get("slots") if isinstance(parsed.get("slots"), dict) else {}
    return {
        "slots": {str(key): str(value) for key, value in slots.items() if str(value).strip()},
        "conclusion": str(parsed.get("conclusion") or previous_conclusion),
        "next_steps": dict(steps),
        "touched": list(touched or []),
        "usage": _usage_row(result),
    }


def apply_report_patch(
    state: ReasoningRunState,
    plan: Mapping[str, Any],
    *,
    new_values: Mapping[str, Any] | None = None,
) -> None:
    """Write slots, Conclusion, the patched stamp, and the values block."""
    from reasoning import report_tools
    from reasoning.run_state import REPORT_STORE

    slots = plan.get("slots") if isinstance(plan.get("slots"), dict) else {}
    if slots:
        write_interpretation(
            state,
            [{"diagnosis": str(key), "text": str(value)} for key, value in slots.items()],
        )
    refresh_findings_section(state)
    write_report(state, "conclusion", str(plan.get("conclusion") or ""))
    steps = plan.get("next_steps") if isinstance(plan.get("next_steps"), dict) else {}
    if steps:
        from reasoning.live_rerun import store_next_steps

        store_next_steps(state, steps)
    with state.write("report_patch_stamp") as tx:
        stored = report_tools.thaw(tx.current(REPORT_STORE))
        report = dict(stored) if isinstance(stored, dict) else {"sections": {}}
        sections = report.get("sections")
        if not isinstance(sections, dict):
            sections = {}
            report["sections"] = sections
        for name in ("findings", "conclusion"):
            section = sections.get(name)
            if isinstance(section, dict):
                stamped = dict(section)
                stamped["patched"] = True
                sections[name] = stamped
        if new_values:
            report["values_updated"] = {str(key): value for key, value in dict(new_values).items()}
        tx.replace(REPORT_STORE, report)


def _prompt(
    *,
    previous_findings: str,
    previous_conclusion: str,
    changed_rows: Mapping[str, Any],
    new_values: Mapping[str, Any],
    touched: list[str],
) -> str:
    body = {
        "previous_findings": previous_findings,
        "previous_conclusion": previous_conclusion,
        "changed_rows": dict(changed_rows),
        "new_values": dict(new_values),
        "touched_diagnoses": touched,
    }
    return (
        "Rewrite the interpretation slots and the Conclusion for the diagnoses this edit reopened. "
        "Code builds every Findings line (link, label, beats, values, evidence ids); "
        "you write only what each finding means. Leave every other claim as it was. "
        "Return JSON with keys slots (diagnosis id to one or two sentences), "
        "conclusion, and next_steps (diagnosis id to one sentence). "
        "Never type a unit after a {{value}} token; the token prints it. "
        "Do not restate a changed patient value or lab as a number. "
        "Describe the change in words. The report already carries "
        '"Values updated after this report". '
        "{{value}} tokens are only for ECG features already in the case. "
        "Do not estimate cost.\n"
        + json.dumps(body, ensure_ascii=False, default=str)
    )


def _parse_result(result: Any) -> dict[str, Any]:
    text = getattr(result, "content", result)
    if isinstance(text, list):
        parts = []
        for item in text:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item.get("text")))
        text = "\n".join(parts)
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = {}
    return payload if isinstance(payload, dict) else {}


def _provider_cost(result: Any) -> tuple[dict[str, Any], float | None]:
    usage = getattr(result, "usage_metadata", None)
    response = getattr(result, "response_metadata", None)
    if not isinstance(usage, dict):
        usage = response.get("token_usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict) and isinstance(response, dict):
        usage = response.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    cost = usage.get("cost", usage.get("cost_usd"))
    if not isinstance(cost, (int, float)) or isinstance(cost, bool):
        cost = None
    return usage, None if cost is None else float(cost)


def _usage_row(result: Any) -> dict[str, Any]:
    """Provider cost is recorded only when the model returned one.

    A missing cost stays ``usd: null`` and does not claim a provider source.
    The caller appends the row to the run ledger.
    """
    usage, cost = _provider_cost(result)
    row: dict[str, Any] = {
        "kind": "update_report",
        "role": "lead",
        "prompt_tokens": int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("output_tokens") or usage.get("completion_tokens") or 0),
        "usd": cost,
    }
    if cost is not None:
        row["usd_source"] = "provider"
    return row
