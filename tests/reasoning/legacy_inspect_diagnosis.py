"""Original (pre-STA-142) inspect_diagnosis payload, for size comparison only.

Not used by the inspect tools. ``scripts/measure_inspect_size.py`` and tests
call this to print old vs new default character counts.
"""

from __future__ import annotations

from typing import Any

from reasoning.case_reads import candidate_row, case_reads
from reasoning.read_tools import (
    _dumps,
    _outputs_from_frozen,
    _recording_run,
    format_output_runs,
)
from reasoning.refs import BEATS_ALL, SCHEME_RULE, diagnosis_link, format_ref


def legacy_inspect_diagnosis(
    case: dict[str, Any],
    diagnoses: list[str],
    *,
    ledger: dict[str, Any] | None = None,
) -> str:
    """Master-shaped default inspect_diagnosis JSON (id/label/link/chain/quotes)."""
    rows = [
        _legacy_diagnosis_payload(case, str(name), ledger=ledger) for name in diagnoses
    ]
    return _dumps({"diagnoses": rows})


def _legacy_diagnosis_payload(
    case: dict[str, Any],
    diagnosis_id: str,
    *,
    ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cand = candidate_row(case, diagnosis_id) or {}
    reads = case_reads(case)
    frozen = (reads.get("diagnoses") or {}).get(diagnosis_id) or {}
    eval_rules = (case.get("evaluability") or {}).get("rules") or {}
    rule_names = list(frozen.get("rules") or cand.get("rules") or [])
    rule_rows = []
    analysable = 0
    for rule_id in rule_names:
        rule_id = str(rule_id)
        frozen_rule = (reads.get("rules") or {}).get(rule_id) or {}
        eval_row = eval_rules.get(rule_id) if isinstance(eval_rules.get(rule_id), dict) else {}
        ordinals = [
            int(item)
            for item in (frozen_rule.get("evaluable_ordinals") or eval_row.get("evaluable_ordinals") or [])
        ]
        count = int(
            frozen_rule.get("analysable_beats")
            or eval_row.get("analysable_beats")
            or len(ordinals)
            or 0
        )
        analysable = max(analysable, count)
        outputs = _outputs_from_frozen(frozen_rule)
        rule_rows.append(
            {
                "id": rule_id,
                "ref": format_ref(SCHEME_RULE, rule_id, beats=BEATS_ALL),
                "status": frozen_rule.get("status") or eval_row.get("status"),
                "analysable_beats": count,
                "evaluable_ordinals": ordinals,
                "formula": frozen_rule.get("formula"),
                "output_runs": format_output_runs(outputs) if outputs else _recording_run(frozen_rule),
                "satisfied": (
                    frozen_rule.get("satisfied") if "satisfied" in frozen_rule else eval_row.get("satisfied")
                ),
            }
        )
    quotes = list(frozen.get("quotes") or [])
    missing = list(frozen.get("missing_patient") or [])
    preclose = frozen.get("preclose_reason") or cand.get("preclose_reason")
    if preclose is None and isinstance(ledger, dict):
        row = (ledger.get("rows") or {}).get(diagnosis_id) or {}
        preclose = row.get("preclose_reason")
    return {
        "id": diagnosis_id,
        "link": frozen.get("link") or diagnosis_link(diagnosis_id),
        "label": frozen.get("label") or cand.get("label") or diagnosis_id,
        "math_status": frozen.get("math_status") or cand.get("math_status"),
        "preclose_reason": preclose,
        "active_ordinals": list(frozen.get("active_ordinals") or cand.get("active_ordinals") or []),
        "inactive_ordinals": list(frozen.get("inactive_ordinals") or cand.get("inactive_ordinals") or []),
        "analysable_beats": analysable
        if rule_rows
        else int((case.get("evaluability") or {}).get("analysable_beats") or 0),
        "rules": rule_rows,
        "chain": list(frozen.get("chain") or []),
        "qualifiers": [_legacy_qualifier_payload(reads, qid) for qid in (frozen.get("qualifiers") or [])],
        "quotes": quotes if quotes else "none stored",
        "missing_patient": missing,
    }


def _legacy_qualifier_payload(reads: dict[str, Any], qid: str) -> dict[str, Any]:
    row = (reads.get("qualifiers") or {}).get(qid) or {}
    return {
        "id": qid,
        "active": bool(row.get("active", True)),
        "text": row.get("text") or "",
        "quotes": list(row.get("quotes") or []),
    }


def count_inspect_sizes(
    case: dict[str, Any],
    diagnoses: list[str],
    *,
    ledger: dict[str, Any] | None = None,
) -> list[tuple[str, int, int, int]]:
    """Per-diagnosis (id, old_chars, new_chars, activated_qualifier_count)."""
    import json

    from reasoning.read_tools import inspect_diagnosis

    rows: list[tuple[str, int, int, int]] = []
    for name in diagnoses:
        old = legacy_inspect_diagnosis(case, [name], ledger=ledger)
        new = inspect_diagnosis(case, [name], ledger=ledger)
        payload = json.loads(new)
        listed = ((payload.get("diagnoses") or [{}])[0].get("qualifiers") or [])
        rows.append((name, len(old), len(new), len(listed)))
    return rows
