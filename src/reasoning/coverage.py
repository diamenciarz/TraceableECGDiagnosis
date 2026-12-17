"""Evidence Coverage heatmap for diagnosis reasoning runs (STA-122 / R12)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

from ecgpipeline.step_records import execution_rows
from reasoning.case_builder import MATH_STATUS_PENDING, candidate_math_status, missing_patient_for_math
from reasoning.case_reads import case_reads
from reasoning.preclose import STATUS_OPEN
from reasoning.run_state import EVIDENCE_ITEMS_KEY, LEDGER_ROWS_KEY

INPUT_KINDS: tuple[tuple[str, str], ...] = (
    ("rules", "Rules"),
    ("features", "Features"),
    ("qualifiers", "Qualifiers"),
    ("quotes", "Quotes"),
    ("patient", "Patient fields"),
    ("documents", "Documents"),
)

# Heatmap cell levels (VisitHeatmap write_count / tone mapping).
CELL_NOT_EVALUABLE = 0
CELL_NOT_INSPECTED = 1
CELL_INSPECTED = 2
CELL_CITED = 3

_READ_TOOLS = frozenset(
    {
        "inspect_diagnosis",
        "inspect_rule",
        "inspect_feature",
        "read_patient",
        "read_document",
        "missing_info",
    }
)


def _math_status(case: Mapping[str, Any], diagnosis: str) -> str:
    return candidate_math_status(case, diagnosis)


def _ledger_rows(ledger: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    rows = ledger.get(LEDGER_ROWS_KEY) if isinstance(ledger.get(LEDGER_ROWS_KEY), dict) else {}
    if not rows and isinstance(ledger.get("rows"), dict):
        rows = ledger.get("rows") or {}
    return {str(k): dict(v) if isinstance(v, dict) else {} for k, v in rows.items()}


def _evidence_refs(
    evidence: Mapping[str, Any],
    ledger: Mapping[str, Any],
) -> dict[str, set[str]]:
    items = evidence.get(EVIDENCE_ITEMS_KEY) if isinstance(evidence.get(EVIDENCE_ITEMS_KEY), dict) else {}
    if not items and isinstance(evidence.get("items"), dict):
        items = evidence.get("items") or {}
    by_dx: dict[str, set[str]] = defaultdict(set)
    rows = _ledger_rows(ledger)
    for dx_id, row in rows.items():
        for eid in row.get("evidence_ids") or []:
            item = items.get(str(eid)) if isinstance(items, dict) else None
            if not isinstance(item, dict):
                continue
            for ref in item.get("refs") or []:
                text = str(ref or "").strip()
                if text:
                    by_dx[dx_id].add(text)
    for item in items.values():
        if not isinstance(item, dict):
            continue
        dx = str(item.get("diagnosis") or "").strip()
        if not dx:
            continue
        for ref in item.get("refs") or []:
            text = str(ref or "").strip()
            if text:
                by_dx[dx].add(text)
    return by_dx


def _input_kinds(case: Mapping[str, Any] | None = None) -> tuple[tuple[str, str], ...]:
    from reasoning.mapped_context import mapped_context_only

    if not mapped_context_only(case):
        return INPUT_KINDS
    return tuple(
        ("documents", "Context items") if kind == "documents" else (kind, title)
        for kind, title in INPUT_KINDS
    )


def _ref_kind(ref: str, *, mapped: bool = False) -> str | None:
    head = str(ref or "").split(":", 1)[0].strip().lower()
    if head == "rule":
        return "rules"
    if head == "feature":
        return "features"
    if head == "quote":
        return "quotes"
    if head == "patient":
        return "patient"
    if head == "doc":
        return None if mapped else "documents"
    if head == "note" and mapped:
        return "documents"
    if head == "qualifier":
        return "qualifiers"
    return None


def _inspected_diagnoses(run_dir: Path) -> dict[str, set[str]]:
    """Diagnosis ids mentioned in read-tool calls (best-effort from log args)."""
    out: dict[str, set[str]] = defaultdict(set)
    for row in execution_rows(run_dir):
        if str(row.get("kind") or "") != "tool_call":
            continue
        name = str(row.get("name") or "").strip()
        if name not in _READ_TOOLS:
            continue
        args = row.get("arguments") if isinstance(row.get("arguments"), dict) else {}
        if name == "inspect_diagnosis":
            raw = args.get("diagnoses") or args.get("diagnosis") or []
            if isinstance(raw, str):
                raw = [raw]
            if isinstance(raw, list):
                for item in raw:
                    text = str(item or "").strip()
                    if text:
                        out[text].add("rules")
        elif name in {"inspect_rule", "missing_info"}:
            dx = str(args.get("diagnosis") or "").strip()
            kind = "rules" if name == "inspect_rule" else "patient"
            if dx:
                out[dx].add(kind)
        elif name == "inspect_feature":
            for dx in out:
                out[dx].add("features")
        elif name == "read_patient":
            for dx in out:
                out[dx].add("patient")
        elif name == "read_document":
            for dx in out:
                out[dx].add("documents")
    return out


def _evaluable_kinds(case: Mapping[str, Any], diagnosis: str) -> dict[str, bool]:
    """Which input kinds can apply to this diagnosis (rough, from case evaluability)."""
    evaluability = case.get("evaluability") if isinstance(case.get("evaluability"), dict) else {}
    rules = evaluability.get("rules") if isinstance(evaluability.get("rules"), dict) else {}
    has_ecg_rule = False
    for meta in rules.values():
        if not isinstance(meta, dict):
            continue
        if str(meta.get("diagnosis") or "") == diagnosis or diagnosis in str(meta.get("diagnoses") or ""):
            has_ecg_rule = True
            break
    if not has_ecg_rule:
        for item in case.get("candidates") or []:
            if isinstance(item, dict) and str(item.get("id") or "") == diagnosis:
                has_ecg_rule = True
                break
    patient_fields = case.get("patient_fields") if isinstance(case.get("patient_fields"), dict) else {}
    documents = case.get("documents") if isinstance(case.get("documents"), list) else []
    reads = case_reads(case if isinstance(case, dict) else None)
    quotes = reads.get("quotes") if isinstance(reads.get("quotes"), dict) else {}
    quotes_available = bool(quotes)
    from reasoning.mapped_context import mapped_context_only

    documents_evaluable = bool(documents)
    if mapped_context_only(case if isinstance(case, dict) else None):
        notes = (reads.get("mapping") or {}).get("notes") if isinstance(reads.get("mapping"), dict) else []
        documents_evaluable = bool(notes)
    return {
        "rules": has_ecg_rule and int(evaluability.get("analysable_beats") or 0) >= 0,
        "features": has_ecg_rule and int(evaluability.get("analysable_beats") or 0) > 0,
        "qualifiers": has_ecg_rule,
        "quotes": quotes_available,
        "patient": bool(patient_fields.get("available") or patient_fields.get("missing")),
        "documents": documents_evaluable,
    }


def ledger_row_summaries(
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = _ledger_rows(ledger)
    summaries: list[dict[str, Any]] = []
    for dx_id in sorted(rows):
        row = rows[dx_id]
        math_status = _math_status(case, dx_id)
        summary: dict[str, Any] = {
            "diagnosis": dx_id,
            "status": str(row.get("status") or STATUS_OPEN),
            "decided_by": str(row.get("decided_by") or ""),
            "math_status": math_status,
        }
        if math_status == MATH_STATUS_PENDING:
            summary["missing_patient"] = missing_patient_for_math(case, dx_id)
        summaries.append(summary)
    return summaries


def evidence_coverage_payload(
    run_dir: Path,
    *,
    case: Mapping[str, Any],
    ledger: Mapping[str, Any],
    evidence: Mapping[str, Any],
) -> dict[str, Any]:
    """VisitHeatmap-shaped ``section_visits`` plus flat ledger rows for the API."""
    rows = _ledger_rows(ledger)
    cited = _evidence_refs(evidence, ledger)
    inspected = _inspected_diagnoses(run_dir)
    diagnoses = sorted(set(rows) | {str(item.get("id") or "") for item in (case.get("candidates") or []) if isinstance(item, dict)})
    diagnoses = [dx for dx in diagnoses if dx]

    section_visits: list[dict[str, Any]] = []
    for dx_id in diagnoses:
        row = rows.get(dx_id) or {}
        decided_by = str(row.get("decided_by") or "")
        status = str(row.get("status") or STATUS_OPEN)
        version = f"{status}:{decided_by}" if decided_by else status
        evaluable = _evaluable_kinds(case, dx_id)
        from reasoning.mapped_context import mapped_context_only

        mapped = mapped_context_only(case)
        cited_kinds = {_ref_kind(ref, mapped=mapped) for ref in cited.get(dx_id, set())}
        cited_kinds.discard(None)
        read_kinds = inspected.get(dx_id, set())
        sections: list[dict[str, Any]] = []
        for index, (kind_id, title) in enumerate(_input_kinds(case)):
            if not evaluable.get(kind_id, True):
                level = CELL_NOT_EVALUABLE
            elif kind_id in cited_kinds:
                level = CELL_CITED
            elif kind_id in read_kinds or (kind_id == "rules" and dx_id in inspected):
                level = CELL_INSPECTED
            else:
                level = CELL_NOT_INSPECTED
            sections.append(
                {
                    "index": index,
                    "title": title,
                    "source_id": kind_id,
                    "write_count": level,
                    "writes": [],
                }
            )
        section_visits.append(
            {
                "file_name": dx_id,
                "version": version,
                "sections": sections,
            }
        )

    return {
        "ledger_rows": ledger_row_summaries(case, ledger),
        "section_visits": section_visits,
    }
